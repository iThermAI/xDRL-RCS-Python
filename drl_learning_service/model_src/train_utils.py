import numpy as np
from collections import deque
from typing import List, Dict
from config_src.initializer import CFG
from config_src.global_weights import *
from gymnasium import spaces as _spaces
from stable_baselines3 import PPO, A2C, DQN
from env_src.env_utils import RANSlicingEnv
from env_src.log_utils import RewardLoggerCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import VecNormalize
from stable_baselines3.common.env_util import make_vec_env
from model_src.ue_utils import UEAllocatorBase, _int_partition_to_cap
from config_src.config_utils import (
    SimpleMeter,
    SimConfig,
    make_prb_actions,
    bits_to_mbps)


def make_balanced_env_v3(
	stage_kwargs,
	*,
	prb_step=1,
	urlcc_lam=2.2, urlcc_mean_bits=7000,
	urlcc_lam_on_mult=2.6, urlcc_on_len=8,
	mmtc_lam=1.4, mmtc_burst=True, mmtc_on_mult=2.2, mmtc_period=150, mmtc_on_len=12,
	channel_loss=0.005, urlcc_buf=50,
	urlcc_max_loss=0.02, mmtc_delay_ms=120, mmtc_thr_mbps=0.8, mmtc_max_loss=0.06,
	embb_soft_min_prbs=4, preburst_bonus_gain=1.35, kpi_window=20, adaptive_mu=True,
):
	class BalancedEnvV3(RANSlicingEnv):
		def __init__(self, cfg: SimConfig):
			super().__init__(cfg)
			self.reward_clip = (-2.5, 2.5)
			self.allocations = make_prb_actions(self.cfg.TOTAL_PRBS, step=prb_step)
			self.action_space = _spaces.Discrete(len(self.allocations))
			obs_dim = getattr(self, "_obs_dim", 15)
			self.observation_space = _spaces.Box(low=0.0, high=1.0, shape=(obs_dim,), dtype=np.float32)

			self.cfg.kpi_window = kpi_window
			self.cfg.channel_packet_loss = channel_loss
			self.cfg.traffic["URLLC"].arrival_rate_pps = urlcc_lam
			self.cfg.traffic["URLLC"].mean_bits        = urlcc_mean_bits
			self.cfg.traffic["mMTC"].arrival_rate_pps  = mmtc_lam
			self.cfg.buffers["URLLC"].max_packets      = urlcc_buf
			self.cfg.slas["URLLC"].max_loss            = urlcc_max_loss
			self.cfg.slas["mMTC"].max_delay_ms         = mmtc_delay_ms
			self.cfg.slas["mMTC"].min_throughput_mbps  = mmtc_thr_mbps
			self.cfg.slas["mMTC"].max_loss             = mmtc_max_loss

			self.burst["enabled"]     = stage_kwargs["burst_enabled"]
			self.burst["lam_on_mult"] = urlcc_lam_on_mult
			self.burst["on_len"]      = urlcc_on_len
			self._mmtc_burst = dict(enabled=mmtc_burst, period=mmtc_period, on_len=mmtc_on_len, mult=mmtc_on_mult)

			self.switch_guard_beta    = stage_kwargs["switch_guard_beta"]
			self.switching_cost_alpha = stage_kwargs["switching_cost_alpha"]
			for k in self.lambda_thr: self.lambda_thr[k] = stage_kwargs["lambda_thr"]
			for k in self.lambda_dly: self.lambda_dly[k] = stage_kwargs["lambda_delay"]
			for k in self.lambda_los: self.lambda_los[k] = stage_kwargs["lambda_loss"]
			self.penalty_persist      = stage_kwargs["penalty_persist"]

			self.slice_weights["URLLC"] = 2.5
			self.slice_weights["eMBB"]  = 1.6
			self.slice_weights["mMTC"]  = 1.0
			
			# Per-KPI weights (reads the 9 global variables)
			self.slice_kpi_weights = {
				"URLLC": {"thr": URLLC_THR_WEIGHT, "delay": URLLC_DELAY_WEIGHT, "loss": URLLC_LOSS_WEIGHT},
				"eMBB":  {"thr": EMBB_THR_WEIGHT,  "delay": EMBB_DELAY_WEIGHT,  "loss": EMBB_LOSS_WEIGHT},
				"mMTC":  {"thr": MMTC_THR_WEIGHT,  "delay": MMTC_DELAY_WEIGHT,  "loss": MMTC_LOSS_WEIGHT},
			}

			self._embb_soft_min_prbs  = embb_soft_min_prbs
			self._preburst_bonus_gain = preburst_bonus_gain

			self._mu = {n: 0.0 for n in self.slices}
			self._mu_eta = {"URLLC": 0.01, "eMBB": 0.01, "mMTC": 0.01} if adaptive_mu else {"URLLC": 0.0, "eMBB": 0.0, "mMTC": 0.0}
			self._mu_max = 3.0
			self._target_violation = {n: 0.05 for n in self.slices}
			self._viol_hist = {n: deque(maxlen=50) for n in self.slices}

			self._build_state()

		def _normalized_deficits(self, inst, n):
			thr, dly, los = inst[n]; sla = self.cfg.slas[n]
			thr_def = max(0.0, (sla.min_throughput_mbps - thr) / max(sla.min_throughput_mbps, 1e-6))
			dly_def = max(0.0, (dly - sla.max_delay_ms) / max(sla.max_delay_ms, 1e-6))
			los_def = max(0.0, (los - sla.max_loss) / max(sla.max_loss, 1e-6))
			return thr_def, dly_def, los_def

		def _violation_flag(self, inst, n):
			thr, dly, los = inst[n]; sla = self.cfg.slas[n]
			return 1.0 if (thr < sla.min_throughput_mbps or dly > sla.max_delay_ms or los > sla.max_loss) else 0.0

		def _reward(self, inst, alloc):
			score = 0.0
			for n in self.slices:
				thr_def, dly_def, los_def = self._normalized_deficits(inst, n)

				# Per-KPI weights for this slice
				kw = self.slice_kpi_weights[n]
				deficit = (
					kw["thr"]   * thr_def +
					kw["delay"] * dly_def +
					kw["loss"]  * los_def
				) / (kw["thr"] + kw["delay"] + kw["loss"] + 1e-6)

				slice_score = 1.0 - deficit
				score += self.slice_weights.get(n, 1.0) * slice_score

			score /= sum(self.slice_weights.values())
			r = 2.0 * (score - 0.5)

			for n in ("URLLC", "eMBB"):
				_, dly_def, _ = self._normalized_deficits(inst, n)
				r -= 0.08 * dly_def

			if alloc[1] < self._embb_soft_min_prbs:
				r -= 0.4 * (self._embb_soft_min_prbs - alloc[1]) / max(1, self.cfg.TOTAL_PRBS)

			phase, is_on, _ = self._burst_flags()
			if (not is_on) and (phase >= max(0.0, 1.0 - 6 / max(1, self.burst["period"]))):
				r += self._preburst_bonus_gain * (alloc[0] / max(1, self.cfg.TOTAL_PRBS))

			for n in self.slices:
				# 1) Which KPIs violated now?
				viol = self._kpi_violations(inst, n)  # {"thr":0/1, "delay":0/1, "loss":0/1}

				# 2) Log per-KPI violation history + totals
				for k in ("thr", "delay", "loss"):
					self.viol_hist_kpi[n][k].append(viol[k])
					if viol[k] > 0.5:
						self.viol_counts_kpi[n][k] += 1

				# 3) Maintain per-slice aggregated violation history (as before)
				v_any = 1.0 if (viol["thr"] or viol["delay"] or viol["loss"]) else 0.0
				self._viol_hist[n].append(v_any)
				vbar = np.mean(self._viol_hist[n]) if self._viol_hist[n] else 0.0

				# 4) Adapt per-slice penalty strength μ from aggregated violation rate (unchanged logic)
				self._mu[n] = float(np.clip(
					self._mu[n] + self._mu_eta[n] * (vbar - self._target_violation[n]),
					0.0, self._mu_max))

				# 5) KPI-aware penalty weight (hybrid): weighted average over KPI violations
				kw = self.slice_kpi_weights.get(n, {"thr":1.0, "delay":1.0, "loss":1.0})
				num = (
					kw["thr"]   * self.lambda_thr[n] * viol["thr"] +
					kw["delay"] * self.lambda_dly[n] * viol["delay"] +
					kw["loss"]  * self.lambda_los[n] * viol["loss"])
				
				den = (
					kw["thr"] * self.lambda_thr[n] +
					kw["delay"] * self.lambda_dly[n] +
					kw["loss"]  * self.lambda_los[n] + 1e-6)

				kpi_pen_factor = num / den  # ∈ [0, 1] if at most one KPI violated; can be up to ~1 if weights concentrated

				# 6) Apply adaptive penalty scaled by KPI-aware factor (still ONE penalty per slice)
				r -= self._mu[n] * 0.5 * kpi_pen_factor
				# 7) Record per-KPI penalty *shares* for plotting
				pen_thr   = self._mu[n] * 0.5 * kw["thr"]   * self.lambda_thr[n] * viol["thr"]
				pen_delay = self._mu[n] * 0.5 * kw["delay"] * self.lambda_dly[n] * viol["delay"]
				pen_loss  = self._mu[n] * 0.5 * kw["loss"]  * self.lambda_los[n] * viol["loss"]

				total_pen = pen_thr + pen_delay + pen_loss
				if total_pen <= 0:
					# no penalty this step for this slice; log zeros to keep arrays aligned
					self.penalty_log_kpi[n]["thr"].append(0.0)
					self.penalty_log_kpi[n]["delay"].append(0.0)
					self.penalty_log_kpi[n]["loss"].append(0.0)
				else:
					self.penalty_log_kpi[n]["thr"].append(pen_thr / total_pen)
					self.penalty_log_kpi[n]["delay"].append(pen_delay / total_pen)
					self.penalty_log_kpi[n]["loss"].append(pen_loss / total_pen)

			if all(self._violation_flag(inst, n) < 0.5 for n in self.slices):
				r += 0.4

			lo, hi = self.reward_clip
			return float(np.clip(r, lo, hi))
	return BalancedEnvV3

def make_balanced_env_v3_with_ues(
    stage_kwargs: dict,
    *,
    prb_step=1,
    urlcc_lam=2.2, urlcc_mean_bits=7000, urlcc_lam_on_mult=2.6, urlcc_on_len=8,
    mmtc_lam=1.4, mmtc_burst=True, mmtc_on_mult=2.2, mmtc_period=150, mmtc_on_len=12,
    channel_loss=0.005, urlcc_buf=50,
    urlcc_max_loss=0.02, mmtc_delay_ms=120, mmtc_thr_mbps=0.8, mmtc_max_loss=0.06,
    embb_soft_min_prbs=4, preburst_bonus_gain=1.35, kpi_window=20, adaptive_mu=True,
    ue_counts: Dict[str, int] = None,
    ue_allocators: Dict[str, UEAllocatorBase] = None,
):
    BaseEnv = make_balanced_env_v3(
        stage_kwargs,
        prb_step=prb_step,
        urlcc_lam=urlcc_lam, urlcc_mean_bits=urlcc_mean_bits,
        urlcc_lam_on_mult=urlcc_lam_on_mult, urlcc_on_len=urlcc_on_len,
        mmtc_lam=mmtc_lam, mmtc_burst=mmtc_burst, mmtc_on_mult=mmtc_on_mult,
        mmtc_period=mmtc_period, mmtc_on_len=mmtc_on_len,
        channel_loss=channel_loss, urlcc_buf=urlcc_buf,
        urlcc_max_loss=urlcc_max_loss, mmtc_delay_ms=mmtc_delay_ms,
        mmtc_thr_mbps=mmtc_thr_mbps, mmtc_max_loss=mmtc_max_loss,
        embb_soft_min_prbs=embb_soft_min_prbs, preburst_bonus_gain=preburst_bonus_gain,
        kpi_window=kpi_window, adaptive_mu=adaptive_mu,
    )

    if ue_counts is None: ue_counts = {"URLLC": 4, "eMBB": 4, "mMTC": 4}
    if ue_allocators is None:
        ue_allocators = {"URLLC": UEProportionalFair(), "eMBB": UEProportionalFair(), "mMTC": UERoundRobin()}

    class BalancedEnvV3UE(BaseEnv):
        def __init__(self, cfg: SimConfig):
            self.ue_counts: Dict[str, int] = {k: int(v) for k, v in ue_counts.items()}
            self.ue_alloc: Dict[str, UEAllocatorBase] = ue_allocators
            self._ue_thr_m: Dict[str, List[SimpleMeter]] = {}
            self._ue_buf: Dict[str, int] = {}
            super().__init__(cfg)

        def _build_state(self):
            super()._build_state()
            self._ue_buf = {s: max(1, int(self.cfg.buffers[s].max_packets // max(1, self.ue_counts.get(s, 1))))
                            for s in self.slices}
            self._build_state_ue()

        def _build_state_ue(self):
            self._ue_queues: Dict[str, List[deque]] = {s: [deque() for _ in range(self.ue_counts.get(s, 1))]
                                                       for s in self.slices}
            self._ue_thr_m = {s: [SimpleMeter(self.cfg.kpi_window) for _ in range(self.ue_counts.get(s, 1))]
                              for s in self.slices}
            for s in self.slices:
                if hasattr(self.ue_alloc[s], "reset"): self.ue_alloc[s].reset(self.ue_counts.get(s, 1))

        def _poisson_arrivals_ue_counts(self, s: str) -> List[int]:
            lam_slice = self.cfg.traffic[s].arrival_rate_pps
            if s == "URLLC" and self.burst.get("enabled", False):
                P, L, mult = self.burst["period"], self.burst["on_len"], self.burst["lam_on_mult"]
                lam_slice *= mult if (self.step_idx % P) < L else 1.0
            if s == "mMTC" and getattr(self, "_mmtc_burst", {}).get("enabled", False):
                P = self._mmtc_burst["period"]; L = self._mmtc_burst["on_len"]; mult = self._mmtc_burst["mult"]
                lam_slice *= mult if (self.step_idx % P) < L else 1.0
            n = max(1, self.ue_counts.get(s, 1))
            lam_ue = lam_slice / n
            return [self.rng.poisson(lam=lam_ue) for _ in range(n)]

        def _sample_arrivals(self, s: str) -> int:
            arrivals = self._poisson_arrivals_ue_counts(s)
            mean_bits = self.cfg.traffic[s].mean_bits
            ue_buf = self._ue_buf[s]
            dropped_total = 0
            for u, k in enumerate(arrivals):
                q = self._ue_queues[s][u]
                for _ in range(k):
                    size = max(1, int(self.rng.exponential(mean_bits)))
                    if len(q) >= ue_buf: dropped_total += 1
                    else: q.append({"size_bits": size, "remaining_bits": size, "t_arrival": self.step_idx})
            return dropped_total

        def _serve_and_count(self, s: str, prbs: int, cap_scale: float = 1.0):
            ue_obs = self._build_ue_obs(s)
            per_ue_prbs = self.ue_alloc[s].alloc(prbs, ue_obs)
            cap_bits = [int(c * cap_scale) for c in _int_partition_to_cap(per_ue_prbs, self.cfg.BITS_PER_PRB_PER_STEP)]
            delivered_bits = delivered_pkts = lost_ch = 0; delays: List[float] = []
            for u, cap in enumerate(cap_bits):
                q = self._ue_queues[s][u]
                d_bits_u = d_pkts_u = lost_u = 0
                while cap > 0 and q:
                    pkt = q[0]; take = min(cap, pkt["remaining_bits"])
                    pkt["remaining_bits"] -= take; cap -= take
                    if pkt["remaining_bits"] <= 0:
                        q.popleft()
                        if self.rng.rand() >= self.cfg.channel_packet_loss:
                            d_pkts_u += 1; d_bits_u += pkt["size_bits"]
                            soj = (self.step_idx - pkt["t_arrival"] + 1) * self.cfg.TTI_ms; delays.append(soj)
                        else: lost_u += 1
                thr_mbps_u = bits_to_mbps(d_bits_u, self.cfg.TTI_ms); self._ue_thr_m[s][u].add(thr_mbps_u)
                delivered_bits += d_bits_u; delivered_pkts += d_pkts_u; lost_ch += lost_u
            avg_delay = float(np.mean(delays)) if delays else 0.0
            return delivered_bits, delivered_pkts, lost_ch, avg_delay

        def _build_ue_obs(self, s: str) -> Dict[str, np.ndarray]:
            n = max(1, self.ue_counts.get(s, 1)); ue_buf = self._ue_buf[s]
            qn = np.array([len(self._ue_queues[s][u]) / max(1, ue_buf) for u in range(n)], dtype=float)
            thr = np.array([self._ue_thr_m[s][u].avg for u in range(n)], dtype=float)
            return {"queue_norm": qn, "thr": thr}

    return BalancedEnvV3UE

def make_balanced_env_v3_with_ues_metrics(
    stage_kwargs: dict,
    *,
    prb_step=1,
    urlcc_lam=2.2, urlcc_mean_bits=7000, urlcc_lam_on_mult=2.6, urlcc_on_len=8,
    mmtc_lam=1.4, mmtc_burst=True, mmtc_on_mult=2.2, mmtc_period=150, mmtc_on_len=12,
    channel_loss=0.005, urlcc_buf=50,
    urlcc_max_loss=0.02, mmtc_delay_ms=120, mmtc_thr_mbps=0.8, mmtc_max_loss=0.06,
    embb_soft_min_prbs=4, preburst_bonus_gain=1.35, kpi_window=20, adaptive_mu=True,
    ue_counts: Dict[str, int] = None, ue_allocators: Dict[str, UEAllocatorBase] = None,
):
    BaseUE = make_balanced_env_v3_with_ues(
        stage_kwargs, prb_step=prb_step,
        urlcc_lam=urlcc_lam, urlcc_mean_bits=urlcc_mean_bits,
        urlcc_lam_on_mult=urlcc_lam_on_mult, urlcc_on_len=urlcc_on_len,
        mmtc_lam=mmtc_lam, mmtc_burst=mmtc_burst, mmtc_on_mult=mmtc_on_mult,
        mmtc_period=mmtc_period, mmtc_on_len=mmtc_on_len,
        channel_loss=channel_loss, urlcc_buf=urlcc_buf,
        urlcc_max_loss=urlcc_max_loss, mmtc_delay_ms=mmtc_delay_ms,
        mmtc_thr_mbps=mmtc_thr_mbps, mmtc_max_loss=mmtc_max_loss,
        embb_soft_min_prbs=embb_soft_min_prbs, preburst_bonus_gain=preburst_bonus_gain,
        kpi_window=kpi_window, adaptive_mu=adaptive_mu,
        ue_counts=ue_counts, ue_allocators=ue_allocators,
    )

    class BalancedEnvV3UE_Metrics(BaseUE):
        def _build_state(self):
            super()._build_state()
            self._ue_counters: Dict[str, List[Dict[str, int]]] = {
                s: [{"delivered_bits":0,"delivered_pkts":0,"lost_channel_pkts":0,"dropped_buffer_pkts":0}
                    for _ in range(self.ue_counts.get(s, 1))]
                for s in self.slices
            }
            self._ue_delay_m: Dict[str, List[SimpleMeter]] = {
                s: [SimpleMeter(self.cfg.kpi_window) for _ in range(self.ue_counts.get(s, 1))]
                for s in self.slices
            }

        def _sample_arrivals(self, s: str) -> int:
            arrivals = self._poisson_arrivals_ue_counts(s)
            mean_bits = self.cfg.traffic[s].mean_bits
            ue_buf = self._ue_buf[s]
            dropped_total = 0
            for u, k in enumerate(arrivals):
                q = self._ue_queues[s][u]
                for _ in range(k):
                    size = max(1, int(self.rng.exponential(mean_bits)))
                    if len(q) >= ue_buf:
                        dropped_total += 1
                        self._ue_counters[s][u]["dropped_buffer_pkts"] += 1
                    else:
                        q.append({"size_bits": size, "remaining_bits": size, "t_arrival": self.step_idx})
            return dropped_total

        def _serve_and_count(self, s: str, prbs: int, cap_scale: float = 1.0):
            ue_obs = self._build_ue_obs(s)
            per_ue_prbs = self.ue_alloc[s].alloc(prbs, ue_obs)
            cap_bits = [int(c * cap_scale) for c in _int_partition_to_cap(per_ue_prbs, self.cfg.BITS_PER_PRB_PER_STEP)]

            delivered_bits = delivered_pkts = lost_ch = 0
            delays_all: List[float] = []

            for u, cap in enumerate(cap_bits):
                q = self._ue_queues[s][u]
                d_bits_u = d_pkts_u = lost_u = 0
                ue_delays: List[float] = []
                while cap > 0 and q:
                    pkt = q[0]; take = min(cap, pkt["remaining_bits"])
                    pkt["remaining_bits"] -= take; cap -= take
                    if pkt["remaining_bits"] <= 0:
                        q.popleft()
                        if self.rng.rand() >= self.cfg.channel_packet_loss:
                            d_pkts_u += 1; d_bits_u += pkt["size_bits"]
                            soj = (self.step_idx - pkt["t_arrival"] + 1) * self.cfg.TTI_ms; ue_delays.append(soj)
                        else: lost_u += 1

                thr_mbps_u = bits_to_mbps(d_bits_u, self.cfg.TTI_ms)
                self._ue_thr_m[s][u].add(thr_mbps_u)
                if ue_delays: self._ue_delay_m[s][u].add(float(np.mean(ue_delays)))
                self._ue_counters[s][u]["delivered_bits"] += d_bits_u
                self._ue_counters[s][u]["delivered_pkts"] += d_pkts_u
                self._ue_counters[s][u]["lost_channel_pkts"] += lost_u

                delivered_bits += d_bits_u; delivered_pkts += d_pkts_u; lost_ch += lost_u
                delays_all.extend(ue_delays)

            avg_delay = float(np.mean(delays_all)) if delays_all else 0.0
            return delivered_bits, delivered_pkts, lost_ch, avg_delay

    return BalancedEnvV3UE_Metrics

def make_norm_env(EnvClass, seed: int):
	venv = make_vec_env(lambda: Monitor(EnvClass(CFG)), n_envs=1, seed=seed)
	venv = VecNormalize(venv, norm_obs=False, norm_reward=True, clip_reward=10.0)
	return venv

def _reset_offpolicy_for_new_stage(model):
	from stable_baselines3 import DQN as _DQN
	if isinstance(model, _DQN):
		model.replay_buffer.reset()
		model.exploration_rate = model.exploration_initial_eps
		model._episode_num = 0

def train_curriculum_v4(algo="PPO", steps=(120_000, 170_000, 220_000), seed=42):
	logs = []
	mk_env = lambda stage, s: make_norm_env(make_balanced_env_v3(_stage_config(stage), prb_step=1, adaptive_mu=True), s)

	env1 = mk_env(1, seed)
	model = _build_model(algo, env1, seed)
	cb1 = RewardLoggerCallback(); model.learn(total_timesteps=steps[0], callback=cb1)
	logs.append(("Stage 1", cb1.timesteps[:], cb1.ep_rewards[:]))

	env2 = mk_env(2, seed+1); model.set_env(env2)
	if algo == "DQN": _reset_offpolicy_for_new_stage(model)
	cb2 = RewardLoggerCallback(); model.learn(total_timesteps=steps[1], callback=cb2)
	logs.append(("Stage 2", cb2.timesteps[:], cb2.ep_rewards[:]))

	env3 = mk_env(3, seed+2); model.set_env(env3)
	if algo == "DQN": _reset_offpolicy_for_new_stage(model)
	cb3 = RewardLoggerCallback(); model.learn(total_timesteps=steps[2], callback=cb3)
	logs.append(("Stage 3", cb3.timesteps[:], cb3.ep_rewards[:]))

	return model, logs, make_balanced_env_v3

def _build_model(algo: str, env, seed: int):
	import torch
	device = "cuda" if torch.cuda.is_available() else "cpu"

	if algo == "DQN":
		return DQN(
			"MlpPolicy", env,
			learning_rate=5e-5,
			buffer_size=250_000,
			learning_starts=15_000,
			batch_size=512,
			tau=0.01,
			gamma=0.995,
			train_freq=4,
			gradient_steps=2,
			target_update_interval=20_000,
			exploration_fraction=0.25,
			exploration_initial_eps=1.0,
			exploration_final_eps=0.05,
			policy_kwargs=dict(net_arch=[512, 512]),
			verbose=0, seed=seed, device=device,
		)
	if algo == "PPO":
		return PPO(
			"MlpPolicy", env,
			learning_rate=1e-4,
			n_steps=4096, batch_size=1024,
			n_epochs=10, clip_range=0.20,
			ent_coef=0.01, vf_coef=0.5,
			max_grad_norm=0.5,
			gamma=0.995, gae_lambda=0.95,
			policy_kwargs=dict(net_arch=[256, 256]),
			verbose=0, seed=seed, device=device,
		)
	if algo == "A2C":
		return A2C(
			"MlpPolicy", env,
			learning_rate=3e-4,
			n_steps=64,
			gamma=0.995,
			ent_coef=0.01,
			vf_coef=0.5,
			max_grad_norm=0.5,
			policy_kwargs=dict(net_arch=[256, 256]),
			verbose=0, seed=seed, device=device,
		)
	raise ValueError(f"Unknown algorithm: {algo}")

def _stage_config(stage: int) -> dict:
	if stage == 1:
		return dict(burst_enabled=False, switch_guard_beta=0.0, switching_cost_alpha=0.0,
					lambda_thr=0.8, lambda_delay=0.9, lambda_loss=1.2, penalty_persist=0.0)
	if stage == 2:
		return dict(burst_enabled=True, switch_guard_beta=0.0, switching_cost_alpha=0.04,
					lambda_thr=1.2, lambda_delay=1.5, lambda_loss=1.8, penalty_persist=1.0)
	return dict(burst_enabled=True, switch_guard_beta=0.50, switching_cost_alpha=0.06,
				lambda_thr=1.4, lambda_delay=1.9, lambda_loss=2.2, penalty_persist=1.5)
