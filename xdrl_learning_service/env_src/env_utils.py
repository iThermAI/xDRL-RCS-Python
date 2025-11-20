import numpy as np
import gymnasium as gym
from typing import Tuple
from gymnasium import spaces
from collections import deque
from config_src.global_weights import *
from config_src.config_utils import (
	SimConfig,
	SimpleMeter,
	bits_to_mbps,
	infer_prb_step,
	alloc_to_action_idx,
	snap_triplet_to_grid,
	snap_triplet_to_grid_agent)


class RANSlicingEnv(gym.Env):
	"""
	Phase-1 PRB allocation between slices (URLLC, eMBB, mMTC).
	Obs: [queue_norm, thr_norm, delay_norm, loss_norm] per slice + [phase, is_on, t_to_on_norm].
	Reward: SLA utility – penalties – persistence – switching + predictive pre-burst bonus.
	"""
	metadata = {"render_modes": []}

	def __init__(self, cfg: SimConfig):
		super().__init__()
		self.cfg = cfg
		self.slices = cfg.slices
		self.N = len(self.slices)

		self.allocations = cfg.prb_allocations
		self.action_space = spaces.Discrete(len(self.allocations))
		self.observation_space = spaces.Box(low=0.0, high=1.0, shape=(self.N*4+3,), dtype=np.float32)

		self.slice_weights = {"URLLC": 1.0, "eMBB": 1.0, "mMTC": 1.0}
		self.reward_clip = (-5.0, 2.0)

		# Per-KPI weights for each slice (reads the 9 global variables)
		self.slice_kpi_weights = {
			"URLLC": {"thr": URLLC_THR_WEIGHT, "delay": URLLC_DELAY_WEIGHT, "loss": URLLC_LOSS_WEIGHT},
			"eMBB":  {"thr": EMBB_THR_WEIGHT,  "delay": EMBB_DELAY_WEIGHT,  "loss": EMBB_LOSS_WEIGHT},
			"mMTC":  {"thr": MMTC_THR_WEIGHT,  "delay": MMTC_DELAY_WEIGHT,  "loss": MMTC_LOSS_WEIGHT},
		}

		self.switch_guard_beta = 0.55
		self.switching_cost_alpha = 0.06

		self.lambda_thr = {"URLLC": 1.5, "eMBB": 1.5, "mMTC": 1.5}
		self.lambda_dly = {"URLLC": 2.0, "eMBB": 2.0, "mMTC": 2.0}
		self.lambda_los = {"URLLC": 3.0, "eMBB": 2.5, "mMTC": 2.0}

		self.penalty_persist = 2.0
		self.persistent_ema_alpha = 0.05
		self.persistent_trigger = 0.10

		self.burst = {"enabled": True, "slice": "URLLC", "period": 60, "on_len": 12, "lam_on_mult": 6.0}

		self.rng = np.random.RandomState(cfg.base_seed)
		self._build_state()

	# state
	def _build_state(self):
		self.queues = {n: deque() for n in self.slices}
		self.thr_m   = {n: SimpleMeter(self.cfg.kpi_window) for n in self.slices}
		self.delay_m = {n: SimpleMeter(self.cfg.kpi_window) for n in self.slices}
		self.loss_m  = {n: SimpleMeter(self.cfg.kpi_window) for n in self.slices}
		self.counters = {
			n: {"delivered_pkts": 0, "lost_channel_pkts": 0, "dropped_buffer_pkts": 0, "delivered_bits": 0}
			for n in self.slices
		}
		self.violation_ema = {n: 0.0 for n in self.slices}
		self.prev_alloc = (0, 0, self.cfg.TOTAL_PRBS)
		self.step_idx = 0
		# per-KPI rolling history (for short-term rates) and counters (for totals)
		from collections import deque as _deque
		self.viol_hist_kpi   = {s: {"thr": _deque(maxlen=50), "delay": _deque(maxlen=50), "loss": _deque(maxlen=50)}
								for s in self.slices}
		self.viol_counts_kpi = {s: {"thr": 0, "delay": 0, "loss": 0} for s in self.slices}
		# per-KPI penalty share log over time (per step) for plotting
		self.penalty_log_kpi = {s: {"thr": [], "delay": [], "loss": []} for s in self.slices}

	def _kpi_violations(self, inst, n):
		"""Return which KPIs violated the SLA for slice n at this step."""
		thr, dly, los = inst[n]; sla = self.cfg.slas[n]
		return {
			"thr":   float(thr < sla.min_throughput_mbps),
			"delay": float(dly > sla.max_delay_ms),
			"loss":  float(los > sla.max_loss),
		}

	# (keep compatibility: aggregate flag = any KPI violated)
	def _violation_flag(self, inst, n):
		v = self._kpi_violations(inst, n)
		return 1.0 if (v["thr"] or v["delay"] or v["loss"]) else 0.0

	def _poisson_arrivals(self, s: str) -> int:
		base = self.cfg.traffic[s].arrival_rate_pps
		if self.burst.get("enabled", False) and s == self.burst["slice"]:
			P, L, mult = self.burst["period"], self.burst["on_len"], self.burst["lam_on_mult"]
			lam = base * (mult if (self.step_idx % P) < L else 1.0)
		else:
			lam = base
		return self.rng.poisson(lam=lam)

	def _sample_arrivals(self, s: str) -> int:
		num = self._poisson_arrivals(s)
		mean_bits = self.cfg.traffic[s].mean_bits
		buf = self.cfg.buffers[s].max_packets
		q = self.queues[s]
		dropped = 0
		for _ in range(num):
			size = max(1, int(self.rng.exponential(mean_bits)))
			if len(q) >= buf:
				dropped += 1
			else:
				q.append({"size_bits": size, "remaining_bits": size, "t_arrival": self.step_idx})
		return dropped

	def _serve_and_count(self, s: str, prbs: int, cap_scale: float = 1.0):
		capacity = prbs * self.cfg.BITS_PER_PRB_PER_STEP * cap_scale
		q = self.queues[s]
		delivered_bits = delivered_pkts = lost_ch = 0
		delays = []
		while capacity > 0 and q:
			pkt = q[0]
			take = min(capacity, pkt["remaining_bits"])
			pkt["remaining_bits"] -= take
			capacity -= take
			if pkt["remaining_bits"] <= 0:
				q.popleft()
				if self.rng.rand() >= self.cfg.channel_packet_loss:
					delivered_pkts += 1
					delivered_bits += pkt["size_bits"]
					soj = (self.step_idx - pkt["t_arrival"] + 1) * self.cfg.TTI_ms
					delays.append(soj)
				else:
					lost_ch += 1
		avg_delay = float(np.mean(delays)) if delays else 0.0
		return delivered_bits, delivered_pkts, lost_ch, avg_delay

	def _burst_flags(self):
		if not self.burst.get("enabled", False):
			return 0.0, 0.0, 0.0
		P = self.burst["period"]; L = self.burst["on_len"]; t = self.step_idx % P
		is_on = 1.0 if t < L else 0.0
		time_to_on = 0 if t < L else (P - t)
		time_to_on_norm = time_to_on / max(1, P)
		phase = t / max(1, P)
		return phase, is_on, time_to_on_norm

	def _observe(self):
		obs = []
		for n in self.slices:
			qn = len(self.queues[n]) / self.cfg.buffers[n].max_packets
			thrn = min(self.thr_m[n].avg / max(self.cfg.slas[n].min_throughput_mbps, 1e-6), 1.0)
			dn = min(self.delay_m[n].avg / max(self.cfg.slas[n].max_delay_ms, 1e-6), 1.0)
			ln = min(self.loss_m[n].avg / max(self.cfg.slas[n].max_loss, 1e-6), 1.0)
			obs.extend([qn, thrn, dn, ln])
		phase, is_on, t2on = self._burst_flags()
		obs.extend([phase, is_on, t2on])
		return np.array(obs, dtype=np.float32)

	# reward
	def _reward(self, inst: dict, alloc: Tuple[int, int, int]) -> float:
		soft_scores = []
		any_viol = {}
		for n in self.slices:
			w = self.slice_weights.get(n, 1.0)
			thr, dly, los = inst[n]

			# Normalize KPIs → higher is better for all three
			thr_term   = min(thr / max(self.cfg.slas[n].min_throughput_mbps, 1e-6), 1.0)
			delay_term = 1.0 - min(dly / max(self.cfg.slas[n].max_delay_ms, 1e-6), 1.0)
			loss_term  = 1.0 - min(los / max(self.cfg.slas[n].max_loss, 1e-6), 1.0)

			# Per-KPI weights for this slice
			kw = self.slice_kpi_weights[n]
			weighted = (kw["thr"] * thr_term + kw["delay"] * delay_term + kw["loss"] * loss_term)
			soft = weighted / (kw["thr"] + kw["delay"] + kw["loss"] + 1e-6)

			soft_scores.append(w * soft)


			v_thr = max(0.0, (self.cfg.slas[n].min_throughput_mbps - thr) / max(self.cfg.slas[n].min_throughput_mbps, 1e-6))
			v_dly = max(0.0, (dly - self.cfg.slas[n].max_delay_ms) / max(self.cfg.slas[n].max_delay_ms, 1e-6))
			v_los = max(0.0, (los - self.cfg.slas[n].max_loss) / max(self.cfg.slas[n].max_loss, 1e-6))
			any_viol[n] = float((v_thr > 0) or (v_dly > 0) or (v_los > 0))

		total_w = sum(self.slice_weights.get(n, 1.0) for n in self.slices)
		soft_score = float(np.sum(soft_scores) / total_w)

		pen = 0.0
		for n in self.slices:
			thr, dly, los = inst[n]
			v_thr = max(0.0, (self.cfg.slas[n].min_throughput_mbps - thr) / max(self.cfg.slas[n].min_throughput_mbps, 1e-6))
			v_dly = max(0.0, (dly - self.cfg.slas[n].max_delay_ms) / max(self.cfg.slas[n].max_delay_ms, 1e-6))
			v_los = max(0.0, (los - self.cfg.slas[n].max_loss) / max(self.cfg.slas[n].max_loss, 1e-6))

			# Per-KPI weights for this slice applied to penalties too
			kw = self.slice_kpi_weights[n]
			pen  += (
				kw["thr"]   * self.lambda_thr[n] * v_thr +
				kw["delay"] * self.lambda_dly[n] * v_dly +
				kw["loss"]  * self.lambda_los[n] * v_los
			)

		for n in self.slices:
			ema = self.violation_ema[n]
			ema = (1.0 - self.persistent_ema_alpha) * ema + self.persistent_ema_alpha * any_viol[n]
			self.violation_ema[n] = ema
		persist_pen = sum(self.penalty_persist for n in self.slices if self.violation_ema[n] > self.persistent_trigger)

		q_pen = 0.02 * np.mean([len(self.queues[n]) / self.cfg.buffers[n].max_packets for n in self.slices])
		a_prev = np.array(self.prev_alloc, dtype=float); a_curr = np.array(alloc, dtype=float)
		l1 = np.abs(a_curr - a_prev).sum() / max(1, self.cfg.TOTAL_PRBS)
		switch_pen = self.switching_cost_alpha * l1

		r = soft_score - pen - persist_pen - q_pen - switch_pen

		zero_allocation_penalty = 0.0
		for i, prbs in enumerate(alloc):
			if prbs == 0:
				slice_name = self.slices[i]
				if slice_name == "URLLC":
					zero_allocation_penalty += 1.5
				elif slice_name == "eMBB":
					zero_allocation_penalty += 1.0
				else:
					zero_allocation_penalty += 0.5

		allocation_balance = np.std(alloc) / (np.mean(alloc) + 1e-6)
		balance_penalty = 0.3 * allocation_balance

		r = r - zero_allocation_penalty - balance_penalty

		phase, is_on, _ = self._burst_flags()
		if (not is_on) and (phase >= max(0.0, 1.0 - 6 / max(1, self.burst["period"]))):
			r += 0.4 * (alloc[0] / max(1, self.cfg.TOTAL_PRBS))

		lo, hi = self.reward_clip
		return float(np.clip(r, lo, hi))

	def get_kpi_violation_totals(self):
		"""
		Return cumulative KPI violation counts per slice for the current episode.
		Example: {"URLLC": {"thr":15, "delay":42, "loss":3}, "eMBB": {...}, "mMTC": {...}}
		"""
		return {s: dict(self.viol_counts_kpi[s]) for s in self.slices}

	# gym api
	def reset(self, *, seed=None, options=None):
		if seed is not None:
			self.rng = np.random.RandomState(seed)
		self._build_state()
		return self._observe(), {}

	def step(self, action: int):
		alloc = self.allocations[int(action)]
		a_prev = np.array(self.prev_alloc, dtype=float); a_curr = np.array(alloc, dtype=float)
		l1_raw = np.abs(a_curr - a_prev).sum() / max(1, self.cfg.TOTAL_PRBS)
		cap_scale = max(0.0, 1.0 - self.switch_guard_beta * min(1.0, l1_raw))

		dropped_per_slice = {n: self._sample_arrivals(n) for n in self.slices}
		step_stats = {}
		for n, prbs in zip(self.slices, alloc):
			delivered_bits, delivered_pkts, lost_ch, avg_delay = self._serve_and_count(n, prbs, cap_scale=cap_scale)
			step_stats[n] = (delivered_bits, delivered_pkts, lost_ch, avg_delay)
			self.counters[n]["delivered_bits"]      += delivered_bits
			self.counters[n]["delivered_pkts"]      += delivered_pkts
			self.counters[n]["lost_channel_pkts"]   += lost_ch
			self.counters[n]["dropped_buffer_pkts"] += dropped_per_slice[n]

		inst = {}
		for n in self.slices:
			delivered_bits, delivered_pkts, lost_ch, avg_delay = step_stats[n]
			dropped = dropped_per_slice[n]
			denom = delivered_pkts + lost_ch + dropped
			loss_combined = (lost_ch + dropped) / denom if denom > 0 else 0.0
			thr_mbps = bits_to_mbps(delivered_bits, self.cfg.TTI_ms)
			self.thr_m[n].add(thr_mbps)
			self.delay_m[n].add(avg_delay)
			self.loss_m[n].add(loss_combined)
			inst[n] = (thr_mbps, avg_delay, loss_combined)

		# NEW: per-slice KPI violation snapshot for this step
		violations_kpi = {s: self._kpi_violations(inst, s) for s in self.slices}

		obs = self._observe()
		rew = self._reward(inst, alloc)
		self.step_idx += 1
		self.prev_alloc = alloc

		term = False
		trunc = self.step_idx >= self.cfg.episode_len_steps
		info = {"alloc": alloc, "violations_kpi": violations_kpi}
		return obs, rew, term, trunc, info

class PrunedRANSlicingEnv(gym.Env):
	def __init__(self, original_env, important_feature_indices, feature_names):
		super().__init__()
		self.original_env = original_env
		self.important_feature_indices = important_feature_indices
		self.feature_names = [feature_names[i] for i in important_feature_indices]

		# Using the original single environment (not vectorized)
		if hasattr(original_env, 'envs'):
			self.base_env = original_env.envs[0]
		else:
			self.base_env = original_env

		self.action_space = self.base_env.action_space
		self.observation_space = spaces.Box(
			low=0.0,
			high=1.0,
			shape=(len(important_feature_indices),),
			dtype=np.float32
		)

	def reset(self, seed=None, options=None):
		# Calling reset on the main environment
		obs, info = self.base_env.reset(seed=seed, options=options)
		return self._prune_observation(obs), info

	def step(self, action):
		# Running the action in the main environment
		obs, reward, terminated, truncated, info = self.base_env.step(action)
		pruned_obs = self._prune_observation(obs)
		return pruned_obs, reward, terminated, truncated, info

	def _prune_observation(self, obs):
		"""Pruning observations to important features"""
		if isinstance(obs, np.ndarray):
			return obs[self.important_feature_indices]
		else:
			# If obs is a list or tensor
			obs_array = np.array(obs)
			return obs_array[self.important_feature_indices]

class RoundRobinPolicy:
	def __init__(self, env, heavy=None, mid=None, low=None):
		self.env = env
		self.step = infer_prb_step(env)
		total = env.cfg.TOTAL_PRBS
		if heavy is None or mid is None or low is None:
			if self.step == 2 and total == 12:
				heavy, mid, low = 8, 2, 2
			else:
				heavy = int(round((2 * total / 3) / self.step)) * self.step
				mid = int(round((total / 6) / self.step)) * self.step
				low = total - heavy - mid
		heavy, mid, low = snap_triplet_to_grid((heavy, mid, low), total, self.step)
		triples = [(heavy, mid, low), (mid, heavy, low), (mid, low, heavy)]
		self.actions = [alloc_to_action_idx(env, t) for t in triples]
		self.t = 0

	def reset(self):
		self.t = 0

	def act(self, obs):
		a = self.actions[self.t % 3]
		self.t += 1
		return a

class RoundRobinAgent:
	def __init__(self, env_single):
		self.env = env_single
		self.total = sum(env_single.allocations[0])
		steps = set()
		for a in env_single.allocations:
			steps.update(a)
		steps.discard(0)
		import math
		self.step = 1 if not steps else math.gcd(*list(steps))
		self.counter = 0

	def select_action(self, obs, t):
		base = self.total // len(self.env.cfg.slices)
		rem = self.total - base * len(self.env.cfg.slices)
		parts = [base] * len(self.env.cfg.slices)
		for i in range(rem):
			idx = (self.counter + t + i) % len(parts)
			parts[idx] += 1
		parts = [int(round(p / self.step) * self.step) for p in parts]
		parts = list(snap_triplet_to_grid_agent(tuple(parts), self.total, self.step))
		try:
			ai = alloc_to_action_idx(self.env, parts)
		except Exception:
			ai = 0
		self.counter += 1
		return ai

class ProportionalFairPolicy:
	def __init__(self, env):
		self.env = env
		self.step = infer_prb_step(env)
		self.total = env.cfg.TOTAL_PRBS
		self.meters = {s: SimpleMeter(10) for s in env.cfg.slices}
		self.t = 0

	def reset(self):
		for m in self.meters.values():
			m.buf = []

	def act(self, obs):
		# Extract queues from obs (assuming obs is [q1, thr1, delay1, loss1, q2, ..., ] for slices)
		queues = {}
		idx = 0
		for s in self.env.cfg.slices:
			queues[s] = obs[idx] * self.env.cfg.buffers[s].max_packets  # Denormalize queue
			idx += 4  # Skip thr, delay, loss

		total_q = sum(queues.values()) or 1.0
		fractions = {s: queues[s] / total_q for s in queues}
		desired = {s: fractions[s] * self.total for s in fractions}
		alloc = (desired['URLLC'], desired['eMBB'], desired['mMTC'])
		snapped = snap_triplet_to_grid(alloc, self.total, self.step)
		try:
			return alloc_to_action_idx(self.env, snapped)
		except ValueError:
			return 0  # Fallback to first action

class ProportionalFairAgent:
	def __init__(self, env_single):
		self.env = env_single
		self.total = sum(env_single.allocations[0])
		steps = set()
		for a in env_single.allocations:
			steps.update(a)
		steps.discard(0)
		import math
		self.step = 1 if not steps else math.gcd(*list(steps))
		self.long_term_thr = {s: 1.0 for s in env_single.cfg.slices}

	def select_action(self, obs, t):
		queues = {}
		idx = 0
		for s in self.env.cfg.slices:
			try:
				qnorm = float(obs[idx])
			except Exception:
				qnorm = 0.0
			queues[s] = qnorm * self.env.cfg.buffers[s].max_packets if hasattr(self.env.cfg, 'buffers') else qnorm
			idx += 4

		pf_weights = {}
		for s in queues:
			denom = self.long_term_thr.get(s, 1.0)
			pf_weights[s] = (queues[s] + 1e-6) / (denom + 1e-6)
		total_w = sum(pf_weights.values()) or 1.0
		desired = {s: pf_weights[s] / total_w * self.total for s in pf_weights}
		alloc = (desired['URLLC'], desired['eMBB'], desired['mMTC'])
		snapped = snap_triplet_to_grid_agent(alloc, self.total, self.step)
		try:
			ai = alloc_to_action_idx(self.env, snapped)
		except Exception:
			ai = 0
		return ai
