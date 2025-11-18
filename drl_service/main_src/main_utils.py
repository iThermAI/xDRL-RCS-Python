import numpy as np
from config_src.initializer import CFG
from config_src.global_weights import *
from model_src.save_utils import save_scenario_summary
from model_src.ue_utils import UERoundRobin, UEProportionalFair
from env_src.env_utils import RoundRobinPolicy, ProportionalFairPolicy
from env_src.kpi_utils import (
	eval_policy_env,
	eval_trained_model_env,
	_eval_model_or_policy_ue)

from env_src.log_utils import (
	plot_curriculum_logs,
	sla_violation_rate_env,
	sla_violations_over_time_env)

from env_src.plot_utils import (
	plot_compare,
	plot_sla_violations,
	plot_sla_violation_bars,
	plot_kpi_penalty_shares,
	plot_ue_bars,
	plot_ue_violation_bars)

from model_src.train_utils import (
	train_curriculum_v4,
	make_balanced_env_v3,
	make_balanced_env_v3_with_ues,
	make_balanced_env_v3_with_ues_metrics,
	_stage_config)


def run():
	# horizons
	PPO_STEPS = (120_000, 120_000, 150_000)
	A2C_STEPS = (120_000, 120_000, 150_000)
	DQN_STEPS = (120_000, 120_000, 150_000)

	# train
	a2c_model, a2c_logs, _ = train_curriculum_v4("A2C", steps=A2C_STEPS, seed=CFG.base_seed+615)
	ppo_model, ppo_logs, _ = train_curriculum_v4("PPO", steps=PPO_STEPS, seed=CFG.base_seed+613)
	dqn_model, dqn_logs, _ = train_curriculum_v4("DQN", steps=DQN_STEPS, seed=CFG.base_seed+617)

	# plots
	plot_curriculum_logs(ppo_logs, "PPO — Curriculum")
	plot_curriculum_logs(a2c_logs, "A2C — Curriculum")
	plot_curriculum_logs(dqn_logs, "DQN — Curriculum")

	EvalEnv = lambda: make_balanced_env_v3(_stage_config(3))(CFG)

	rr_slice, rr_overall = eval_policy_env(lambda e: RoundRobinPolicy(e), EvalEnv, episodes=5, base_seed=777)
	pf_slice, pf_overall = eval_policy_env(lambda e: ProportionalFairPolicy(e), EvalEnv, episodes=5, base_seed=777)

	ppo_slice, ppo_overall = eval_trained_model_env(ppo_model, EvalEnv, episodes=5, base_seed=889)
	a2c_slice, a2c_overall = eval_trained_model_env(a2c_model, EvalEnv, episodes=5, base_seed=890)
	dqn_slice, dqn_overall = eval_trained_model_env(dqn_model, EvalEnv, episodes=5, base_seed=891)

	ALL = {
		"RoundRobin":       {"per_slice": rr_slice,  "overall": rr_overall},
		"ProportionalFair": {"per_slice": pf_slice,  "overall": pf_overall},
		"PPO":              {"per_slice": ppo_slice, "overall": ppo_overall},
		"A2C":              {"per_slice": a2c_slice, "overall": a2c_overall},
		"DQN":              {"per_slice": dqn_slice, "overall": dqn_overall},
	}
	plot_compare(ALL, title_prefix="DRL (PPO, A2C, DQN) vs Baselines")

	# Example config snapshot (pull from your env or globals)
	cfg_snapshot = {
		"URLLC_THR_WEIGHT": URLLC_THR_WEIGHT,
		"URLLC_DELAY_WEIGHT": URLLC_DELAY_WEIGHT,
		"URLLC_LOSS_WEIGHT": URLLC_LOSS_WEIGHT,
		"EMBB_THR_WEIGHT": EMBB_THR_WEIGHT,
		"EMBB_DELAY_WEIGHT": EMBB_DELAY_WEIGHT,
		"EMBB_LOSS_WEIGHT": EMBB_LOSS_WEIGHT,
		"MMTC_THR_WEIGHT": MMTC_THR_WEIGHT,
		"MMTC_DELAY_WEIGHT": MMTC_DELAY_WEIGHT,
		"MMTC_LOSS_WEIGHT": MMTC_LOSS_WEIGHT,
		"lambda_thr": 1.0,
		"lambda_dly": 1.0,
		"lambda_los": 1.0,
		"switching_cost_alpha": 0.06,
		"adaptive_mu": True,
		"slice_weights": {"URLLC": 1.0, "eMBB": 1.0, "mMTC": 1.0},
	}

	# Compute SLA rates if you want
	sla_rates = sla_violation_rate_env(ppo_model, EvalEnv, episodes=5)

	# Save detailed report
	save_scenario_summary("S2_URLLC_Priority", ALL, config=cfg_snapshot, sla_rates=sla_rates)

	ppo_viol = sla_violations_over_time_env(ppo_model, EvalEnv, is_model=True, episodes=3)
	plot_sla_violations(ppo_viol, title="PPO — SLA Violations (Balanced v3)")

	a2c_viol = sla_violations_over_time_env(a2c_model, EvalEnv, is_model=True, episodes=3)
	plot_sla_violations(a2c_viol, title="A2C — SLA Violations (Balanced v3)")

	dqn_viol = sla_violations_over_time_env(dqn_model, EvalEnv, is_model=True, episodes=3)
	plot_sla_violations(dqn_viol, title="DQN — SLA Violations (Balanced v3)")

	pf_viol = sla_violations_over_time_env(ProportionalFairPolicy(EvalEnv()), EvalEnv, is_model=False, episodes=3)
	plot_sla_violations(pf_viol, title="PF — SLA Violations (Balanced v3)")

	results = {
		"PPO":              sla_violation_rate_env(ppo_model, EvalEnv, is_model=True,  episodes=3, burn_in=200),
		"A2C":              sla_violation_rate_env(a2c_model, EvalEnv, is_model=True,  episodes=3, burn_in=200),
		"DQN":              sla_violation_rate_env(dqn_model, EvalEnv, is_model=True,  episodes=3, burn_in=200),
		"ProportionalFair": sla_violation_rate_env(ProportionalFairPolicy(EvalEnv()),  EvalEnv, is_model=False, episodes=3, burn_in=200),
		"RoundRobin":       sla_violation_rate_env(RoundRobinPolicy(EvalEnv()),        EvalEnv, is_model=False, episodes=3, burn_in=200),
	}
	import pprint; pprint.pp(results, width=120)
	plot_sla_violation_bars(results, title="SLA Violation Rate by Slice and Algorithm (Balanced v3)")

	UE_COUNTS_12 = {"URLLC": 4, "eMBB": 4, "mMTC": 4}
	DEFAULT_UE_ALLOCATORS = {"URLLC": UEProportionalFair(eps=5e-3, decay=0.98),
							"eMBB":  UEProportionalFair(eps=5e-3, decay=0.98),
							"mMTC":  UERoundRobin()}

	EvalEnvUE = lambda: make_balanced_env_v3_with_ues(
		_stage_config(3), prb_step=1, adaptive_mu=True,
		ue_counts=UE_COUNTS_12, ue_allocators=DEFAULT_UE_ALLOCATORS
	)(CFG)

	rr_slice_ue,  rr_overall_ue  = eval_policy_env(lambda e: RoundRobinPolicy(e),       EvalEnvUE, episodes=3, base_seed=1777)
	pf_slice_ue,  pf_overall_ue  = eval_policy_env(lambda e: ProportionalFairPolicy(e), EvalEnvUE, episodes=3, base_seed=1777)
	ppo_slice_ue, ppo_overall_ue = eval_trained_model_env(ppo_model, EvalEnvUE, episodes=3, base_seed=1889)
	a2c_slice_ue, a2c_overall_ue = eval_trained_model_env(a2c_model, EvalEnvUE, episodes=3, base_seed=1890)
	dqn_slice_ue, dqn_overall_ue = eval_trained_model_env(dqn_model, EvalEnvUE, episodes=3, base_seed=1891)

	ALL_UE = {
		"RoundRobin (UE)":       {"per_slice": rr_slice_ue,  "overall": rr_overall_ue},
		"ProportionalFair (UE)": {"per_slice": pf_slice_ue,  "overall": pf_overall_ue},
		"PPO (UE)":              {"per_slice": ppo_slice_ue, "overall": ppo_overall_ue},
		"A2C (UE)":              {"per_slice": a2c_slice_ue, "overall": a2c_overall_ue},
		"DQN (UE)":              {"per_slice": dqn_slice_ue, "overall": dqn_overall_ue},
	}
	plot_compare(ALL_UE, title_prefix="DRL (PPO, A2C, DQN) vs Baselines — with UE layer")

	results_ue = {
		"PPO (UE)":              sla_violation_rate_env(ppo_model, EvalEnvUE, is_model=True,  episodes=3, burn_in=200),
		"A2C (UE)":              sla_violation_rate_env(a2c_model, EvalEnvUE, is_model=True,  episodes=3, burn_in=200),
		"DQN (UE)":              sla_violation_rate_env(dqn_model, EvalEnvUE, is_model=True,  episodes=3, burn_in=200),
		"ProportionalFair (UE)": sla_violation_rate_env(ProportionalFairPolicy(EvalEnvUE()),  EvalEnvUE, is_model=False, episodes=3, burn_in=200),
		"RoundRobin (UE)":       sla_violation_rate_env(RoundRobinPolicy(EvalEnvUE()),        EvalEnvUE, is_model=False, episodes=3, burn_in=200),
	}
	plot_sla_violation_bars(results_ue, title="UE-aware env — SLA Violation by Slice/Algo")

	# STEP 4: Run one rollout to log per-KPI penalty contributions
	# Choose which model and environment you want to analyze
	env = EvalEnv()   # You can also use EvalEnvUE() or EvalEnvUE_M() for UE-aware version
	obs, _ = env.reset(seed=123)

	done = False
	while not done:
		# Let PPO (or any trained model) act in the environment
		action, _ = ppo_model.predict(obs, deterministic=True)
		obs, reward, term, trunc, info = env.step(action)
		done = term or trunc

	# Now the environment contains your per-step per-KPI penalty logs
	print("Rollout complete. Logged per-KPI penalty shares for each slice.")

	plot_kpi_penalty_shares(env, "PPO — KPI Penalty Contributions")
	print("\nAverage per-KPI penalty share per slice:")
	for s in env.slices:
		logs = env.penalty_log_kpi[s]
		T = len(logs["thr"])
		if T == 0:
			continue
		avg = {k: float(np.mean(v)) for k, v in logs.items()}
		print(f"  {s}:  Thr={avg['thr']:.2f}, Delay={avg['delay']:.2f}, Loss={avg['loss']:.2f}")

	# Build metrics-enabled env (Stage-3)
	EvalEnvUE_M = lambda: make_balanced_env_v3_with_ues_metrics(
		_stage_config(3), prb_step=1, adaptive_mu=True,
		ue_counts=UE_COUNTS_12, ue_allocators=DEFAULT_UE_ALLOCATORS
	)(CFG)

	# Example with PPO
	per_slice_ue_avg, ue_violation_rate = _eval_model_or_policy_ue(
		ppo_model, EvalEnvUE_M, is_model=True, episodes=3, base_seed=2889, burn_in=200
	)
	plot_ue_bars(per_slice_ue_avg, "throughput_mbps", title_prefix="PPO (UE-aware)")
	plot_ue_bars(per_slice_ue_avg, "delay_ms",        title_prefix="PPO (UE-aware)")
	plot_ue_bars(per_slice_ue_avg, "loss",            title_prefix="PPO (UE-aware)")
	plot_ue_violation_bars(ue_violation_rate,         title_prefix="PPO (UE-aware)")

	# A2C
	per_slice_ue_avg_a2c, ue_violation_rate_a2c = _eval_model_or_policy_ue(
		a2c_model, EvalEnvUE_M, is_model=True, episodes=3, base_seed=2890, burn_in=200
	)
	plot_ue_bars(per_slice_ue_avg_a2c, "throughput_mbps", "A2C (UE-aware)")
	plot_ue_bars(per_slice_ue_avg_a2c, "delay_ms",        "A2C (UE-aware)")
	plot_ue_bars(per_slice_ue_avg_a2c, "loss",            "A2C (UE-aware)")
	plot_ue_violation_bars(ue_violation_rate_a2c,         "A2C (UE-aware)")

	# DQN
	per_slice_ue_avg_dqn, ue_violation_rate_dqn = _eval_model_or_policy_ue(
		dqn_model, EvalEnvUE_M, is_model=True, episodes=3, base_seed=2891, burn_in=200
	)
	plot_ue_bars(per_slice_ue_avg_dqn, "throughput_mbps", "DQN (UE-aware)")
	plot_ue_bars(per_slice_ue_avg_dqn, "delay_ms",        "DQN (UE-aware)")
	plot_ue_bars(per_slice_ue_avg_dqn, "loss",            "DQN (UE-aware)")
	plot_ue_violation_bars(ue_violation_rate_dqn,         "DQN (UE-aware)")

	# RoundRobin baseline
	per_slice_ue_avg_rr, ue_violation_rate_rr = _eval_model_or_policy_ue(
		RoundRobinPolicy(EvalEnvUE_M()), EvalEnvUE_M, is_model=False, episodes=3, base_seed=2977, burn_in=200
	)
	plot_ue_bars(per_slice_ue_avg_rr, "throughput_mbps", "RoundRobin (UE-aware)")
	plot_ue_bars(per_slice_ue_avg_rr, "delay_ms",        "RoundRobin (UE-aware)")
	plot_ue_bars(per_slice_ue_avg_rr, "loss",            "RoundRobin (UE-aware)")
	plot_ue_violation_bars(ue_violation_rate_rr,         "RoundRobin (UE-aware)")

	# ProportionalFair baseline
	per_slice_ue_avg_pf, ue_violation_rate_pf = _eval_model_or_policy_ue(
		ProportionalFairPolicy(EvalEnvUE_M()), EvalEnvUE_M, is_model=False, episodes=3, base_seed=2978, burn_in=200
	)
	plot_ue_bars(per_slice_ue_avg_pf, "throughput_mbps", "ProportionalFair (UE-aware)")
	plot_ue_bars(per_slice_ue_avg_pf, "delay_ms",        "ProportionalFair (UE-aware)")
	plot_ue_bars(per_slice_ue_avg_pf, "loss",            "ProportionalFair (UE-aware)")
	plot_ue_violation_bars(ue_violation_rate_pf,         "ProportionalFair (UE-aware)")
