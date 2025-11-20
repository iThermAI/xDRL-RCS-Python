import numpy as np


def compute_kpis(env, steps_run: int):
	per_slice = {}
	total_bits = total_deliv = total_lost_ch = total_drop = 0
	seconds = steps_run * (env.cfg.TTI_ms / 1000.0)
	for name in env.slices:
		c = env.counters[name]
		thr_mbps = (c["delivered_bits"] / seconds) / 1e6 if seconds > 0 else 0.0
		avg_delay_ms = env.delay_m[name].avg
		denom = c["delivered_pkts"] + c["lost_channel_pkts"] + c["dropped_buffer_pkts"]
		loss = (c["lost_channel_pkts"] + c["dropped_buffer_pkts"]) / denom if denom > 0 else 0.0
		per_slice[name] = {"throughput_mbps": thr_mbps, "delay_ms": avg_delay_ms, "loss": loss}
		total_bits += c["delivered_bits"]; total_deliv += c["delivered_pkts"]
		total_lost_ch += c["lost_channel_pkts"]; total_drop += c["dropped_buffer_pkts"]
	overall_thr = (total_bits / seconds) / 1e6 if seconds > 0 else 0.0
	denom_all = total_deliv + total_lost_ch + total_drop
	overall_loss = (total_lost_ch + total_drop) / denom_all if denom_all > 0 else 0.0
	overall_delay = float(np.mean([per_slice[s]["delay_ms"] for s in env.slices]))
	return per_slice, {"throughput_mbps": overall_thr, "delay_ms": overall_delay, "loss": overall_loss}

def eval_policy_env(policy_maker, env_fn, episodes: int = 5, base_seed: int = 2024):
	env = env_fn()
	per_slice_acc = {s: {"throughput_mbps": 0.0, "delay_ms": 0.0, "loss": 0.0} for s in env.slices}
	overall_acc = {"throughput_mbps": 0.0, "delay_ms": 0.0, "loss": 0.0}
	for ep in range(episodes):
		env = env_fn()
		obs, _ = env.reset(seed=base_seed + ep)
		policy = policy_maker(env)
		if hasattr(policy, "reset"): policy.reset()
		steps = 0
		while True:
			action = policy.act(obs)
			obs, r, term, trunc, info = env.step(action)
			steps += 1
			if term or trunc: break
		ps, ov = compute_kpis(env, steps)
		for s in env.slices:
			for k in per_slice_acc[s]: per_slice_acc[s][k] += ps[s][k]
		for k in overall_acc: overall_acc[k] += ov[k]
	for s in per_slice_acc:
		for k in per_slice_acc[s]: per_slice_acc[s][k] /= episodes
	for k in overall_acc: overall_acc[k] /= episodes
	return per_slice_acc, overall_acc

def eval_trained_model_env(model, env_fn, episodes: int = 5, base_seed: int = 2024):
	env = env_fn()
	per_slice_acc = {s: {"throughput_mbps": 0.0, "delay_ms": 0.0, "loss": 0.0} for s in env.slices}
	overall_acc = {"throughput_mbps": 0.0, "delay_ms": 0.0, "loss": 0.0}
	for ep in range(episodes):
		env = env_fn()
		obs, _ = env.reset(seed=base_seed + ep)
		steps = 0
		while True:
			action, _ = model.predict(obs, deterministic=True)
			obs, r, term, trunc, info = env.step(action)
			steps += 1
			if term or trunc: break
		ps, ov = compute_kpis(env, steps)
		for s in env.slices:
			for k in per_slice_acc[s]: per_slice_acc[s][k] += ps[s][k]
		for k in overall_acc: overall_acc[k] += ov[k]
	for s in per_slice_acc:
		for k in per_slice_acc[s]: per_slice_acc[s][k] /= episodes
	for k in overall_acc: overall_acc[k] /= episodes
	return per_slice_acc, overall_acc

def _compute_ue_kpis(env, steps_run: int):
    per_slice_ue = {}
    seconds = steps_run * (env.cfg.TTI_ms / 1000.0)
    for s in env.slices:
        n = env.ue_counts[s]; thr=[]; dly=[]; los=[]
        for u in range(n):
            c = env._ue_counters[s][u]
            thr_u = (c["delivered_bits"] / seconds) / 1e6 if seconds > 0 else 0.0
            dly_u = env._ue_delay_m[s][u].avg
            denom_u = c["delivered_pkts"] + c["lost_channel_pkts"] + c["dropped_buffer_pkts"]
            los_u = (c["lost_channel_pkts"] + c["dropped_buffer_pkts"]) / denom_u if denom_u > 0 else 0.0
            thr.append(thr_u); dly.append(dly_u); los.append(los_u)
        per_slice_ue[s] = {"throughput_mbps": thr, "delay_ms": dly, "loss": los}
    return per_slice_ue

def _eval_model_or_policy_ue(model_or_policy, env_fn, *, is_model: bool, episodes: int, base_seed: int, burn_in: int = 200):
    sums = counts = viol_sums = viol_counts = None
    for ep in range(episodes):
        env = env_fn()
        obs, _ = env.reset(seed=base_seed + ep)
        t = 0; steps = 0
        if sums is None:
            sums = {s: {"throughput_mbps": np.zeros(env.ue_counts[s]),
                        "delay_ms": np.zeros(env.ue_counts[s]),
                        "loss": np.zeros(env.ue_counts[s])} for s in env.slices}
            counts = {s: 0 for s in env.slices}
            viol_sums = {s: np.zeros(env.ue_counts[s]) for s in env.slices}
            viol_counts = {s: 0 for s in env.slices}
        while True:
            action = (model_or_policy.predict(obs, deterministic=True)[0] if is_model else model_or_policy.act(obs))
            obs, r, term, trunc, info = env.step(action); steps += 1
            if t >= burn_in:
                for s in env.slices:
                    sla = env.cfg.slas[s]; n = env.ue_counts[s]
                    for u in range(n):
                        thr_u = env._ue_thr_m[s][u].avg
                        dly_u = env._ue_delay_m[s][u].avg
                        c = env._ue_counters[s][u]
                        denom = c["delivered_pkts"] + c["lost_channel_pkts"] + c["dropped_buffer_pkts"]
                        loss_u = (c["lost_channel_pkts"] + c["dropped_buffer_pkts"]) / denom if denom > 0 else 0.0
                        violated = int((thr_u < sla.min_throughput_mbps) or (dly_u > sla.max_delay_ms) or (loss_u > sla.max_loss))
                        viol_sums[s][u] += violated
                for s in env.slices: viol_counts[s] += 1
            t += 1
            if term or trunc: break
        per_slice_ue_ep = _compute_ue_kpis(env, steps)
        for s in env.slices:
            for k in ("throughput_mbps", "delay_ms", "loss"):
                sums[s][k] += np.array(per_slice_ue_ep[s][k])
            counts[s] += 1
    per_slice_ue_avg = {s: {k: (sums[s][k] / max(1, counts[s])).tolist() for k in sums[s]} for s in sums}
    ue_violation_rate = {s: (viol_sums[s] / max(1, viol_counts[s])).tolist() for s in viol_sums}
    return per_slice_ue_avg, ue_violation_rate
