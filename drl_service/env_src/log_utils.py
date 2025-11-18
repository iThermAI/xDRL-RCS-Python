import matplotlib.pyplot as plt
from stable_baselines3.common.callbacks import BaseCallback


class RewardLoggerCallback(BaseCallback):
	def __init__(self):
		super().__init__()
		self.timesteps: list[int] = []
		self.ep_rewards: list[float] = []
	def _on_step(self) -> bool:
		for info in self.locals.get("infos") or []:
			if "episode" in info:
				self.ep_rewards.append(info["episode"]["r"])
				self.timesteps.append(self.num_timesteps)
		return True

def plot_curriculum_logs(logs, title: str):
	plt.figure(figsize=(9, 5))
	for stage, x, y in logs:
		if len(x) == 0: continue
		plt.plot(x, y, label=f"{title} — {stage}", alpha=0.7)
	plt.xlabel("Timesteps"); plt.ylabel("Episode return")
	plt.title(title); plt.legend(); plt.grid(True, alpha=0.3); plt.show()

def sla_violations_over_time_env(model_or_policy, env_fn, is_model: bool = True, episodes: int = 3, base_seed: int = 1234):
	env = env_fn()
	violations = {s: [] for s in env.slices}
	for ep in range(episodes):
		env = env_fn()
		obs, _ = env.reset(seed=base_seed + ep)
		while True:
			action = (model_or_policy.predict(obs, deterministic=True)[0] if is_model else model_or_policy.act(obs))
			obs, r, term, trunc, info = env.step(action)
			for s in env.slices:
				thr = env.thr_m[s].avg; dly = env.delay_m[s].avg; los = env.loss_m[s].avg; sla = env.cfg.slas[s]
				violated = int((thr < sla.min_throughput_mbps) or (dly > sla.max_delay_ms) or (los > sla.max_loss))
				violations[s].append(violated)
			if term or trunc: break
	return violations

def sla_violation_rate_env(model_or_policy, env_fn, is_model: bool = True, episodes: int = 3, base_seed: int = 2024, burn_in: int = 200):
	env = env_fn()
	counts = {s: {"viol": 0, "total": 0} for s in env.slices}
	for ep in range(episodes):
		env = env_fn()
		obs, _ = env.reset(seed=base_seed + ep)
		t = 0
		while True:
			action = (model_or_policy.predict(obs, deterministic=True)[0] if is_model else model_or_policy.act(obs))
			obs, r, term, trunc, info = env.step(action)
			if t >= burn_in:
				for s in env.slices:
					thr = env.thr_m[s].avg; dly = env.delay_m[s].avg; los = env.loss_m[s].avg; sla = env.cfg.slas[s]
					violated = (thr < sla.min_throughput_mbps) or (dly > sla.max_delay_ms) or (los > sla.max_loss)
					counts[s]["viol"] += int(violated); counts[s]["total"] += 1
			t += 1
			if term or trunc: break
	return {s: (counts[s]["viol"] / max(1, counts[s]["total"])) for s in env.slices}
