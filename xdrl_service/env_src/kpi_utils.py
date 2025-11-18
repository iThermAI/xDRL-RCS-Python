import numpy as np
from config_src.initializer import CFG


# REAL SLICE METRICS EXTRACTION - IMPROVED
def safe_mean(data):
	"""Compute mean of data, return 0 if data is empty"""
	return np.mean(data) if data else 0.0

def calculate_episode_kpis(slice_data, total_steps):
	weights = {'URLLC': 0.5, 'eMBB': 0.3, 'mMTC': 0.2}

	avg_throughput = sum(weights[s] * safe_mean(slice_data[s]['throughput']) for s in weights)
	avg_delay = sum(weights[s] * safe_mean(slice_data[s]['delay']) for s in weights)
	avg_packet_drop = sum(weights[s] * safe_mean(slice_data[s]['packet_drop']) for s in weights)

	total_violations = sum(slice_data[s]['sla_violations'] for s in weights)
	total_possible_violations = total_steps * len(weights)
	sla_compliance = 1.0 - (total_violations / total_possible_violations) if total_possible_violations > 0 else 1.0

	return {
		'throughput': avg_throughput,
		'delay': avg_delay,
		'packet_drop': avg_packet_drop,
		'sla_compliance': sla_compliance
	}

def enhanced_evaluate_with_episodes(model, env, num_episodes=100):
	rewards = []
	kpis = []
	all_slice_metrics = []
	allocation_history = []

	for ep in range(num_episodes):
		obs = env.reset()
		if isinstance(obs, tuple):
			obs = obs[0]

		ep_reward = 0
		step_count = 0

		slice_data = {
			'URLLC': {'throughput': [], 'delay': [], 'packet_drop': [], 'sla_violations': 0, 'allocations': []},
			'eMBB': {'throughput': [], 'delay': [], 'packet_drop': [], 'sla_violations': 0, 'allocations': []},
			'mMTC': {'throughput': [], 'delay': [], 'packet_drop': [], 'sla_violations': 0, 'allocations': []}
		}

		done = [False]
		while not done[0] and step_count < 1000:
			if hasattr(model, 'predict'):
				action, _ = model.predict(obs, deterministic=True)
			else:
				action = model.select_action(obs, step_count)

			obs, reward, done, info = env.step(action)
			if isinstance(obs, tuple):
				obs = obs[0]

			r_val = reward[0] if isinstance(reward, (list, np.ndarray)) else reward
			ep_reward += r_val

			if 'alloc' in info:
				alloc = info['alloc']
				for i, slice_name in enumerate(['URLLC', 'eMBB', 'mMTC']):
					slice_data[slice_name]['allocations'].append(alloc[i])

			env_instance = env.envs[0] if hasattr(env, 'envs') else env

			for s in ['URLLC', 'eMBB', 'mMTC']:
				if hasattr(env_instance, 'thr_m') and s in env_instance.thr_m:
					thr_mbps = env_instance.thr_m[s].avg
					delay_ms = env_instance.delay_m[s].avg
					packet_drop = env_instance.loss_m[s].avg

					slice_data[s]['throughput'].append(thr_mbps)
					slice_data[s]['delay'].append(delay_ms)
					slice_data[s]['packet_drop'].append(packet_drop)

					sla = CFG.slas[s]
					if (thr_mbps < sla.min_throughput_mbps or
						delay_ms > sla.max_delay_ms or
						packet_drop > sla.max_loss):
						slice_data[s]['sla_violations'] += 1

			step_count += 1

		rewards.append(ep_reward)

		episode_kpis = calculate_episode_kpis(slice_data, step_count)
		kpis.append(episode_kpis)

		episode_slice_metrics = {}
		for s in ['URLLC', 'eMBB', 'mMTC']:
			episode_slice_metrics[s] = {
				'throughput': safe_mean(slice_data[s]['throughput']),
				'delay': safe_mean(slice_data[s]['delay']),
				'packet_drop': safe_mean(slice_data[s]['packet_drop']),
				'sla_violations': slice_data[s]['sla_violations'],
				'sla_compliance': 1.0 - (slice_data[s]['sla_violations'] / step_count) if step_count > 0 else 1.0,
				'avg_allocation': safe_mean(slice_data[s]['allocations'])
			}
		all_slice_metrics.append(episode_slice_metrics)

	return rewards, kpis, all_slice_metrics

# XAI Model Wrapper for Evaluation
class XAIModelWrapper:
	"""Wrapper for XAI model to work with original environment"""
	def __init__(self, xai_model, important_indices, original_feature_count):
		self.xai_model = xai_model
		self.important_indices = important_indices
		self.original_feature_count = original_feature_count

	def predict(self, observation, deterministic=True):
		# Prune observation to important features only
		if isinstance(observation, np.ndarray) and len(observation.shape) > 1:
			# Batch observation
			pruned_obs = observation[:, self.important_indices]
		else:
			# Single observation
			pruned_obs = observation[self.important_indices]

		return self.xai_model.predict(pruned_obs, deterministic=deterministic)

def evaluate_xai_model_on_original_env(xai_model, original_env, important_indices, num_episodes=50):
	"""Evaluate XAI model on the original environment using the wrapper"""
	wrapper = XAIModelWrapper(xai_model, important_indices, original_env.observation_space.shape[0])
	return enhanced_evaluate_with_episodes(wrapper, original_env, num_episodes)

# Quality Check Function
def check_results_quality(original_metrics, xai_metrics, algo_name):
	print(f"🔍 Quality check for {algo_name}:")

	for slice_name in ['URLLC', 'eMBB', 'mMTC']:
		orig_tp = [ep[slice_name]['throughput'] for ep in original_metrics if slice_name in ep]
		xai_tp = [ep[slice_name]['throughput'] for ep in xai_metrics if slice_name in ep]

		orig_mean = safe_mean(orig_tp)
		xai_mean = safe_mean(xai_tp)

		print(f"   {slice_name}: Original={orig_mean:.3f}, XAI={xai_mean:.3f}")

		if xai_mean == 0 and orig_mean > 0:
			print(f"   ⚠️  WARNING: Zero throughput for {slice_name} in XAI model!")

def evaluate_heuristic(agent, env_vec, num_episodes=100):
	"""Evaluate heuristic agent with enhanced evaluation"""
	env_single = env_vec.envs[0] if hasattr(env_vec, 'envs') else env_vec

	rewards = []
	kpis = []
	all_slice_metrics = []

	for ep in range(num_episodes):
		reset_res = env_single.reset()
		obs = reset_res[0] if isinstance(reset_res, tuple) else reset_res

		ep_reward = 0.0
		step_count = 0
		slice_data = {
			'URLLC': {'throughput': [], 'delay': [], 'packet_drop': [], 'sla_violations': 0, 'allocations': []},
			'eMBB': {'throughput': [], 'delay': [], 'packet_drop': [], 'sla_violations': 0, 'allocations': []},
			'mMTC': {'throughput': [], 'delay': [], 'packet_drop': [], 'sla_violations': 0, 'allocations': []}
		}

		terminated = False
		truncated = False
		while not (terminated or truncated) and step_count < 1000:
			action = agent.select_action(obs, step_count)
			step_res = env_single.step(action)

			if len(step_res) == 5:
				obs, reward, terminated, truncated, info = step_res
			else:
				obs, reward, done, info = step_res
				terminated, truncated = done, False

			if isinstance(reward, (list, np.ndarray)):
				r_val = reward[0]
			else:
				r_val = reward
			ep_reward += r_val
			step_count += 1

			if 'alloc' in info:
				alloc = info['alloc']
				for i, slice_name in enumerate(['URLLC', 'eMBB', 'mMTC']):
					slice_data[slice_name]['allocations'].append(alloc[i])

			if hasattr(env_single, 'thr_m') and hasattr(env_single, 'delay_m') and hasattr(env_single, 'loss_m'):
				for s in ['URLLC', 'eMBB', 'mMTC']:
					thr_mbps = env_single.thr_m[s].avg
					delay_ms = env_single.delay_m[s].avg
					packet_drop = env_single.loss_m[s].avg

					slice_data[s]['throughput'].append(thr_mbps)
					slice_data[s]['delay'].append(delay_ms)
					slice_data[s]['packet_drop'].append(packet_drop)

					if (thr_mbps < CFG.slas[s].min_throughput_mbps or
						delay_ms > CFG.slas[s].max_delay_ms or
						packet_drop > CFG.slas[s].max_loss):
						slice_data[s]['sla_violations'] += 1

		rewards.append(ep_reward)

		episode_kpis = calculate_episode_kpis(slice_data, step_count)
		kpis.append(episode_kpis)

		episode_slice_metrics = {}
		for s in ['URLLC', 'eMBB', 'mMTC']:
			episode_slice_metrics[s] = {
				'throughput': safe_mean(slice_data[s]['throughput']),
				'delay': safe_mean(slice_data[s]['delay']),
				'packet_drop': safe_mean(slice_data[s]['packet_drop']),
				'sla_violations': slice_data[s]['sla_violations'],
				'sla_compliance': 1.0 - (slice_data[s]['sla_violations'] / step_count) if step_count > 0 else 1.0,
				'avg_allocation': safe_mean(slice_data[s]['allocations'])
			}
		all_slice_metrics.append(episode_slice_metrics)

	return rewards, kpis, all_slice_metrics
