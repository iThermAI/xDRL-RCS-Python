import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# Visualization Functions
def plot_comprehensive_comparison(all_results):
	"""Create comprehensive comparison plots with REAL data"""
	if not all_results:
		print("No results to plot")
		return

	algorithms = list(all_results.keys())

	metrics_data = []
	for algo in algorithms:
		# original
		orig = all_results[algo].get('original', {})
		if orig:
			orig_rewards = orig.get('rewards', [])
			orig_kpis = orig.get('kpis', [])
			orig_reward = np.mean(orig_rewards) if orig_rewards else 0
			orig_throughput = np.mean([k['throughput'] for k in orig_kpis]) if orig_kpis else 0
			orig_delay = np.mean([k['delay'] for k in orig_kpis]) if orig_kpis else 0
			orig_drop = np.mean([k['packet_drop'] for k in orig_kpis]) if orig_kpis else 0
			orig_sla = np.mean([k['sla_compliance'] for k in orig_kpis]) if orig_kpis else 0
			metrics_data.append({'Algorithm': algo, 'Type': 'Original', 'Metric': 'Reward', 'Value': orig_reward})
			metrics_data.append({'Algorithm': algo, 'Type': 'Original', 'Metric': 'Throughput', 'Value': orig_throughput})
			metrics_data.append({'Algorithm': algo, 'Type': 'Original', 'Metric': 'Delay', 'Value': orig_delay})
			metrics_data.append({'Algorithm': algo, 'Type': 'Original', 'Metric': 'Packet Drop', 'Value': orig_drop})
			metrics_data.append({'Algorithm': algo, 'Type': 'Original', 'Metric': 'SLA Compliance', 'Value': orig_sla})
		# xai
		xai = all_results[algo].get('xai', {})
		if xai:
			xai_rewards = xai.get('rewards', [])
			xai_kpis = xai.get('kpis', [])
			xai_reward = np.mean(xai_rewards) if xai_rewards else 0
			xai_throughput = np.mean([k['throughput'] for k in xai_kpis]) if xai_kpis else 0
			xai_delay = np.mean([k['delay'] for k in xai_kpis]) if xai_kpis else 0
			xai_drop = np.mean([k['packet_drop'] for k in xai_kpis]) if xai_kpis else 0
			xai_sla = np.mean([k['sla_compliance'] for k in xai_kpis]) if xai_kpis else 0
			metrics_data.append({'Algorithm': algo, 'Type': 'XAI', 'Metric': 'Reward', 'Value': xai_reward})
			metrics_data.append({'Algorithm': algo, 'Type': 'XAI', 'Metric': 'Throughput', 'Value': xai_throughput})
			metrics_data.append({'Algorithm': algo, 'Type': 'XAI', 'Metric': 'Delay', 'Value': xai_delay})
			metrics_data.append({'Algorithm': algo, 'Type': 'XAI', 'Metric': 'Packet Drop', 'Value': xai_drop})
			metrics_data.append({'Algorithm': algo, 'Type': 'XAI', 'Metric': 'SLA Compliance', 'Value': xai_sla})

	if not metrics_data:
		print("No REAL metric data to plot")
		return

	df = pd.DataFrame(metrics_data)

	metrics = ['Reward', 'Throughput', 'Delay', 'Packet Drop', 'SLA Compliance']
	n_metrics = len(metrics)
	fig, axes = plt.subplots(1, n_metrics, figsize=(5*n_metrics, 6))

	for i, metric in enumerate(metrics):
		ax = axes[i]
		metric_data = df[df['Metric'] == metric]
		if metric_data.empty:
			ax.set_title(metric)
			continue

		pivot_df = metric_data.pivot_table(index='Algorithm', columns='Type', values='Value', aggfunc='mean').fillna(0)
		x = np.arange(len(pivot_df.index))
		width = 0.35

		if 'Original' in pivot_df.columns:
			ax.bar(x - width/2, pivot_df['Original'], width, label='Original', alpha=0.85)
		if 'XAI' in pivot_df.columns:
			ax.bar(x + width/2, pivot_df['XAI'], width, label='XAI', alpha=0.85)

		ax.set_title(f'{metric} Comparison', fontsize=12, fontweight='bold')
		ax.set_xticks(x)
		ax.set_xticklabels(pivot_df.index, rotation=45)
		ax.set_xlabel('Algorithm')
		ax.set_ylabel(metric)
		ax.legend()
		ax.grid(True, alpha=0.3)

		maxv = pivot_df.values.max() if pivot_df.values.size else 1
		for j, alg in enumerate(pivot_df.index):
			if 'Original' in pivot_df.columns:
				v = pivot_df.loc[alg, 'Original']
				ax.text(j - width/2, v + maxv/100, f'{v:.2f}', ha='center', va='bottom', fontsize=9)
			if 'XAI' in pivot_df.columns:
				v2 = pivot_df.loc[alg, 'XAI']
				ax.text(j + width/2, v2 + maxv/100, f'{v2:.2f}', ha='center', va='bottom', fontsize=9)

	plt.tight_layout()
	plt.show()

def plot_slice_wise_comparison(all_results):
	"""Plot slice-wise performance comparison using REAL data"""
	if not all_results:
		print("No results for slice-wise comparison")
		return

	algorithms = list(all_results.keys())
	slices = ['URLLC', 'eMBB', 'mMTC']

	fig, axes = plt.subplots(3, 3, figsize=(20, 12))

	for slice_idx, slice_name in enumerate(slices):
		original_tp = []
		xai_tp = []
		original_delay = []
		xai_delay = []
		original_drop = []
		xai_drop = []

		for algo in algorithms:
			orig_slice_metrics = all_results[algo].get('original', {}).get('slice_metrics', [])
			xai_slice_metrics = all_results[algo].get('xai', {}).get('slice_metrics', [])

			if orig_slice_metrics:
				orig_tp_values = [ep[slice_name]['throughput'] for ep in orig_slice_metrics if slice_name in ep]
				orig_delay_values = [ep[slice_name]['delay'] for ep in orig_slice_metrics if slice_name in ep]
				orig_drop_values = [ep[slice_name]['packet_drop'] for ep in orig_slice_metrics if slice_name in ep]
				original_tp.append(np.mean(orig_tp_values) if orig_tp_values else 0)
				original_delay.append(np.mean(orig_delay_values) if orig_delay_values else 0)
				original_drop.append(np.mean(orig_drop_values) if orig_drop_values else 0)
			else:
				original_tp.append(0); original_delay.append(0); original_drop.append(0)

			if xai_slice_metrics:
				xai_tp_values = [ep[slice_name]['throughput'] for ep in xai_slice_metrics if slice_name in ep]
				xai_delay_values = [ep[slice_name]['delay'] for ep in xai_slice_metrics if slice_name in ep]
				xai_drop_values = [ep[slice_name]['packet_drop'] for ep in xai_slice_metrics if slice_name in ep]
				xai_tp.append(np.mean(xai_tp_values) if xai_tp_values else 0)
				xai_delay.append(np.mean(xai_delay_values) if xai_delay_values else 0)
				xai_drop.append(np.mean(xai_drop_values) if xai_drop_values else 0)
			else:
				xai_tp.append(0); xai_delay.append(0); xai_drop.append(0)

		x = np.arange(len(algorithms))
		width = 0.35

		# Throughput
		if any(v > 0 for v in original_tp + xai_tp):
			axes[0, slice_idx].bar(x - width/2, original_tp, width, label='Original')
			axes[0, slice_idx].bar(x + width/2, xai_tp, width, label='XAI')
			axes[0, slice_idx].set_title(f'{slice_name} - Throughput (REAL)', fontweight='bold')
			axes[0, slice_idx].set_ylabel('Throughput (Mbps)')
			axes[0, slice_idx].set_xticks(x)
			axes[0, slice_idx].set_xticklabels(algorithms, rotation=45)
			axes[0, slice_idx].legend()
			axes[0, slice_idx].grid(True, alpha=0.3)

		# Delay
		if any(v > 0 for v in original_delay + xai_delay):
			axes[1, slice_idx].bar(x - width/2, original_delay, width, label='Original')
			axes[1, slice_idx].bar(x + width/2, xai_delay, width, label='XAI')
			axes[1, slice_idx].set_title(f'{slice_name} - Delay (REAL)', fontweight='bold')
			axes[1, slice_idx].set_ylabel('Delay (ms)')
			axes[1, slice_idx].set_xticks(x)
			axes[1, slice_idx].set_xticklabels(algorithms, rotation=45)
			axes[1, slice_idx].legend()
			axes[1, slice_idx].grid(True, alpha=0.3)

		# Drop
		if any(v > 0 for v in original_drop + xai_drop):
			axes[2, slice_idx].bar(x - width/2, original_drop, width, label='Original')
			axes[2, slice_idx].bar(x + width/2, xai_drop, width, label='XAI')
			axes[2, slice_idx].set_title(f'{slice_name} - DROP (REAL)', fontweight='bold')
			axes[2, slice_idx].set_ylabel('Packet Drop')
			axes[2, slice_idx].set_xticks(x)
			axes[2, slice_idx].set_xticklabels(algorithms, rotation=45)
			axes[2, slice_idx].legend()
			axes[2, slice_idx].grid(True, alpha=0.3)

	plt.tight_layout()
	plt.show()
