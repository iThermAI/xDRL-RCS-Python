import numpy as np
from typing import Dict, List
import matplotlib.pyplot as plt


def plot_sla_violations(viol_by_slice, title: str = "SLA Violations over Time", sharex: bool = True):
	slices = ["URLLC", "eMBB", "mMTC"]
	fig, axes = plt.subplots(len(slices), 1, figsize=(10, 8), sharex=sharex)
	if len(slices) == 1: axes = [axes]
	for ax, s in zip(axes, slices):
		y = np.asarray(viol_by_slice.get(s, []), dtype=float)
		if y.size == 0:
			ax.text(0.5, 0.5, f"No data for {s}", ha="center", va="center", transform=ax.transAxes)
		else:
			ax.plot(y, label=s, linewidth=1.5)
			ax.set_ylim(0, 1); ax.legend(loc="upper right")
		ax.set_ylabel("Violation prob"); ax.grid(True, alpha=0.3)
	axes[-1].set_xlabel("Time steps")
	plt.suptitle(title); plt.tight_layout(); plt.show()

def plot_sla_violation_bars(results, title: str = "SLA Violation Rate by Slice and Algorithm"):
	normalized = {algo: (v["per_slice"] if isinstance(v, dict) and "per_slice" in v else v) for algo, v in results.items()}
	slices = ["URLLC", "eMBB", "mMTC"]; algos = list(normalized.keys())
	x = np.arange(len(slices))
	width = 0.12 if len(algos) > 6 else (0.18 if len(algos) > 3 else 0.22)
	plt.figure(figsize=(10, 5.2))
	for i, algo in enumerate(algos):
		vals = [normalized[algo].get(s, 0.0) for s in slices]
		plt.bar(x + i*width, vals, width=width, label=algo)
		for xi, v in zip(x + i*width, vals):
			plt.text(xi, v + 0.01, f"{v:.2f}", ha="center", va="bottom", fontsize=8)
	plt.xticks(x + width*(len(algos)-1)/2, slices)
	plt.ylabel("Violation rate (0–1)"); plt.title(title)
	plt.legend(ncols=min(4, len(algos))); plt.ylim(0, 1.05)
	plt.grid(axis="y", alpha=0.3); plt.tight_layout(); plt.show()

def plot_kpi_penalty_shares(env, title_prefix="Per-KPI Penalty Share"):
	"""
	Stacked area plot per slice showing the relative share of the adaptive penalty
	attributed to throughput, delay, and loss over time (per step).
	"""
	if not hasattr(env, "penalty_log_kpi"):
		print("No penalty logs found on env. Run at least one episode first.")
		return

	for s in env.slices:
		logs = env.penalty_log_kpi[s]

		# Ensure equal lengths
		T = min(len(logs["thr"]), len(logs["delay"]), len(logs["loss"]))
		if T == 0:
			print(f"No penalty entries for slice {s}.")
			continue

		x = np.arange(T)
		plt.figure(figsize=(9, 4))
		plt.stackplot(
			x,
			logs["thr"][:T],
			logs["delay"][:T],
			logs["loss"][:T],
			labels=["Throughput", "Delay", "Loss"],
			alpha=0.85)

		plt.title(f"{title_prefix} — {s}")
		plt.xlabel("Time step")
		plt.ylabel("Relative share of penalty")
		plt.ylim(0, 1.0)
		plt.legend(loc="upper right")
		plt.grid(alpha=0.3)
		plt.tight_layout()
		plt.show()

def plot_compare(all_results, title_prefix: str = "DRL vs Baselines"):
	algos = list(all_results.keys()); slices = ["URLLC","eMBB","mMTC"]
	titles = {"throughput_mbps":"Throughput (Mbps)","delay_ms":"Delay (ms)","loss":"Packet Loss"}
	for kpi in ["throughput_mbps","delay_ms","loss"]:
		plt.figure(figsize=(10, 5))
		width = 0.12 if len(algos) > 6 else (0.18 if len(algos) > 3 else 0.22)
		x = np.arange(len(slices))
		for i, algo in enumerate(algos):
			vals = [all_results[algo]["per_slice"][s][kpi] for s in slices]
			plt.bar(x+i*width, vals, width=width, label=algo)
			for xi, v in zip(x + i*width, vals):
				plt.text(xi, v, f"{v:.2f}", ha="center", va="bottom", fontsize=8)
		plt.xticks(x+width*(len(algos)-1)/2, slices); plt.ylabel(titles[kpi])
		plt.title(f"{title_prefix} — {titles[kpi]}"); plt.legend(ncols=min(4, len(algos)))
		plt.grid(axis='y', alpha=0.3); plt.tight_layout(); plt.show()

def plot_ue_bars(per_slice_ue: Dict[str, Dict[str, List[float]]], metric: str, title_prefix: str):
    order = ["URLLC", "eMBB", "mMTC"]; values = []; labels = []
    for s in order:
        vals = per_slice_ue[s][metric]; values.extend(vals)
        labels.extend([f"{s[:2]}-{i}" for i in range(len(vals))])
    x = np.arange(len(values))
    plt.figure(figsize=(12, 4.5)); plt.bar(x, values)
    plt.xticks(x, labels, rotation=45, ha="right")
    ylab = {"throughput_mbps":"Throughput (Mbps)", "delay_ms":"Delay (ms)", "loss":"Packet Loss", "violation":"SLA Violation Rate"}[metric]
    plt.ylabel(ylab); plt.title(f"{title_prefix} — {ylab} per UE")
    plt.grid(axis="y", alpha=0.3); plt.tight_layout(); plt.show()

def plot_ue_violation_bars(ue_violation_rate: Dict[str, List[float]], title_prefix: str):
    order = ["URLLC", "eMBB", "mMTC"]; values = []; labels = []
    for s in order:
        vals = ue_violation_rate[s]; values.extend(vals)
        labels.extend([f"{s[:2]}-{i}" for i in range(len(vals))])
    x = np.arange(len(values))
    plt.figure(figsize=(12, 4.5)); plt.bar(x, values)
    plt.xticks(x, labels, rotation=45, ha="right")
    plt.ylabel("SLA Violation Rate"); plt.title(f"{title_prefix} — SLA Violation per UE")
    plt.ylim(0, 1.05); plt.grid(axis="y", alpha=0.3); plt.tight_layout(); plt.show()
