import os
import datetime
import pandas as pd


def save_scenario_summary(
	scenario_name: str,
	results_dict: dict,
	config: dict,
	filename: str = "scenario_summary.csv",
	sla_rates: dict = None,
	reward_stats: dict = None
):
	"""
	Save a detailed summary of results, including scenario parameters and performance metrics.
	"""

	rows = []
	timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

	# Extract key config params from the simulation environment
	for algo, res in results_dict.items():
		if "per_slice" not in res or "overall" not in res:
			continue

		for slice_name, kpis in res["per_slice"].items():
			# slice-level SLA rate (if available)
			sla_rate = None
			sla_rate = sla_rates.get(slice_name) if sla_rates else None

			row = {
				# Meta info
				"timestamp": timestamp,
				"scenario": scenario_name,
				"algorithm": algo,
				"slice": slice_name,

				# Scenario weights / penalty parameters
				"thr_weight": config.get(f"{slice_name}_THR_WEIGHT", None),
				"delay_weight": config.get(f"{slice_name}_DELAY_WEIGHT", None),
				"loss_weight": config.get(f"{slice_name}_LOSS_WEIGHT", None),
				"slice_weight": config.get("slice_weights", {}).get(slice_name, None),
				"lambda_thr": config.get("lambda_thr", None),
				"lambda_dly": config.get("lambda_dly", None),
				"lambda_los": config.get("lambda_los", None),
				"switching_cost_alpha": config.get("switching_cost_alpha", None),
				"adaptive_mu": config.get("adaptive_mu", None),

				# Slice KPIs
				"throughput_mbps": round(kpis["throughput_mbps"], 3),
				"delay_ms": round(kpis["delay_ms"], 3),
				"loss": round(kpis["loss"], 4),
				"sla_violation_rate": sla_rate,

				# Overall system KPIs
				"overall_throughput": round(res["overall"]["throughput_mbps"], 3),
				"overall_delay": round(res["overall"]["delay_ms"], 3),
				"overall_loss": round(res["overall"]["loss"], 4),
				"overall_sla_violation_rate": None,
			}

			# Add reward breakdown if provided
			if reward_stats and algo in reward_stats:
				rs = reward_stats[algo]
				row.update({
					"avg_reward": rs.get("avg_reward"),
					"avg_penalty": rs.get("avg_penalty"),
					"switch_penalty_share": rs.get("switch_penalty_share"),
					"delay_penalty_share": rs.get("delay_penalty_share"),
				})

			rows.append(row)

	df = pd.DataFrame(rows)
	header = not os.path.exists(filename)
	df.to_csv(filename, mode="a", index=False, header=header)
	print(f"✅ Scenario '{scenario_name}' results appended to {filename}")
