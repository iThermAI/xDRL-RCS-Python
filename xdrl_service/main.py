import numpy as np
import matplotlib.pyplot as plt
from traceback import format_exc
from main_src.main_utils import run


if __name__ == "__main__":
    try:
        all_results, importance_data, model_saver = run()
        print("\n✅ XAI Analysis Completed and Models Saved!")

        # SLA COMPLIANCE PER SLICE
        if all_results:
            slice_names = ['URLLC', 'eMBB', 'mMTC']

            for algo_name, algo_data in all_results.items():
                if 'original' not in algo_data:
                    continue

                slice_metrics = algo_data['original'].get('slice_metrics', [])
                if not slice_metrics:
                    continue

                avg_sla = {s: [] for s in slice_names}
                for ep_data in slice_metrics:
                    for s in slice_names:
                        if s in ep_data:
                            avg_sla[s].append(ep_data[s].get('sla_compliance', 0))

                mean_sla = [np.mean(avg_sla[s]) * 100 for s in slice_names]

                plt.figure(figsize=(7, 4))
                plt.bar(slice_names, mean_sla, color=['#4CAF50', '#2196F3', '#FF9800'], alpha=0.85)
                plt.title(f"SLA Compliance per Slice - {algo_name}", fontsize=13, fontweight='bold')
                plt.ylabel("SLA Compliance (%)")
                plt.ylim(0, 100)
                plt.grid(axis='y', linestyle='--', alpha=0.6)

                for i, v in enumerate(mean_sla):
                    plt.text(i, v + 1, f"{v:.1f}%", ha='center', va='bottom', fontsize=10, fontweight='bold')

                plt.tight_layout()
                plt.show()

        print("✅ XAI Analysis Completed Successfully!")

    except:
        print(f"Error in DRL service run:\n\n{format_exc()}")
