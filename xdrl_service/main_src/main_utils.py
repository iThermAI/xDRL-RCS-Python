from config_src.initializer import CFG
from stable_baselines3 import PPO, A2C, DQN
from model_src.save_utils import ModelSaver
from env_src.env_utils import RANSlicingEnv
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv
from model_src.train_utils import improved_xai_pipeline_with_save
from env_src.plot_utils import plot_slice_wise_comparison, plot_comprehensive_comparison


def run():
	""" Complete XAI Pipeline and Evaluation"""
	print("🚀 Starting Comprehensive XAI Analysis for 5G ORAN RAN Slicing")
	print("======================================================================")
	print("📋 Creating 5G ORAN RAN slicing environment...")

	# Creating a complex environment
	env_original = RANSlicingEnv(CFG)
	env_original = Monitor(env_original)
	env_original = DummyVecEnv([lambda: env_original])

	print(f"✅ Environment created with {len(CFG.prb_allocations)} PRB allocation actions")
	print(f"📊 Slices: {CFG.slices}")

	# Definition of feature names
	feature_names = [
		'URLLC_queue', 'URLLC_throughput', 'URLLC_delay', 'URLLC_loss',
		'eMBB_queue', 'eMBB_throughput', 'eMBB_delay', 'eMBB_loss',
		'mMTC_queue', 'mMTC_throughput', 'mMTC_delay', 'mMTC_loss',
		'burst_phase', 'burst_is_on', 'burst_time_to_on'
	]
	print(f"🎯 Total features: {len(feature_names)}")

	print("🚀 Starting XAI Analysis with Model Saving")
	print("=" * 70)

	# Initialize model saver
	model_saver = ModelSaver(base_dir="./trained_models")

	# Create environment
	print("📋 Creating RAN slicing environment...")
	original_env = RANSlicingEnv(CFG)
	original_env = Monitor(original_env)
	original_env = DummyVecEnv([lambda: original_env])

	algorithms = {'PPO': PPO, 'A2C': A2C, 'DQN': DQN}
	all_results = {}
	importance_data = {}

	# Run XAI pipeline for each algorithm
	for algo_name, algo_class in algorithms.items():
		try:
			print(f"\n🎯 Processing {algo_name}...")
			results, importance_df = improved_xai_pipeline_with_save(
				algo_class, algo_name, original_env, feature_names,
				total_timesteps=10000, model_saver=model_saver
			)

			if results is not None:
				all_results[algo_name] = results
				if importance_df is not None:
					importance_data[algo_name] = importance_df
				print(f"✅ {algo_name} pipeline completed!")

		except Exception as e:
			print(f"❌ Pipeline failed for {algo_name}: {e}")
			import traceback
			traceback.print_exc()

	# Display saved models
	model_saver.list_saved_models()

	# Generate visualizations
	if all_results:
		print("\n📊 Generating visualizations...")
		plot_comprehensive_comparison(all_results)
		plot_slice_wise_comparison(all_results)

	return all_results, importance_data, model_saver
