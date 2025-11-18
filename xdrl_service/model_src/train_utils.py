import numpy as np
import pandas as pd
from config_src.initializer import CFG
from stable_baselines3 import PPO, A2C, DQN
from model_src.shap_utils import compute_shap_feature_importance
from env_src.env_utils import RANSlicingEnv, PrunedRANSlicingEnv
from env_src.kpi_utils import (
	enhanced_evaluate_with_episodes,
	evaluate_xai_model_on_original_env,
	check_results_quality)


# IMPROVED XAI Pipeline + Saver
def improved_xai_pipeline_with_save(algo_class, algo_name, original_env, feature_names,
									total_timesteps=10000, model_saver=None):
	"""
	Enhanced XAI pipeline with model saving
	(Replace the existing improved_xai_pipeline function with this)
	"""
	from stable_baselines3.common.monitor import Monitor
	from stable_baselines3.common.vec_env import DummyVecEnv

	print(f"\n============================================================")
	print(f"=== {algo_name} XAI Pipeline with Model Saving ===")
	print(f"============================================================")

	# Step 1: Training original model
	print("📊 Step 1: Training original model...")

	if algo_name == "PPO":
		model_original = PPO(
			"MlpPolicy", original_env,
			learning_rate=3e-4,
			n_steps=1024,
			batch_size=64,
			verbose=0
		)
	elif algo_name == "A2C":
		model_original = A2C(
			"MlpPolicy", original_env,
			learning_rate=7e-4,
			n_steps=1024,
			verbose=0
		)
	elif algo_name == "DQN":
		model_original = DQN(
			"MlpPolicy", original_env,
			learning_rate=1e-4,
			buffer_size=10000,
			learning_starts=1000,
			verbose=0
		)

	print(f"Training {algo_name}_original...")
	model_original.learn(total_timesteps=total_timesteps)

	# Save original model
	if model_saver:
		env_config = {
			"n_features": len(feature_names),
			"feature_names": feature_names,
			"total_prbs": 12,
			"slices": ["URLLC", "eMBB", "mMTC"]
		}
		model_saver.save_model(model_original, algo_name, "original", env_config)

	# Evaluation of the original model
	original_rewards, original_kpis, original_slice_metrics = enhanced_evaluate_with_episodes(
		model_original, original_env, num_episodes=50)

	print(f"✅ Original model trained. Average reward: {np.mean(original_rewards):.2f}")

	# Step 2: SHAP Analysis
	print("🔍 Step 2: Computing SHAP values...")
	sorted_importance, shap_values = compute_shap_feature_importance(
		model_original, original_env, feature_names, n_samples=100
	)

	print("📈 Feature Importance Ranking:")
	for i, (feature, importance) in enumerate(sorted_importance):
		print(f"    {i+1:2d}. {feature:20s}: {importance:.4f}")

	# Step 3: Environment Pruning & XAI Model Training
	importances = [imp for _, imp in sorted_importance]
	mean_importance = np.mean(importances)
	important_features = [feature for feature, imp in sorted_importance if imp >= mean_importance * 0.3]

	min_features = 8
	if len(important_features) < min_features:
		important_features = [feature for feature, _ in sorted_importance[:min_features]]

	important_indices = [feature_names.index(feature) for feature in important_features]

	print(f"🎯 Selected {len(important_features)} important features")
	print(f"Important features: {important_features}")

	# Save XAI info
	if model_saver:
		model_saver.save_xai_info(algo_name, important_features, important_indices, feature_names)

	# Creating a pruned environment
	base_env_single = RANSlicingEnv(CFG)
	env_pruned_single = PrunedRANSlicingEnv(base_env_single, important_indices, feature_names)
	env_pruned = Monitor(env_pruned_single)
	env_pruned = DummyVecEnv([lambda: env_pruned_single])

	print("🚀 Step 3: Training XAI model on pruned environment...")

	if algo_name == "PPO":
		model_xai = PPO(
			"MlpPolicy", env_pruned,
			learning_rate=3e-4,
			n_steps=1024,
			batch_size=64,
			verbose=0
		)
	elif algo_name == "A2C":
		model_xai = A2C(
			"MlpPolicy", env_pruned,
			learning_rate=7e-4,
			n_steps=1024,
			verbose=0
		)
	elif algo_name == "DQN":
		model_xai = DQN(
			"MlpPolicy", env_pruned,
			learning_rate=1e-4,
			buffer_size=10000,
			learning_starts=1000,
			verbose=0
		)

	print(f"Training {algo_name}_xai...")
	model_xai.learn(total_timesteps=total_timesteps)

	# Save XAI model
	if model_saver:
		model_saver.save_model(model_xai, algo_name, "xai", env_config)

	# Step 4: XAI model evaluation
	print("📊 Evaluating XAI model on original environment...")
	xai_rewards, xai_kpis, xai_slice_metrics = evaluate_xai_model_on_original_env(
		model_xai, original_env, important_indices, num_episodes=50)

	print(f"✅ XAI model trained. Average reward: {np.mean(xai_rewards):.2f}")

	improvement = ((np.mean(xai_rewards) - np.mean(original_rewards)) / abs(np.mean(original_rewards))) * 100
	print(f"📊 Performance improvement: {improvement:+.2f}%")

	check_results_quality(original_slice_metrics, xai_slice_metrics, algo_name)

	results = {
		'original': {
			'model': model_original,
			'rewards': original_rewards,
			'kpis': original_kpis,
			'slice_metrics': original_slice_metrics
		},
		'xai': {
			'model': model_xai,
			'rewards': xai_rewards,
			'kpis': xai_kpis,
			'slice_metrics': xai_slice_metrics
		}
	}

	importance_df = pd.DataFrame(sorted_importance, columns=['Feature', 'Importance'])

	return results, importance_df
