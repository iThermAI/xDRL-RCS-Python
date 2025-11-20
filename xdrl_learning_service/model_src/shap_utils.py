import shap
import numpy as np


# SHAP Analysis
def collect_shap_samples(env, model, n_samples=50):
	observations = []
	for _ in range(n_samples):
		obs = env.reset()
		if isinstance(obs, tuple):
			obs = obs[0]
		done = [False]
		while not done[0]:
			action, _states = model.predict(obs, deterministic=False)
			observations.append(obs[0].copy())
			obs, _, done, _ = env.step(action)
			if len(observations) >= n_samples:
				break
	return np.array(observations[:n_samples])

def compute_shap_feature_importance(model, env, feature_names, n_samples=50):
	print("Using SHAP KernelExplainer for feature importance...")

	try:
		# Collect background samples
		background_samples = collect_shap_samples(env, model, n_samples=50)

		# Prediction function for SHAP
		def model_predict(observations):
			predictions = []
			for obs in observations:
				action, _ = model.predict(obs.reshape(1, -1), deterministic=True)
				predictions.append(action)
			return np.array(predictions).flatten()

		# Using KernelExplainer
		explainer = shap.KernelExplainer(model_predict, background_samples)

		# Calculating SHAP values ​​for samples
		shap_samples = collect_shap_samples(env, model, n_samples=n_samples)

		# Calculate SHAP values
		shap_values = explainer.shap_values(shap_samples, silent=True)

		# Calculating the importance of features
		if isinstance(shap_values, list):
			shap_values = np.array(shap_values)

		if len(shap_values.shape) > 2:
			shap_values = shap_values.reshape(shap_values.shape[0], -1)

		feature_importance = np.mean(np.abs(shap_values), axis=0)

		# If the number of features does not match the feature_names
		if len(feature_importance) != len(feature_names):
			# Using the first instance of shap_values ​​which must match feature_names
			min_len = min(len(feature_importance), len(feature_names))
			feature_importance = feature_importance[:min_len]
			feature_names_adj = feature_names[:min_len]
		else:
			feature_names_adj = feature_names

		importance_dict = dict(zip(feature_names_adj, feature_importance))
		sorted_importance = sorted(importance_dict.items(), key=lambda x: x[1], reverse=True)

		return sorted_importance, shap_values

	except Exception as e:
		print(f"SHAP computation failed: {e}")
		#Alternative method
		samples = collect_shap_samples(env, model, n_samples=50)
		feature_importance = np.std(samples, axis=0)
		min_len = min(len(feature_importance), len(feature_names))
		feature_importance = feature_importance[:min_len]
		feature_names_adj = feature_names[:min_len]

		importance_dict = dict(zip(feature_names_adj, feature_importance))
		sorted_importance = sorted(importance_dict.items(), key=lambda x: x[1], reverse=True)
		return sorted_importance, None
