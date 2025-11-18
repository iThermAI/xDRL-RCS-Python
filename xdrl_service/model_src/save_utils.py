import json
import numpy as np
from pathlib import Path


# model Saver
class ModelSaver:
	"""Handles saving and organizing trained models with metadata"""

	def __init__(self, base_dir="./trained_models"):
		self.base_dir = Path(base_dir)
		self.base_dir.mkdir(parents=True, exist_ok=True)
		self.models_registry = {}

	def save_model(self, model, algo_name, model_type="original", environment_config=None):
		"""
		Save RL model and associated metadata

		Args:
			model: Trained RL model (PPO/A2C/DQN)
			algo_name: Algorithm name (PPO, A2C, DQN)
			model_type: "original" or "xai"
			environment_config: Dict with environment configuration
		"""
		algo_dir = self.base_dir / algo_name / model_type
		algo_dir.mkdir(parents=True, exist_ok=True)

		model_path = algo_dir / "model"
		metadata_path = algo_dir / "metadata.json"

		# Save model
		model.save(str(model_path))
		print(f"✅ Model saved: {model_path}")

		# Save metadata
		metadata = {
			"algorithm": algo_name,
			"model_type": model_type,
			"timestamp": str(np.datetime64('now')),
			"model_class": type(model).__name__,
			"environment_config": environment_config or {},
		}

		with open(metadata_path, 'w') as f:
			json.dump(metadata, f, indent=4)
		print(f"✅ Metadata saved: {metadata_path}")

		self.models_registry[f"{algo_name}_{model_type}"] = str(model_path)
		return model_path

	def save_xai_info(self, algo_name, important_features, important_indices, feature_names):
		"""Save XAI-specific information for model inference"""
		xai_dir = self.base_dir / algo_name / "xai"
		xai_dir.mkdir(parents=True, exist_ok=True)

		xai_info = {
			"important_features": important_features,
			"important_indices": important_indices,
			"total_features": len(feature_names),
			"all_feature_names": feature_names,
			"pruned_feature_names": [feature_names[i] for i in important_indices]
		}

		xai_path = xai_dir / "xai_config.json"
		with open(xai_path, 'w') as f:
			json.dump(xai_info, f, indent=4)
		print(f"✅ XAI config saved: {xai_path}")

		return xai_path

	def get_registry(self):
		"""Get all saved models registry"""
		return self.models_registry

	def list_saved_models(self):
		"""List all saved models with their paths"""
		print("\n📦 Saved Models Registry:")
		print("=" * 70)
		for key, path in self.models_registry.items():
			print(f"  {key}: {path}")
		print("=" * 70)
