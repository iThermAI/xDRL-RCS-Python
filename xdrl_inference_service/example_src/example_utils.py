import numpy as np
from pathlib import Path
from inference_src.inference_utils import RANAllocationInferenceWithLearning


def example_continuous_learning():
	"""Example: Continuous learning with incoming data"""
	print("\n" + "="*70)
	print("EXAMPLE 1: Continuous Learning with Replay Buffer")
	print("="*70)
	
	model_path = Path(__file__).resolve().parent.parent.joinpath(
		"trained_models/PPO/original/model.zip")

	# Initialize with learning enabled
	inference = RANAllocationInferenceWithLearning(
		model_path=model_path,
		algo_type="PPO",
		buffer_size=64,  # Update after 64 transitions
		learning_enabled=True,
		update_interval=64
	)
	
	print("\n📊 Simulating incoming measurements and rewards...")
	
	# Simulate 200 steps of incoming data
	for step in range(200):
		# Generate random observation (in real scenario: from OAI measurements)
		obs = np.random.uniform(0, 1, 15).astype(np.float32)
		
		# Predict action
		result = inference.step(obs, deterministic=True, store_experience=False)
		
		# Simulate next observation and reward
		next_obs = np.random.uniform(0, 1, 15).astype(np.float32)
		reward = np.random.uniform(-1, 1)
		done = (step % 50 == 0) and step > 0
		
		# Store experience for learning
		inference.step(obs, reward=reward, next_observation=next_obs, done=done, 
					  store_experience=True)
		
		if (step + 1) % 50 == 0:
			stats = inference.get_stats()
			print(f"\nStep {step+1}:")
			print(f"  Predictions: {stats['total_predictions']}")
			print(f"  Policy updates: {stats['total_updates']}")
			print(f"  Buffer size: {stats['current_buffer_size']}/{inference.buffer.buffer_size}")
			print(f"  Avg update time: {stats['avg_update_time']:.3f}s")
	
	# Final statistics
	print("\n" + "="*70)
	print("📊 FINAL STATISTICS (Example 1)")
	print("="*70)
	info = inference.get_model_info()
	print(f"Total predictions: {info['stats']['total_predictions']}")
	print(f"Total policy updates: {info['stats']['total_updates']}")
	print(f"Buffer fills: {info['stats']['buffer_fills']}")
	
	# Save checkpoint
	inference.save_checkpoint("./trained_models/PPO/original/model_updated.zip")
	
	# Cleanup
	inference.stop()

def example_xai_learning():
	"""Example: Continuous learning with XAI mode enabled"""
	print("\n" + "="*70)
	print("EXAMPLE 2: Continuous Learning with XAI Mode")
	print("="*70)
	
	# Initialize with XAI and learning enabled
	xai_config_path = "./trained_models/PPO/xai/xai_config.json"
	xai_model_path = "./trained_models/PPO/xai/model.zip"
	
	try:
		inference_xai = RANAllocationInferenceWithLearning(
			model_path=xai_model_path,
			xai_config_path=xai_config_path,
			algo_type="PPO",
			buffer_size=64,
			learning_enabled=True,
			update_interval=64
		)
	except FileNotFoundError as e:
		print(f"⚠️  File not found: {e}")
		print("   Using standard mode instead...")
		inference_xai = RANAllocationInferenceWithLearning(
			model_path="./trained_models/PPO/original/model.zip",
			algo_type="PPO",
			buffer_size=64,
			learning_enabled=True,
			update_interval=64
		)
	
	print("\n📊 Simulating incoming measurements with XAI predictions...")
	
	# Simulate 200 steps with XAI mode
	for step in range(200):
		# Generate random observation
		obs = np.random.uniform(0, 1, 15).astype(np.float32)
		
		# Get XAI prediction
		result_xai = inference_xai.step(obs,use_xai=True, deterministic=True, store_experience=False)
		
		# Only print every 10 steps to reduce output
		if step % 10 == 0:
			print(f"\nStep {step}:")
			print(f"  XAI Prediction: Action={result_xai['action']}, "
				  f"Allocation=URLLC:{result_xai['allocation']['URLLC']} "
				  f"eMBB:{result_xai['allocation']['eMBB']} mMTC:{result_xai['allocation']['mMTC']}")
		
		# Simulate next observation and reward
		next_obs = np.random.uniform(0, 1, 15).astype(np.float32)
		reward = np.random.uniform(-1, 1)
		done = (step % 50 == 0) and step > 0
		
		# Store experience for learning
		inference_xai.step(obs, reward=reward, next_observation=next_obs, done=done,use_xai=True, 
						  store_experience=True)
		
		if (step + 1) % 50 == 0:
			stats = inference_xai.get_stats()
			print(f"\n--- Checkpoint at Step {step+1} ---")
			print(f"  Predictions: {stats['total_predictions']}")
			print(f"  Policy updates: {stats['total_updates']}")
			print(f"  Buffer size: {stats['current_buffer_size']}/{inference_xai.buffer.buffer_size}")
			print(f"  Avg update time: {stats['avg_update_time']:.3f}s")
	
	# Final statistics
	print("\n" + "="*70)
	print("📊 FINAL STATISTICS (Example 2 - XAI Mode)")
	print("="*70)
	info = inference_xai.get_model_info()
	print(f"Algorithm: {info['algorithm']}")
	print(f"XAI Enabled: {info['xai_enabled']}")
	if info['xai_enabled']:
		print(f"Important Features: {info['xai_info']['n_important_features']}")
		print(f"Feature Names: {', '.join(info['xai_info']['important_features'][:3])}...")
	print(f"Total predictions: {info['stats']['total_predictions']}")
	print(f"Total policy updates: {info['stats']['total_updates']}")
	print(f"Buffer fills: {info['stats']['buffer_fills']}")
	
	# Save checkpoint
	inference_xai.save_checkpoint("./trained_models/PPO/xai/model_xai_updated.zip")
	
	# Cleanup
	inference_xai.stop()

def example_compare_xai_vs_standard():
	"""Example: Compare XAI and standard modes side-by-side"""
	print("\n" + "="*70)
	print("EXAMPLE 3: XAI vs Standard Mode Comparison")
	print("="*70)
	
	xai_config_path = "./trained_models/PPO/xai/xai_config.json"
	
	try:
		inference_xai = RANAllocationInferenceWithLearning(
			model_path="./trained_models/PPO/xai/model.zip",
			xai_config_path=xai_config_path,
			algo_type="PPO",
			buffer_size=64,
			learning_enabled=False  # Disable learning for comparison
		)
	except FileNotFoundError:
		print(f"⚠️  XAI config not found. Skipping XAI comparison.")
		return
	
	inference_standard = RANAllocationInferenceWithLearning(
		model_path="./trained_models/PPO/original/model.zip",
		algo_type="PPO",
		buffer_size=64,
		learning_enabled=False  # Disable learning for comparison
	)
	
	print("\n📊 Comparing predictions: XAI Mode vs Standard Mode")
	print("="*70)
	
	# Generate test observations
	num_tests = 20
	agreement = 0
	
	for test_num in range(num_tests):
		obs = np.random.uniform(0, 1, 15).astype(np.float32)
		
		# Get predictions from both modes
		action_xai = inference_xai.predict(obs, use_xai=True, deterministic=True)
		action_standard = inference_standard.predict(obs, use_xai=False, deterministic=True)
		
		alloc_xai = inference_xai.get_prb_allocation(action_xai)
		alloc_standard = inference_standard.get_prb_allocation(action_standard)
		
		match = "✅ MATCH" if action_xai == action_standard else "❌ DIFFER"
		if action_xai == action_standard:
			agreement += 1
		
		print(f"Test {test_num+1}: {match}")
		print(f"  XAI:      Action {action_xai:2d} → "
			  f"URLLC:{alloc_xai[0]:2d} eMBB:{alloc_xai[1]:2d} mMTC:{alloc_xai[2]:2d}")
		print(f"  Standard: Action {action_standard:2d} → "
			  f"URLLC:{alloc_standard[0]:2d} eMBB:{alloc_standard[1]:2d} mMTC:{alloc_standard[2]:2d}")
	
	print("\n" + "="*70)
	print(f"📊 COMPARISON RESULTS")
	print("="*70)
	print(f"Agreement Rate: {agreement}/{num_tests} ({100*agreement/num_tests:.1f}%)")
	
	xai_info = inference_xai.get_model_info()
	if xai_info['xai_enabled']:
		print(f"XAI Mode uses {xai_info['xai_info']['n_important_features']} important features")
		print(f"Original model has 15 features")
		print(f"Reduction: {100*(1-xai_info['xai_info']['n_important_features']/15):.1f}%")
	
	inference_xai.stop()
	inference_standard.stop()
