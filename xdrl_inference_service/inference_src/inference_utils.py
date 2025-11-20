import warnings
warnings.filterwarnings('ignore')

import json
import torch
import queue
import threading
import numpy as np
from pathlib import Path
from collections import deque
from typing import Dict, Optional
from stable_baselines3 import PPO, A2C, DQN


class ExperienceBuffer:
	"""Thread-safe replay buffer for storing experience tuples"""
	
	def __init__(self, buffer_size: int = 1024):
		"""
		Initialize experience buffer
		
		Args:
			buffer_size: Maximum number of transitions to store
		"""
		self.buffer_size = buffer_size
		self.buffer = deque(maxlen=buffer_size)
		self.lock = threading.Lock()
		self.condition = threading.Condition(self.lock)
	
	def add(self, observation: np.ndarray, action: int, reward: float, 
			next_observation: np.ndarray, done: bool, info: Dict = None):
		"""
		Add experience to buffer (thread-safe)
		
		Args:
			observation: Current observation
			action: Action taken
			reward: Reward received
			next_observation: Next observation
			done: Whether episode terminated
			info: Additional info
		"""
		with self.condition:
			self.buffer.append({
				'obs': observation.copy(),
				'action': action,
				'reward': float(reward),
				'next_obs': next_observation.copy(),
				'done': bool(done),
				'info': info or {}
			})
			self.condition.notify_all()
	
	def is_full(self) -> bool:
		"""Check if buffer is full"""
		with self.lock:
			return len(self.buffer) == self.buffer_size
	
	def get_batch(self) -> list:
		"""Get all experiences and clear buffer (thread-safe)"""
		with self.lock:
			if len(self.buffer) == 0:
				return []
			batch = list(self.buffer)
			self.buffer.clear()
			return batch
	
	def get_size(self) -> int:
		"""Get current buffer size"""
		with self.lock:
			return len(self.buffer)
	
	def wait_until_full(self, timeout: Optional[float] = None) -> bool:
		"""
		Wait until buffer is full (thread-safe)
		
		Args:
			timeout: Maximum time to wait in seconds
		
		Returns:
			True if buffer is full, False if timeout
		"""
		with self.condition:
			return self.condition.wait_for(lambda: len(self.buffer) == self.buffer_size, timeout)

class RANAllocationInferenceWithLearning:
	"""
	Inference engine with continuous learning via experience replay
	
	Thread-safe implementation with automatic policy updates when buffer is full
	"""
	
	def __init__(self, model_path, xai_config_path=None, algo_type="PPO", 
				 buffer_size=1024, learning_enabled=True, update_interval=None):
		"""
		Initialize inference engine with learning
		
		Args:
			model_path: Path to saved model (.zip file)
			xai_config_path: Path to XAI config (optional)
			algo_type: Algorithm type (PPO, A2C, DQN)
			buffer_size: Replay buffer size
			learning_enabled: Enable continuous learning
			update_interval: Update interval (default: buffer_size)
		"""
		self.model_path = Path(model_path)
		self.algo_type = algo_type
		self.xai_config_path = xai_config_path
		self.xai_enabled = xai_config_path is not None
		self.learning_enabled = learning_enabled
		self.update_interval = update_interval or buffer_size
		
		# Load XAI config if available (MUST be before loading model)
		if self.xai_enabled:
			self._load_xai_config()
		
		# Load model (path may be adjusted if XAI)
		self._load_model()
		
		# PRB allocation mapping
		self.allocations = self._generate_allocations()
		
		# Experience buffer
		self.buffer = ExperienceBuffer(buffer_size=buffer_size)
		
		# Learning thread
		self.learning_thread = None
		self.learning_queue = queue.Queue()
		self.stop_learning = threading.Event()
		
		# Statistics
		self.stats = {
			'total_predictions': 0,
			'total_updates': 0,
			'buffer_fills': 0,
			'update_times': deque(maxlen=100)
		}
		self.stats_lock = threading.Lock()
		
		# Start learning thread if enabled
		if self.learning_enabled:
			self._start_learning_thread()
		
		print(f"✅ Model loaded: {algo_type}")
		print(f"   Model path: {self.model_path}")
		print(f"   XAI enabled: {self.xai_enabled}")
		print(f"   Learning enabled: {self.learning_enabled}")
		print(f"   Buffer size: {buffer_size}")
	
	def _load_model(self):
		"""Load pre-trained model - choose XAI variant if available"""
		try:
			# If XAI is enabled, try to load XAI model first
			model_path = self.model_path
			if self.xai_enabled:
				# Try to load from xai subdirectory
				xai_path = self.model_path.parent / 'xai' / self.model_path.name
				if xai_path.with_suffix('').exists() or xai_path.with_suffix('.zip').exists():
					model_path = xai_path
					print(f"   📊 Loading XAI model from: {model_path}")
			
			if self.algo_type == "PPO":
				self.model = PPO.load(str(model_path.with_suffix('')))
			elif self.algo_type == "A2C":
				self.model = A2C.load(str(model_path.with_suffix('')))
			elif self.algo_type == "DQN":
				self.model = DQN.load(str(model_path.with_suffix('')))
			else:
				raise ValueError(f"Unknown algorithm: {self.algo_type}")
			print(f"   ✅ Model loaded successfully")
		except Exception as e:
			print(f"   ❌ Failed to load model: {e}")
			raise
	
	def _load_xai_config(self):
		"""Load XAI configuration"""
		try:
			with open(self.xai_config_path, 'r') as f:
				self.xai_config = json.load(f)
			self.important_indices = self.xai_config['important_indices']
			self.pruned_features = self.xai_config['pruned_feature_names']
			print(f"   ✅ XAI config loaded")
			print(f"   ✅ Using {len(self.important_indices)} important features")
		except Exception as e:
			print(f"   ❌ Failed to load XAI config: {e}")
			raise
	
	def _generate_allocations(self, total_prbs=12, step=2):
		"""Generate valid PRB allocation combinations"""
		allocations = []
		for a in range(0, total_prbs + 1, step):
			for b in range(0, total_prbs - a + 1, step):
				c = total_prbs - a - b
				if c % step == 0:
					allocations.append((a, b, c))
		return allocations
	
	def _start_learning_thread(self):
		"""Start background thread for policy updates"""
		self.stop_learning.clear()
		self.learning_thread = threading.Thread(
			target=self._learning_worker,
			daemon=True,
			name="RANLearningWorker"
		)
		self.learning_thread.start()
		print(f"   ✅ Learning thread started")
	
	def _learning_worker(self):
		"""Background worker for continuous policy updates"""
		while not self.stop_learning.is_set():
			try:
				# Wait for buffer to be full or timeout
				is_full = self.buffer.wait_until_full(timeout=5.0)
				
				if is_full or self.buffer.get_size() >= self.update_interval:
					batch = self.buffer.get_batch()
					if batch:
						self._update_policy(batch)
			except Exception as e:
				print(f"❌ Error in learning worker: {e}")
	
	def _update_policy(self, batch: list):
		"""
		Update policy using batch from replay buffer
		
		Args:
			batch: List of experience tuples
		"""
		import time
		start_time = time.time()
		
		try:
			# Convert batch to numpy arrays
			observations = np.array([exp['obs'] for exp in batch])
			actions = np.array([exp['action'] for exp in batch])
			rewards = np.array([exp['reward'] for exp in batch])
			next_observations = np.array([exp['next_obs'] for exp in batch])
			dones = np.array([exp['done'] for exp in batch])
			
			# ✅ FIXED: Buffer already contains correct-sized observations
			# For XAI models: buffer has 9 features (already pruned in step())
			# For standard models: buffer has 15 features
			# No additional pruning needed here!
			
			if self.xai_enabled:
				print(f"   ℹ️  Using XAI model: {observations.shape[1]} features")
			else:
				print(f"   ℹ️  Using standard model: {observations.shape[1]} features")
			
			# Policy update based on algorithm
			if self.algo_type == "PPO":
				self._update_ppo(observations, actions, rewards, dones)
			elif self.algo_type == "A2C":
				self._update_a2c(observations, actions, rewards, dones)
			elif self.algo_type == "DQN":
				self._update_dqn(observations, actions, rewards, next_observations, dones)
			
			update_time = time.time() - start_time
			
			# Update statistics
			with self.stats_lock:
				self.stats['total_updates'] += 1
				self.stats['buffer_fills'] += 1
				self.stats['update_times'].append(update_time)
			
			avg_update_time = np.mean(list(self.stats['update_times']))
			print(f"📊 Policy update #{self.stats['total_updates']}: "
				  f"Batch size={len(batch)}, Time={update_time:.3f}s, "
				  f"Avg={avg_update_time:.3f}s")
			
		except Exception as e:
			print(f"❌ Policy update failed: {e}")
			import traceback
			traceback.print_exc()

	def _update_ppo(self, obs, actions, rewards, dones):
		"""PPO policy update - robust version with gradient safety"""
		try:
			obs_array = np.array(obs, dtype=np.float32)
			actions_array = np.array(actions, dtype=np.int64)
			rewards_array = np.array(rewards, dtype=np.float32)
			dones_array = np.array(dones, dtype=np.bool_)
			
			# Compute returns
			returns = self._compute_returns(rewards_array, dones_array)
			returns_tensor = torch.as_tensor(returns, dtype=torch.float32)
			
			# Convert to tensors
			obs_tensor = torch.as_tensor(obs_array, dtype=torch.float32)
			actions_tensor = torch.as_tensor(actions_array, dtype=torch.long)
			
			# ✅ FIXED: Detach log_probs_old to avoid gradient issues
			with torch.no_grad():
				distribution_old = self.model.policy.get_distribution(obs_tensor)
				log_probs_old = distribution_old.log_prob(actions_tensor)
				# ✅ Ensure it's detached - convert to float explicitly
				log_probs_old = log_probs_old.detach().float()
			
			# Compute advantages from returns (simplified)
			with torch.no_grad():
				advantages = returns_tensor - returns_tensor.mean()
				advantages = advantages / (advantages.std() + 1e-8)
				# ✅ Detach advantages too
				advantages = advantages.detach()
			
			# ✅ Policy update epochs - ONLY policy, no value network
			for epoch in range(3):
				# ✅ Ensure all parameters can compute gradients
				for param in self.model.policy.parameters():
					param.requires_grad = True
				
				self.model.policy.train()
				
				# Forward pass - use obs_tensor.clone() to ensure fresh computation
				distribution = self.model.policy.get_distribution(obs_tensor)
				log_probs = distribution.log_prob(actions_tensor)
				entropy = distribution.entropy().mean()
				
				# ✅ Ensure log_probs is float
				log_probs = log_probs.float()
				
				# PPO clipped objective
				# ✅ Cast to float for numerical stability
				ratio = torch.exp((log_probs - log_probs_old).float())
				surr1 = ratio * advantages.float()
				surr2 = torch.clamp(ratio, 1 - 0.2, 1 + 0.2) * advantages.float()
				
				policy_loss = -torch.min(surr1, surr2).mean()
				
				# ✅ Entropy term
				entropy_loss = -0.01 * entropy
				
				# Total loss
				total_loss = policy_loss + entropy_loss
				
				# ✅ Only backward if loss requires grad
				if total_loss.requires_grad:
					# Gradient step
					self.model.policy.optimizer.zero_grad()
					total_loss.backward()
					torch.nn.utils.clip_grad_norm_(self.model.policy.parameters(), 0.5)
					self.model.policy.optimizer.step()
			
			print(f"   ✅ PPO update successful: policy={policy_loss.item():.4f}, "
				  f"entropy={entropy.item():.4f}")
		
		except Exception as e:
			print(f"❌ PPO update error: {e}")
			import traceback
			traceback.print_exc()

	def _update_a2c(self, obs, actions, rewards, dones):
		"""A2C policy update"""
		try:
			obs_tensor = torch.as_tensor(obs, dtype=torch.float32)
			actions_tensor = torch.as_tensor(actions, dtype=torch.long)
			rewards_tensor = torch.as_tensor(rewards, dtype=torch.float32)
			
			# Compute returns
			returns = self._compute_returns(rewards, dones)
			returns_tensor = torch.as_tensor(returns, dtype=torch.float32)
			
			# Forward pass
			distribution = self.model.policy.get_distribution(obs_tensor)
			log_probs = distribution.log_prob(actions_tensor)
			entropy = distribution.entropy().mean()
			
			# Simple advantages
			advantages = returns_tensor - returns_tensor.mean()
			
			# Loss
			policy_loss = -(log_probs * advantages).mean()
			
			# Update
			self.model.policy.optimizer.zero_grad()
			loss = policy_loss - 0.01 * entropy
			loss.backward()
			torch.nn.utils.clip_grad_norm_(self.model.policy.parameters(), 0.5)
			self.model.policy.optimizer.step()
			
		except Exception as e:
			print(f"❌ A2C update error: {e}")
			import traceback
			traceback.print_exc()
	
	def _update_dqn(self, obs, actions, rewards, next_obs, dones):
		"""DQN policy update"""
		try:
			obs_tensor = torch.as_tensor(obs, dtype=torch.float32)
			next_obs_tensor = torch.as_tensor(next_obs, dtype=torch.float32)
			actions_tensor = torch.as_tensor(actions, dtype=torch.long).unsqueeze(1)
			rewards_tensor = torch.as_tensor(rewards, dtype=torch.float32).unsqueeze(1)
			dones_tensor = torch.as_tensor(dones, dtype=torch.float32).unsqueeze(1)
			
			# Compute current Q-values
			q_values = self.model.q_net(obs_tensor).gather(1, actions_tensor)
			
			# Compute target Q-values
			with torch.no_grad():
				next_q_values = self.model.q_net(next_obs_tensor).max(1)[0].unsqueeze(1)
				target_q_values = rewards_tensor + 0.99 * next_q_values * (1 - dones_tensor)
			
			# Compute loss
			loss = torch.nn.functional.smooth_l1_loss(q_values, target_q_values)
			
			self.model.policy.optimizer.zero_grad()
			loss.backward()
			torch.nn.utils.clip_grad_norm_(self.model.q_net.parameters(), 1.0)
			self.model.policy.optimizer.step()
			
		except Exception as e:
			print(f"❌ DQN update error: {e}")
			import traceback
			traceback.print_exc()
	
	def _compute_returns(self, rewards, dones):
		"""Compute discounted returns"""
		returns = np.zeros_like(rewards)
		G = 0
		gamma = 0.99
		
		for t in reversed(range(len(rewards))):
			G = rewards[t] + gamma * G * (1 - dones[t])
			returns[t] = G
		
		return returns
	
	def prepare_observation(self, urllc_queue=0.0, urllc_thr=0.0, urllc_delay=0.0, urllc_loss=0.0,
						   embb_queue=0.0, embb_thr=0.0, embb_delay=0.0, embb_loss=0.0,
						   mmtc_queue=0.0, mmtc_thr=0.0, mmtc_delay=0.0, mmtc_loss=0.0,
						   burst_phase=0.0, burst_is_on=0.0, burst_time_to_on=0.0):
		"""Prepare observation vector from individual metrics"""
		obs = np.array([
			urllc_queue, urllc_thr, urllc_delay, urllc_loss,
			embb_queue, embb_thr, embb_delay, embb_loss,
			mmtc_queue, mmtc_thr, mmtc_delay, mmtc_loss,
			burst_phase, burst_is_on, burst_time_to_on
		], dtype=np.float32)
		
		obs = np.clip(obs, 0.0, 1.0)
		return obs
	
	def prepare_observation_dict(self, slices_data):
		"""Prepare observation from dictionary"""
		urllc = slices_data.get('URLLC', {})
		embb = slices_data.get('eMBB', {})
		mmtc = slices_data.get('mMTC', {})
		burst = slices_data.get('burst', {})
		
		obs = np.array([
			urllc.get('queue', 0.0), urllc.get('throughput', 0.0), 
			urllc.get('delay', 0.0), urllc.get('loss', 0.0),
			embb.get('queue', 0.0), embb.get('throughput', 0.0),
			embb.get('delay', 0.0), embb.get('loss', 0.0),
			mmtc.get('queue', 0.0), mmtc.get('throughput', 0.0),
			mmtc.get('delay', 0.0), mmtc.get('loss', 0.0),
			burst.get('phase', 0.0), burst.get('is_on', 0.0), 
			burst.get('time_to_on', 0.0)
		], dtype=np.float32)
		
		obs = np.clip(obs, 0.0, 1.0)
		return obs
	
	def predict(self, observation, use_xai=False, deterministic=True):
		"""Predict PRB allocation action"""
		if use_xai and not self.xai_enabled:
			use_xai = False
		
		try:
			# ✅ FIXED: Prune observation BEFORE reshape
			if use_xai and self.xai_enabled:
				# Prune to important features FIRST, then reshape
				obs_pruned = observation[self.important_indices].astype(np.float32)
				obs_input = obs_pruned.reshape(1, -1)
			else:
				# Standard: just reshape
				obs_input = observation.reshape(1, -1)
			
			action, _states = self.model.predict(obs_input, deterministic=deterministic)
			action = int(action[0])
		except Exception as e:
			print(f"❌ Prediction failed: {e}")
			import traceback
			traceback.print_exc()
			action = 0
		
		with self.stats_lock:
			self.stats['total_predictions'] += 1
		
		return action
	
	def get_prb_allocation(self, action):
		"""Convert action index to PRB allocation"""
		if action < 0 or action >= len(self.allocations):
			action = 0
		
		prbs = self.allocations[action]
		return prbs
	
	def step(self, observation, action=None, reward=None, next_observation=None, 
			 done=False, use_xai=False, deterministic=True, store_experience=True):
		"""
		Single-step inference with optional experience storage
		
		Args:
			observation: Current observation (always full 15 dimensions)
			action: Action to take (if None, predicted)
			reward: Reward for learning (if not None, stored in buffer)
			next_observation: Next observation (for replay buffer)
			done: Episode termination flag
			use_xai: Use XAI mode (only uses important features for prediction)
			deterministic: Deterministic policy
			store_experience: Store in replay buffer
		
		Returns:
			Dict with action, allocation, and metadata
		"""
		# Predict action if not provided
		if action is None:
			action = self.predict(observation, use_xai=use_xai, deterministic=deterministic)
		
		allocation = self.get_prb_allocation(action)
		
		# ✅ FIXED: Store observations based on model type
		# For XAI: store PRUNED observations (9 features)
		# For Standard: store FULL observations (15 features)
		if (self.learning_enabled and store_experience and reward is not None 
			and next_observation is not None):
			
			if self.xai_enabled:
				# For XAI model: prune observations before storing
				obs_to_store = observation[self.important_indices].astype(np.float32)
				next_obs_to_store = next_observation[self.important_indices].astype(np.float32)
			else:
				# For standard model: store full observations
				obs_to_store = observation
				next_obs_to_store = next_observation
			
			self.buffer.add(obs_to_store, action, reward, next_obs_to_store, done)
		
		result = {
			'action': action,
			'allocation': {
				'URLLC': int(allocation[0]),
				'eMBB': int(allocation[1]),
				'mMTC': int(allocation[2])
			},
			'total_prbs': sum(allocation),
			'model_type': 'XAI' if (use_xai and self.xai_enabled) else 'Original',
			'deterministic': deterministic,
			'buffer_size': self.buffer.get_size()
		}
		
		return result
	
	def batch_predict(self, observations, use_xai=False, deterministic=True):
		"""Predict for batch of observations"""
		results = []
		for obs in observations:
			result = self.step(obs, use_xai=use_xai, deterministic=deterministic, store_experience=False)
			results.append(result)
		return results
	
	def get_stats(self):
		"""Get inference and learning statistics"""
		with self.stats_lock:
			return {
				'total_predictions': self.stats['total_predictions'],
				'total_updates': self.stats['total_updates'],
				'buffer_fills': self.stats['buffer_fills'],
				'current_buffer_size': self.buffer.get_size(),
				'avg_update_time': np.mean(list(self.stats['update_times'])) if self.stats['update_times'] else 0,
				'max_update_time': np.max(list(self.stats['update_times'])) if self.stats['update_times'] else 0
			}
	
	def save_checkpoint(self, checkpoint_path):
		"""Save current model as checkpoint"""
		try:
			self.model.save(checkpoint_path)
			print(f"✅ Checkpoint saved: {checkpoint_path}")
		except Exception as e:
			print(f"❌ Failed to save checkpoint: {e}")
	
	def stop(self):
		"""Gracefully stop learning thread"""
		if self.learning_enabled:
			self.stop_learning.set()
			if self.learning_thread:
				self.learning_thread.join(timeout=5.0)
			print("✅ Learning thread stopped")
	
	def get_model_info(self):
		"""Get model information"""
		info = {
			'algorithm': self.algo_type,
			'model_path': str(self.model_path),
			'xai_enabled': self.xai_enabled,
			'learning_enabled': self.learning_enabled,
			'n_actions': len(self.allocations),
			'buffer_size': self.buffer.buffer_size,
			'stats': self.get_stats()
		}
		
		if self.xai_enabled:
			info['xai_info'] = {
				'config_path': str(self.xai_config_path),
				'n_important_features': len(self.important_indices),
				'important_features': self.pruned_features
			}
		
		return info
