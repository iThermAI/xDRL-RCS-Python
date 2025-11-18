import warnings
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
import numpy as np


""" Observation and Feature Handling"""
def sample_observations(env, n=256):
	if env is None:
		raise ValueError('env is None; cannot sample observations.')
	obs_list = []
	try:
		o = env.reset()
		obs_list.append(np.array(o).squeeze())
	except Exception:
		pass
	for _ in range(n - len(obs_list)):
		if hasattr(env, 'observation_space'):
			obs_list.append(env.observation_space.sample())
	return np.array(obs_list)

def guess_feature_names(x):
	return [
		'URLLC_queue', 'URLLC_thr', 'URLLC_delay', 'URLLC_loss',
		'eMBB_queue', 'eMBB_thr', 'eMBB_delay', 'eMBB_loss',
		'mMTC_queue', 'mMTC_thr', 'mMTC_delay', 'mMTC_loss'
	]
