import os
import random
import numpy as np
from dataclasses import dataclass
from typing import Dict, List, Tuple


# Reproducibility
def set_global_seeds(seed: int = 42) -> None:
	random.seed(seed)
	np.random.seed(seed)
	try:
		import torch
		torch.manual_seed(seed)
		torch.cuda.manual_seed_all(seed)
		os.environ["PYTHONHASHSEED"] = str(seed)
	except Exception:
		pass

# Data structures
@dataclass
class SliceSLA:
	name: str
	max_delay_ms: float
	min_throughput_mbps: float
	max_loss: float

@dataclass
class SliceBuffer:
	max_packets: int

@dataclass
class TrafficParams:
	arrival_rate_pps: float
	mean_bits: int

@dataclass
class SimConfig:
	TOTAL_PRBS: int = 12
	TTI_ms: float = 1.0
	BITS_PER_PRB_PER_STEP: int = 6000
	channel_packet_loss: float = 0.01

	slices: Tuple[str, str, str] = ("URLLC", "eMBB", "mMTC")
	buffers: Dict[str, SliceBuffer] = None
	slas: Dict[str, SliceSLA] = None
	traffic: Dict[str, TrafficParams] = None

	base_seed: int = 42
	kpi_window: int = 50
	episode_len_steps: int = 1000

	prb_allocations: List[Tuple[int, int, int]] = None

def make_default_config() -> SimConfig:
	cfg = SimConfig()
	cfg.slas = {
		"URLLC": SliceSLA("URLLC", max_delay_ms=5.0,   min_throughput_mbps=2.0,  max_loss=0.01),
		"eMBB":  SliceSLA("eMBB",  max_delay_ms=50.0,  min_throughput_mbps=8.0,  max_loss=0.05),
		"mMTC":  SliceSLA("mMTC",  max_delay_ms=200.0, min_throughput_mbps=0.5,  max_loss=0.10),
	}
	cfg.buffers = {
		"URLLC": SliceBuffer(max_packets=50),
		"eMBB":  SliceBuffer(max_packets=100),
		"mMTC":  SliceBuffer(max_packets=200),
	}
	cfg.traffic = {
		"URLLC": TrafficParams(arrival_rate_pps=3.0, mean_bits=8000),
		"eMBB":  TrafficParams(arrival_rate_pps=2.5, mean_bits=12000),
		"mMTC":  TrafficParams(arrival_rate_pps=1.2, mean_bits=2000),
	}
	return cfg

# Small helpers
class SimpleMeter:
	def __init__(self, window: int = 50):
		self.window = max(1, window)
		self.buf: List[float] = []
	def add(self, x: float) -> None:
		self.buf.append(float(x))
		if len(self.buf) > self.window:
			self.buf.pop(0)
	@property
	def avg(self) -> float:
		return float(np.mean(self.buf)) if self.buf else 0.0

def bits_to_mbps(bits: float, tti_ms: float) -> float:
	seconds = tti_ms / 1000.0
	return (bits / seconds) / 1e6

def make_prb_actions(total_prbs: int = 12, step: int = 2) -> List[Tuple[int, int, int]]:
	acts: List[Tuple[int, int, int]] = []
	for a in range(0, total_prbs + 1, step):
		for b in range(0, total_prbs - a + 1, step):
			c = total_prbs - a - b
			if c % step == 0:
				acts.append((a, b, c))
	return acts

def infer_prb_step(env) -> int:
	vals = set()
	for a in env.allocations:
		vals.update(a)
	vals.discard(0)
	return min(vals) if vals else 1

def alloc_to_action_idx(env, alloc: Tuple[int, int, int]) -> int:
	alloc = tuple(int(x) for x in alloc)
	return env.allocations.index(alloc)
