import os
import torch
import random
import numpy as np
from dataclasses import dataclass
from typing import Dict, List, Tuple


#Reproducibility
def set_global_seeds(seed: int = 42):
	random.seed(seed)
	np.random.seed(seed)
	torch.manual_seed(seed)
	torch.cuda.manual_seed_all(seed)
	os.environ["PYTHONHASHSEED"] = str(seed)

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
		"URLLC": SliceSLA("URLLC", max_delay_ms=5.0, min_throughput_mbps=2.0, max_loss=0.01),
		"eMBB": SliceSLA("eMBB", max_delay_ms=50.0, min_throughput_mbps=8.0, max_loss=0.05),
		"mMTC": SliceSLA("mMTC", max_delay_ms=200.0, min_throughput_mbps=0.5, max_loss=0.10),
	}
	cfg.buffers = {
		"URLLC": SliceBuffer(max_packets=50),
		"eMBB": SliceBuffer(max_packets=100),
		"mMTC": SliceBuffer(max_packets=200),
	}
	cfg.traffic = {
		"URLLC": TrafficParams(arrival_rate_pps=0.8, mean_bits=4000),
		"eMBB": TrafficParams(arrival_rate_pps=2.5, mean_bits=12000),
		"mMTC": TrafficParams(arrival_rate_pps=1.2, mean_bits=2000),
	}
	return cfg

# helper
class SimpleMeter:
	def __init__(self, window: int = 50):
		self.window = max(1, window)
		self.buf = []

	def add(self, x: float):
		self.buf.append(float(x))
		if len(self.buf) > self.window:
			self.buf.pop(0)

	@property
	def avg(self) -> float:
		return float(np.mean(self.buf)) if self.buf else 0.0

def bits_to_mbps(bits: float, tti_ms: float) -> float:
	seconds = tti_ms / 1000.0
	return (bits / seconds) / 1e6

def mbps_to_bits_per_step(mbps: float, tti_ms: float) -> float:
	seconds = tti_ms / 1000.0
	return mbps * 1e6 * seconds

def make_prb_actions(total_prbs=12, step=2):
	acts = []
	for a in range(0, total_prbs + 1, step):
		for b in range(0, total_prbs - a + 1, step):
			c = total_prbs - a - b
			if c % step == 0:
				acts.append((a, b, c))
	return acts

"""Grid-aware Baselines (RR & PF) + Helpers"""
def alloc_to_action_idx(env, alloc):
	alloc = tuple(int(x) for x in alloc)
	try:
		return env.allocations.index(alloc)
	except ValueError:
		raise ValueError(f"Allocation {alloc} not in action list — check PRB step.")

def infer_prb_step(env):
	vals = set()
	for a in env.allocations:
		vals.update(a)
	vals.discard(0)
	if not vals:
		return 1
	from math import gcd
	g = 0
	for v in vals:
		g = v if g == 0 else gcd(g, v)
	return max(1, g)

def snap_triplet_to_grid(alloc, total, step):
	x, y, z = alloc
	def snap(v):
		v = int(max(0, min(total, v)))
		return (v // step) * step
	x, y, z = snap(x), snap(y), snap(z)
	s = x + y + z
	while s < total:
		i = int(np.argmax([x, y, z]))
		if i == 0:
			x += step
		elif i == 1:
			y += step
		else:
			z += step
		s = x + y + z
	while s > total:
		i = int(np.argmax([x, y, z]))
		if i == 0 and x >= step:
			x -= step
		elif i == 1 and y >= step:
			y -= step
		elif z >= step:
			z -= step
		s = x + y + z
	return (x, y, z)

def snap_triplet_to_grid_agent(alloc, total, step):
    """Round desired float allocations (a,b,c) to multiples of 'step' and ensure sum = total."""
    a, b, c = alloc
    def round_step(x):
        return int(round(x / step) * step)
    ra, rb, rc = round_step(a), round_step(b), round_step(c)
    ra, rb, rc = max(0, ra), max(0, rb), max(0, rc)
    s = ra + rb + rc
    diff = total - s
    parts = [ra, rb, rc]
    idx = 0
    while diff != 0:
        i = idx % 3
        if diff > 0:
            parts[i] += step
            diff -= step
        else:
            if parts[i] >= step:
                parts[i] -= step
                diff += step
        idx += 1
        if idx > 1000:
            break
    return tuple(parts)
