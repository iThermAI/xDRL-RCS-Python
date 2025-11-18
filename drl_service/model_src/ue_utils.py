import numpy as np
from typing import List, Dict


class UEAllocatorBase:
    def reset(self, n_ues: int) -> None:
        self.n_ues = n_ues
    def alloc(self, prbs: int, ue_obs: Dict[str, np.ndarray]) -> List[int]:
        raise NotImplementedError

class UERoundRobin(UEAllocatorBase):
    def __init__(self): self.idx = 0
    def reset(self, n_ues: int) -> None:
        super().reset(n_ues); self.idx = 0
    def alloc(self, prbs: int, ue_obs: Dict[str, np.ndarray]) -> List[int]:
        a = [0] * self.n_ues
        for _ in range(prbs):
            a[self.idx] += 1; self.idx = (self.idx + 1) % self.n_ues
        return a

class UEProportionalFair(UEAllocatorBase):
    def __init__(self, eps: float = 5e-3, decay: float = 0.98):
        self.eps = eps; self.decay = decay
    def alloc(self, prbs: int, ue_obs: Dict[str, np.ndarray]) -> List[int]:
        qn = ue_obs["queue_norm"].astype(float).copy()
        thr = ue_obs["thr"].astype(float).copy()
        a = [0] * self.n_ues
        for _ in range(prbs):
            w = qn / (thr + self.eps)
            i = int(np.argmax(w)); a[i] += 1
            qn[i] = max(0.0, qn[i] * self.decay)
        return a

class UEMaxQueue(UEAllocatorBase):
    def alloc(self, prbs: int, ue_obs: Dict[str, np.ndarray]) -> List[int]:
        qn = ue_obs["queue_norm"].astype(float).copy()
        a = [0] * self.n_ues
        for _ in range(prbs):
            i = int(np.argmax(qn)); a[i] += 1
            qn[i] = max(0.0, qn[i] * 0.99)
        return a

def _int_partition_to_cap(parts: List[int], cap_bits_per_prb: int) -> List[int]:
    return [p * cap_bits_per_prb for p in parts]
