from config_src.config_utils import (
	set_global_seeds,
	make_default_config,
	make_prb_actions)


set_global_seeds(42)
CFG = make_default_config()
print("Setup ready ✔️ | Slices:", CFG.slices)

CFG.prb_allocations = make_prb_actions(CFG.TOTAL_PRBS, step=2)
print("Action count:", len(CFG.prb_allocations), "| example:", CFG.prb_allocations[:6])
