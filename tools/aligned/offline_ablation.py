"""Compatibility entry for experiments.offline_ablation."""
import sys
from experiments import offline_ablation as _implementation

sys.modules[__name__] = _implementation
