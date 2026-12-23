"""Compatibility entry for simpleharness.adapters.robodojo.policy."""
import sys
from simpleharness.adapters.robodojo import policy as _implementation

sys.modules[__name__] = _implementation
