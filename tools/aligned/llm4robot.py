"""Compatibility entry for simpleharness.adapters.llm4robot.policy."""
import sys
from simpleharness.adapters.llm4robot import policy as _implementation

sys.modules[__name__] = _implementation
