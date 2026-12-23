"""Compatibility entry for simpleharness.core.episode."""
import sys
from simpleharness.core import episode as _implementation

sys.modules[__name__] = _implementation
