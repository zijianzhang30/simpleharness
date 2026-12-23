"""Resolve pre-refactor imports lazily without loading optional simulator dependencies."""
import sys
from importlib import import_module
from importlib.util import spec_from_loader


# These are old, flat import names. New code imports the subpackages directly.
_GROUPS = {
    "core": (
        "advisor cells codex_stream duplex online phases replay retrieval stall_memory "
    ).split(),
    "perception": (
        "aligned_vision calibrated_views geometry heightmap measure self_calibration stereo "
        "wrist_calibration "
    ).split(),
    "manipulation": (
        "aligned aligned_motion planning payload so3 trajectory x5 x5_motion x5_session "
    ).split(),
    "feedback": (
        "diagnostics motion_review progress "
    ).split(),
    "adapters": (
        "observation_adapters real_observations "
    ).split(),
    "adapters.libero": (
        "h2 libero_rgb panda panda_model panda_planner rgb cup "
    ).split(),
    "adapters.robodojo": (
        "robodojo_motion dojo_grip "
    ).split(),
    "adapters.robotwin": (
        "robotwin_motion "
    ).split(),
    "adapters.llm4robot": (
        "r5 r5_ablation r5_approach r5_bimanual r5_calibration r5_clearance r5_constraint "
        "r5_contact r5_coord r5_dual r5_fit r5_grip r5_kinematics r5_layers r5_links "
        "r5_material r5_motion r5_nut_start r5_objects r5_pinch r5_pivot r5_posture r5_push "
        "r5_regrasp r5_rejections r5_route r5_shaft r5_sweep r5_turn r5_workspace "
    ).split(),
    "legacy": (
        "robotwin robotwin_feedback "
    ).split(),
}
_ALIASES = {f"simpleharness.{name}": f"simpleharness.{group}.{name}"
            for group, names in _GROUPS.items() for name in names}


class _FlatImports:
    """Only handle old direct children of this package after normal lookup failed."""
    def __init__(self, package_path):
        self.package_path = package_path

    def find_spec(self, fullname, path=None, target=None):
        if path is self.package_path and fullname in _ALIASES:
            return spec_from_loader(fullname, self)

    def create_module(self, spec):
        return None

    def exec_module(self, module):
        # Share module globals, classes and patches with the canonical import.
        name = module.__name__
        sys.modules[name] = import_module(_ALIASES[name])


def install(package_path):
    if not any(isinstance(f, _FlatImports) and f.package_path is package_path for f in sys.meta_path):
        sys.meta_path.append(_FlatImports(package_path))
