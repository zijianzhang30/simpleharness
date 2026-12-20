"""Static Panda kinematics from the installed robosuite robot and gripper MJCF."""

from importlib.util import find_spec
from math import hypot, isfinite
from pathlib import Path
from xml.etree import ElementTree


def _numbers(value, size):
    v = tuple(map(float, value.split()))
    if len(v) != size or not all(map(isfinite, v)):
        raise ValueError("Invalid Panda model vector")
    return v


def _child(node, tag, name):
    child = node.find(f"{tag}[@name='{name}']")
    if child is None:
        raise ValueError(f"Missing Panda {tag} {name}")
    return child


def _pose(node):
    if any(k in node.attrib for k in ("euler", "axisangle", "xyaxes", "zaxis")):
        raise ValueError("Expected quaternion orientation in Panda model")
    w, x, y, z = _numbers(node.get("quat", "1 0 0 0"), 4)
    norm = hypot(w, x, y, z)
    if not norm:
        raise ValueError("Invalid Panda model quaternion")
    return dict(xyz=_numbers(node.get("pos", "0 0 0"), 3),
                xyzw=tuple(v / norm for v in (x, y, z, w)))


def _joint(link, name, kind):
    joint = _child(link, "joint", name)
    limits = _numbers(joint.attrib["range"], 2)
    if (joint.get("type", "hinge") != kind or limits[0] >= limits[1]
            or any(_numbers(joint.get("pos", "0 0 0"), 3))):
        raise ValueError(f"Unexpected Panda joint {name}")
    return dict(**_pose(link), axis=_numbers(joint.attrib["axis"], 3), limits=limits)


def panda_model(assets=None):
    """Read a fixed allowlist of transforms. Never load a task or expose XML to Cells."""
    if assets is None:
        assets = Path(find_spec("robosuite").origin).parent / "models/assets"
    robot = ElementTree.parse(assets / "robots/panda/robot.xml")
    gripper = ElementTree.parse(assets / "grippers/panda_gripper.xml")
    link = _child(_child(robot.find("worldbody"), "body", "base"), "body", "link0")
    arm = []
    for i in range(1, 8):
        link = _child(link, "body", f"link{i}")
        arm.append(_joint(link, f"joint{i}", "hinge"))
    hand = _child(link, "body", "right_hand")
    mount = _child(gripper.find("worldbody"), "body", "right_gripper")
    eef = _child(mount, "body", "eef")
    fingers = []
    for i, side in enumerate(("left", "right"), 1):
        finger = _child(mount, "body", side + "finger")
        slide = _joint(finger, f"finger_joint{i}", "slide")
        tip = _child(finger, "body", f"finger_joint{i}_tip")
        pad = _child(tip, "geom", f"finger{i}_pad_collision")
        if pad.get("type") != "box":
            raise ValueError("Expected Panda pad box")
        fingers.append(dict(**slide, tip=_pose(tip),
                            pad=dict(**_pose(pad), half_size=_numbers(pad.attrib["size"], 3))))
    return dict(arm=arm, hand=_pose(hand), mount=_pose(mount), eef=_pose(eef),
                grip_site=_pose(_child(eef, "site", "grip_site")), fingers=fingers)
