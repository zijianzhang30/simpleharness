from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from xml.etree import ElementTree as ET

from simpleharness.panda_model import panda_model


class PandaModelTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.robot = self.root / "robots/panda/robot.xml"
        self.gripper = self.root / "grippers/panda_gripper.xml"
        self.robot.parent.mkdir(parents=True)
        self.gripper.parent.mkdir()
        robot = ET.Element("mujoco")
        world = ET.SubElement(robot, "worldbody")
        ET.SubElement(world, "camera", name="hidden_camera", pos="10 20 30")
        link = ET.SubElement(ET.SubElement(world, "body", name="base"), "body", name="link0")
        for i in range(1, 8):
            link = ET.SubElement(link, "body", name=f"link{i}", pos="0 0 .1")
            ET.SubElement(link, "joint", name=f"joint{i}", range=f"-1 {i}", axis="0 0 1")
        ET.SubElement(link, "body", name="right_hand", quat="2 0 0 -2")
        ET.ElementTree(robot).write(self.robot)
        gripper = ET.Element("mujoco")
        mount = ET.SubElement(ET.SubElement(gripper, "worldbody"), "body", name="right_gripper")
        eef = ET.SubElement(mount, "body", name="eef", pos="0 0 .097")
        ET.SubElement(eef, "site", name="grip_site")
        for i, name in enumerate(("leftfinger", "rightfinger"), 1):
            finger = ET.SubElement(mount, "body", name=name)
            ET.SubElement(finger, "joint", name=f"finger_joint{i}", type="slide", axis="0 1 0",
                          range="0 .04" if i == 1 else "-.04 0")
            tip = ET.SubElement(finger, "body", name=f"finger_joint{i}_tip")
            ET.SubElement(tip, "geom", name=f"finger{i}_pad_collision", type="box", size=".008 .004 .008")
        ET.ElementTree(gripper).write(self.gripper)

    def test_parent_frames_and_joint_order(self):
        model = panda_model(self.root)
        self.assertNotIn("camera", str(model))
        self.assertEqual([link["limits"][1] for link in model["arm"]], list(range(1, 8)))
        self.assertEqual(model["arm"][0]["xyz"], (0, 0, .1))
        self.assertAlmostEqual(model["hand"]["xyzw"][2], -2 ** -.5)
        self.assertAlmostEqual(model["hand"]["xyzw"][3], 2 ** -.5)
        self.assertEqual(model["eef"]["xyz"], (0, 0, .097))
        self.assertEqual(model["fingers"][1]["limits"], (-.04, 0))
        self.assertEqual(model["fingers"][0]["pad"]["half_size"], (.008, .004, .008))

    def test_incompatible_model_fails_before_episode(self):
        xml = self.robot.read_text()
        for token, replacement in (("joint3", "missing"), ("0 0 .1", "0 0 nan"), ("-1 2", "3 2")):
            self.robot.write_text(xml.replace(token, replacement))
            with self.subTest(token=token), self.assertRaises(ValueError):
                panda_model(self.root)
