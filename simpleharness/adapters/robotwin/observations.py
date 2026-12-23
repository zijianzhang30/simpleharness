"""RoboTwin RGB camera order and optical frame conversion."""
import numpy as np

from simpleharness.perception.geometry import Camera

CAMS = ('head', 'left_wrist', 'right_wrist')


def cameras_from_capture(capture):
    """SAPIEN graphics frames to optical frames (x right, y down, z forward)."""
    cameras = {}
    for name, image in capture['images'].items():
        data = capture['cameras'][name]
        u, v = data['center']
        k = [[data['focal'], 0, u-.5], [0, data['focal_y'], v-.5], [0, 0, 1]]
        cameras[name] = Camera(k, data['pose'] @ np.diag([1., -1., -1., 1.]),
                               image.shape[1], image.shape[0])
    return cameras
