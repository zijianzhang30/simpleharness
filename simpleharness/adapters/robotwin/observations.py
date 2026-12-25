"""RoboTwin RGB camera order and optical frame conversion."""
import numpy as np

from simpleharness.perception.geometry import Camera

CAMS = ('head', 'left_wrist', 'right_wrist')


def check_image_order(packet, count, shared):
    """Only requested crops may follow the three original camera images."""
    views = packet.get('look_views', [])
    if not isinstance(views, list) or len(views) > 8 or count != len(CAMS) + len(views):
        raise ValueError('Unexpected RoboTwin image count')
    if views:
        order = [*CAMS, *(f'look_{i}' for i in range(len(views)))]
        if (not shared or packet['turn'] <= 1 or not packet.get('capabilities', {}).get('look')
                or packet.get('image_order') != order or any(
                    not isinstance(v, dict) or v.get('name') != f'look_{i}' or v.get('camera') not in CAMS
                    or type(v.get('step')) is not int or not 0 <= v['step'] <= packet['state']['step']
                    for i, v in enumerate(views))):
            raise ValueError('Unexpected RoboTwin crop metadata')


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
