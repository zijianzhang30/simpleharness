"""Episode-local RGB inspection. The adapter provides camera names and timestamps."""
from operator import index


LOOK_GUIDE = """robo.look(camera,crop=(top,left,bottom,right),zoom=2) appends a labeled RGB crop
to the next observation. Use original pixel coordinates, bottom/right exclusive.
Crop and integer zoom 1..8 are optional. Use image_order and look_views to check
the camera and capture step. A crop taken before motion is historical.
"""


def crop_rgb(rgb, crop=None, zoom=1, marks=(), projected=()):
    """Copy a crop from the original raster without changing calibration or the source."""
    height, width = rgb.shape[:2]
    r, c, end_r, end_c = (0, 0, height, width) if crop is None else map(index, crop)
    if not (0 <= r < end_r <= height and 0 <= c < end_c <= width):
        raise ValueError("crop must be inside the frame, with exclusive bottom/right")
    zoom = index(zoom)
    if not 1 <= zoom <= 8 or (end_r - r) * (end_c - c) * zoom**2 > 4194304:
        raise ValueError("zoom must be 1..8 and output at most 4 megapixels")
    image = rgb[r:end_r, c:end_c].copy()
    for row, col in marks:
        y, x = index(row) - r, index(col) - c
        if not (0 <= y < len(image) and 0 <= x < image.shape[1]):
            raise ValueError("mark outside crop")
        image[y, max(0, x - 3):x + 4] = (255, 0, 0)
        image[max(0, y - 3):y + 4, x] = (255, 0, 0)
    for point in projected:
        if point is None:
            continue
        y, x = point[0] - r, point[1] - c
        if 0 <= y < len(image) and 0 <= x < image.shape[1]:
            image[y, max(0, x - 4):x + 5] = (0, 255, 255)
            image[max(0, y - 4):y + 5, x] = (0, 255, 255)
    return image if zoom == 1 else image.repeat(zoom, axis=0).repeat(zoom, axis=1)


class CropQueue:
    """Resolve and copy frames at request time. Deliver once, after the current views."""

    def __init__(self):
        self.pending = []

    def request(self, resolve, sources, crop, zoom, marks):
        sources = sources if isinstance(sources, list) else [sources]
        if not sources or len(sources) + len(self.pending) > 8:
            raise ValueError('Select up to eight views per Cell')
        if type(zoom) is not int or not 1 <= zoom <= 8:
            raise ValueError('Use integer zoom 1..8')
        if crop is not None and (not isinstance(crop, list) or len(crop) != 4
                                 or any(type(x) is not int for x in crop)):
            raise ValueError('Expected four integer crop boundaries')
        if (not isinstance(marks, list) or len(marks) > 32 or
                any(not isinstance(m, list) or len(m) != 2 or any(type(x) is not int for x in m)
                    for m in marks)):
            raise ValueError('Use at most 32 integer (row,col) marks')
        staged = []
        pixels = sum(v.shape[0]*v.shape[1] for _, v in self.pending)
        for source in sources:
            rgb, info = resolve(source)
            view = crop_rgb(rgb, crop, zoom, marks)
            pixels += view.shape[0]*view.shape[1]
            if pixels > 4194304:
                raise ValueError('Use at most 4 megapixels of views per Cell')
            name = f'look_{len(self.pending) + len(staged)}'
            staged.append((dict(info, name=name, crop=crop, zoom=zoom, marks=marks), view))
        self.pending.extend(staged)
        return [meta for meta, _ in staged]

    def take(self, packet, cameras):
        if not self.pending:
            return {}
        views = {meta['name']: image for meta, image in self.pending}
        packet['look_views'] = [meta for meta, _ in self.pending]
        packet['image_order'] = [*cameras, *views]
        self.pending.clear()
        return views
