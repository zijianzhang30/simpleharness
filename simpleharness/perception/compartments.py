"""Find rectangular openings in calibrated tabletop depth, with world Z up.

Wall locations and spans are estimates from visible surfaces. They do not
certify free space, a floor height, the object's front, or a grasp pose.
"""
from itertools import combinations
from operator import index

import numpy as np

from .measure import measure_region


def _edges(points, valid):
    """Keep steep faces and the higher side of depth breaks, including thin lips."""
    grid = np.full((*valid.shape, 3), np.nan)
    grid[valid] = points
    edges = np.zeros(valid.shape, dtype=bool)
    for view, mask in ((grid, edges), (grid.swapaxes(0, 1), edges.T)):
        for offset in (1, 4):
            delta = view[offset:] - view[:-offset]
            dz = delta[..., 2]
            if offset == 1:
                mask[offset:] |= dz > .015
                mask[:-offset] |= dz < -.015
            else:
                # A step across a rim has one large jump. A visible vertical face
                # changes height gradually along the intervening samples.
                middle = view[2:-2, :, 2]
                smooth = np.abs(middle - (view[4:, :, 2] + view[:-4, :, 2]) / 2) < .005
                steep = smooth & (np.abs(dz) > .012) & (np.hypot(delta[..., 0], delta[..., 1]) < .010)
                mask[offset:] |= steep
                mask[:-offset] |= steep
    return grid[edges]


def _basis(xy):
    """Find two perpendicular families of walls by concentration of line votes."""
    sample = xy[::max(1, len(xy) // 4000)]
    sample = sample - np.mean(sample, axis=0)

    def score(degrees):
        angle = np.deg2rad(degrees)
        c, s = np.cos(angle), np.sin(angle)
        axes = np.array([[c, -s], [s, c]])
        value = 0.
        for normal in axes.T:
            bins = np.rint((sample @ normal) / .004).astype(int)
            counts = np.bincount(bins - bins.min()).astype(float)
            value += counts @ counts + counts[:-1] @ counts[1:]
        return value, axes

    coarse = max(range(-44, 46, 2), key=lambda deg: score(deg)[0])
    return max((score(a) for a in np.arange(coarse-2, coarse+2.1, .25)), key=lambda v:v[0])[1]


def _walls(normal, along, height):
    """Score distinct supported lengths so a single tall edge has little weight."""
    bins = np.rint(normal / .003).astype(int)
    bins -= bins.min()
    width = np.rint((along - along.min()) / .008).astype(int)
    occupied = np.unique(bins * (width.max()+1) + width)
    spans = np.bincount(occupied // (width.max()+1))
    votes = np.convolve(spans, [1, 2, 1], mode='same')[:len(spans)]
    walls = []
    for idx in np.argsort(-votes):
        if votes[idx] < 10 or len(walls) >= 14:
            break
        if not spans[idx]:
            continue
        pos = np.median(normal[bins == idx])
        if any(abs(pos - other[0]) < .020 for other in walls):
            continue
        # Thin rims seen from overhead often contribute two parallel edges.
        nearby = normal[np.abs(normal - pos) <= .011]
        pos = float(np.mean(nearby))
        near = np.abs(normal - pos) <= .007
        walls.append((pos, along[near], height[near]))
    return sorted(walls, key=lambda w:w[0])


def _side(wall, start, end):
    """Require support along the side itself, ignoring crossing walls at corners."""
    _, along, z = wall
    inner = (start + .009 < along) & (along < end - .009)
    a = along[inner]
    if len(a) < 4:
        return None
    bins = max(4, int((end - start - .018) / .012))
    counts = np.histogram(a, bins, (start+.009, end-.009))[0]
    if np.count_nonzero(counts) < .65 * bins:
        return None
    return float(np.percentile(z[inner], 97))


def _rectangles(walls):
    # A partial divider can split one bay without extending into adjacent bays.
    first, second = walls
    for i, j in combinations(range(len(first)), 2):
        a, b = first[i][0], first[j][0]
        if not .034 <= b-a <= .60:
            continue
        cross = [(w, _side(w, a, b)) for w in second]
        sides = [(w[0], z) for w, z in cross if z is not None]
        for (c, zc), (d, zd) in zip(sides, sides[1:]):
            if not .034 <= d-c <= .60:
                continue
            za, zb = _side(first[i], c, d), _side(first[j], c, d)
            if za is None or zb is None:
                continue
            if any(_side(w, c, d) is not None for w in first[i+1:j]):
                continue
            yield a, b, c, d, [za, zb, zc, zd]


def _visible_drop(camera, depth, pixel, axes, xy, span, heights):
    """Reject solid tops and rays passing through unrelated distant scenery."""
    r, c = pixel
    hits = 0
    threshold = np.median(heights) - .012
    for i in range(r-2, r+3):
        for j in range(c-2, c+3):
            z = depth[i,j]
            if not np.isfinite(z) or z <= 0:
                continue
            point = camera.back_project((i,j), z)
            offset = np.abs((point[:2] - xy) @ axes)
            if np.all(offset <= span/2 + .012) and point[2] < threshold:
                hits += 1
                if hits >= 4:
                    return True
    return False


def compartments(camera, depth, box):
    """Estimate openings inside a tight pixel box (top,left,bottom,right)."""
    box, _, region = measure_region(camera, depth, box)
    result = dict(box_rc=box, openings=[], status='insufficient_evidence')
    if region is None:
        return result
    top, left, bottom, right = box
    crop = depth[top:bottom, left:right]
    p = _edges(region.points, np.isfinite(crop) & (crop > 0))
    if len(p) < 24:
        return result
    # Bound work and exclude distant background outside a tabletop-sized crop.
    center = np.median(p, axis=0)
    p = p[np.max(np.abs(p - center), axis=1) < .8]
    if len(p) < 24:
        return result
    axes = _basis(p[:, :2])
    u, v = (p[:, :2] @ axes).T
    walls = [_walls(u,v,p[:,2]), _walls(v,u,p[:,2])]
    candidates = []
    for a,b,c,d,heights in _rectangles(walls):
        xy = axes @ [(a+b)/2, (c+d)/2]
        # Project an approximate rim centre, never substitute it for a drop height.
        try:
            row, col, _ = camera.project((*xy, np.mean(heights)))
        except ValueError:
            continue
        rc = [round(row), round(col)]
        span = np.array([b-a, d-c])
        if not (top+2 <= rc[0] < bottom-2 and left+2 <= rc[1] < right-2):
            continue
        if _visible_drop(camera, depth, rc, axes, xy, span, heights):
            opening = dict(center_xy_m=xy.round(4).tolist(), rim_pixel_rc=rc,
                           span_uv_m=span.round(4).tolist(), wall_z_m=np.round(heights,4).tolist())
            candidates.append((opening, (a,b,c,d)))
    if candidates:
        candidates.sort(key=lambda item:item[0]['rim_pixel_rc'])
        # Compare actual fitted wall identities before rounding to display precision.
        pairs = dict(u=[], v=[])
        for i, j in combinations(range(len(candidates)), 2):
            a,b,c,d = candidates[i][1]
            e,f,g,h = candidates[j][1]
            if (c,d) == (g,h) and (b == e or f == a):
                pairs['u'].append([i,j] if b == e else [j,i])
            if (a,b) == (e,f) and (d == g or h == c):
                pairs['v'].append([i,j] if d == g else [j,i])
        result.update(status='candidates', axes_uv=axes.T.round(5).tolist(),
                      openings=[item[0] for item in candidates], aligned_pairs=pairs)
    return result


def check_region(layout, opening, point):
    """Check one current visible point against a previously observed static layout."""
    if isinstance(opening, (bool, np.bool_)) or not 0 <= index(opening) < len(layout['openings']):
        raise ValueError('Unknown opening index')
    if point is None:
        return dict(status='unknown')
    point = np.asarray(point, dtype=float)
    if point.shape != (3,) or not np.isfinite(point).all():
        raise ValueError('Expected finite XYZ')
    item = layout['openings'][opening]
    offset = np.asarray(layout['axes_uv']) @ (point[:2] - item['center_xy_m'])
    margin = float(np.min(np.asarray(item['span_uv_m'])/2 - np.abs(offset)))
    # Allow a band around each fitted wall for thickness and calibration error.
    status = 'inside_xy' if margin > .010 else 'outside_xy' if margin < -.010 else 'near_wall'
    return dict(status=status, margin_m=round(margin,4), offset_uv_m=offset.round(4).tolist())
