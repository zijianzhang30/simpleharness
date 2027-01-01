def heading_increment_deg(before, after):
    """Return the signed shortest world-XY turn between two directed feature vectors, in degrees."""
    before = np.asarray(before, dtype=float)
    after = np.asarray(after, dtype=float)
    if before.shape != (2,) or after.shape != (2,) or not np.isfinite([before, after]).all():
        raise ValueError('Provide two finite directed XY vectors')
    if min(np.linalg.norm(before), np.linalg.norm(after)) < 1e-9:
        raise ValueError('Heading is ambiguous')
    cross = before[0] * after[1] - before[1] * after[0]
    return math.degrees(math.atan2(cross, before @ after))


def shared_turn(lower0, lower1, upper0, upper1):
    """Return conservative common signed degrees and layer mismatch from two pairs of directed XY vectors."""
    x=heading_increment_deg(lower0,lower1)
    y=heading_increment_deg(upper0,upper1)
    return (math.copysign(min(abs(x),abs(y)),x) if x*y>0 else 0.0, x-y)


def footprint_margin(xy_corners, target_center, target_heading, half_size):
    """Minimum signed edge margin for all observed XY corners inside an oriented rectangle in matching units."""
    p=np.asarray(xy_corners,dtype=float)
    c=np.asarray(target_center,dtype=float)
    h=np.asarray(target_heading,dtype=float)
    w=np.asarray(half_size,dtype=float)
    if p.ndim!=2 or p.shape[1]!=2 or not len(p) or any(x.shape!=(2,) for x in [c,h,w]):
        raise ValueError('Expected XY pairs')
    if not np.isfinite(p).all() or not np.isfinite([c,h,w]).all() or np.linalg.norm(h)<1e-9 or min(w)<=0:
        raise ValueError('Bad rectangle')
    a=h/np.linalg.norm(h)
    return float(np.min(w-np.abs((p-c)@np.array([[a[0],-a[1]],[a[1],a[0]]]))))


def stack_offset(lower_center, upper_center, lower_heading):
    """Upper center offset along and across the lower cover in measured XY units."""
    lower,upper,h=np.asarray([lower_center,upper_center,lower_heading],dtype=float)
    if lower.shape!=(2,) or not np.isfinite([lower,upper,h]).all() or np.linalg.norm(h)<1e-9:
        raise ValueError('Expected two finite XY centers and a directed XY heading')
    a=h/np.linalg.norm(h)
    delta=upper-lower
    return float(delta@a),float(a[0]*delta[1]-a[1]*delta[0])
