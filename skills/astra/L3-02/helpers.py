def nut_axial_position(shaft_point, exposed_end, nut_point):
    """Project a measured nut point along the shaft toward the exposed end, in metres from the shaft point."""
    points = np.asarray([shaft_point, exposed_end, nut_point], dtype=float)
    if points.shape != (3, 3) or not np.isfinite(points).all():
        raise ValueError('Provide three finite world XYZ points')
    axis = points[1] - points[0]
    length = np.linalg.norm(axis)
    if length < 1e-6:
        raise ValueError('Shaft direction is ambiguous')
    return float((points[2] - points[0]) @ axis / length)


def axial_progress(shaft0, end0, nut0, shaft1, end1, nut1):
    """Compute signed outward nut travel between observations in metres using corresponding rod landmarks."""
    return nut_axial_position(shaft1,end1,nut1)-nut_axial_position(shaft0,end0,nut0)


def signed_axial_turn(axis, before, after):
    """Signed degrees of a directed feature about a measured outward axis. Inputs are XYZ vectors."""
    a,u,v=np.asarray([axis,before,after],dtype=float)
    if a.shape!=(3,) or not np.isfinite([a,u,v]).all() or np.linalg.norm(a)<1e-9:
        raise ValueError('Invalid XYZ or axis')
    a=a/np.linalg.norm(a)
    u=u-(u@a)*a
    v=v-(v@a)*a
    if min(np.linalg.norm(u),np.linalg.norm(v))<1e-9:
        raise ValueError('No transverse direction')
    return math.degrees(math.atan2(float(a@np.cross(u,v)),float(u@v)))
