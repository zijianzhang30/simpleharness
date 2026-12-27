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
