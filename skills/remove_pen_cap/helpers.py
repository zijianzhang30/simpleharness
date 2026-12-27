def cap_axis(barrel_samples, cap_point):
    """Return the unit world axis from the observed barrel toward the observed cap."""
    points = np.asarray(barrel_samples, dtype=float)
    cap = np.asarray(cap_point, dtype=float)
    if points.ndim != 2 or points.shape[1] != 3 or len(points) < 3 or cap.shape != (3,):
        raise ValueError('Provide at least three barrel XYZ samples and one cap XYZ point')
    if not np.isfinite(points).all() or not np.isfinite(cap).all():
        raise ValueError('Use finite positions')
    origin = points.mean(axis=0)
    _, spread, basis = np.linalg.svd(points - origin, full_matrices=False)
    axis = basis[0]
    toward_cap = (cap - origin) @ axis
    if spread[0] < 1e-6 or abs(toward_cap) < 1e-6:
        raise ValueError('Axis or cap direction is ambiguous')
    return axis if toward_cap > 0 else -axis
