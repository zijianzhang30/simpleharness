def extraction_distances(before, after, outward):
    """Project each matched feature's XYZ displacement onto the live outward axis, in metres."""
    before = np.asarray(before, dtype=float)
    after = np.asarray(after, dtype=float)
    axis = np.asarray(outward, dtype=float)
    if before.ndim != 2 or before.shape[1] != 3 or before.shape != after.shape or not len(before):
        raise ValueError('Provide corresponding Nx3 feature samples')
    if axis.shape != (3,) or not np.isfinite(axis).all() or np.linalg.norm(axis) < 1e-9:
        raise ValueError('Provide a finite nonzero outward vector')
    if not np.isfinite(before).all() or not np.isfinite(after).all():
        raise ValueError('Use finite positions')
    return (after - before) @ (axis / np.linalg.norm(axis))
