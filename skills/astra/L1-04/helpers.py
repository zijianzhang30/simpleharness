def rim_center_xy(points):
    """Fit a circle to at least three non-collinear world XYZ rim samples and return center XY and radius in metres."""
    points = np.asarray(points, dtype=float)
    if points.ndim != 2 or points.shape[1] != 3 or len(points) < 3 or not np.isfinite(points).all():
        raise ValueError('Provide finite Nx3 rim samples from one cup')
    xy = points[:, :2]
    origin = xy.mean(axis=0)
    xy = xy - origin
    design = np.column_stack((2 * xy, np.ones(len(xy))))
    fit, _, rank, _ = np.linalg.lstsq(design, (xy**2).sum(axis=1), rcond=None)
    if rank < 3:
        raise ValueError('Rim samples are collinear')
    center = fit[:2]
    return origin + center, float(np.sqrt(max(0., fit[2] + center @ center)))
