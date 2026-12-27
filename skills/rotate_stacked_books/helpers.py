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
