def axial_residual(shaft_point, exposed_end, nut_point):
    """Return the radial offset vector in metres from the observed shaft line to a nut point."""
    p=np.asarray(shaft_point,dtype=float)
    axis=np.asarray(exposed_end,dtype=float)-p
    along=nut_axial_position(shaft_point,exposed_end,nut_point)
    return np.asarray(nut_point,dtype=float)-p-along*axis/np.linalg.norm(axis)
