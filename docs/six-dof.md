# Six-degree-of-freedom motion in LIBERO-PRO

Use the M3 trajectory controller (`--memory-mode M3 --trajectory-motion`) or
`--duplex` for six-value moves. The old three- and five-value calls keep
their existing semantics. The adapter rejects six-value moves when trajectory
control is disabled. No extra model, camera input or robot call is required.

## Coordinates

| Input | Translation | Rotation |
| --- | --- | --- |
| `pose=[x,y,z,pitch,yaw,roll]` | World metres | Absolute hand orientation in radians |
| `delta=[dx,dy,dz,rx,ry,rz]` | World metres | One rotation vector in the measured hand frame, radians |

Absolute orientation uses `Rz(yaw) @ Rx(pi + pitch) @ Rz(roll)`, mapping
hand axes to world axes. At zero the hand points down with its X axis along
world X. Positive pitch tilts the approach toward world Y before yaw turns
the tilted hand about world Z. Roll twists the fingers about hand +Z.
This convention differs from standard XYZ Euler angles.

`robo.state().pose6` reconstructs the measured hand pose from its xyzw
quaternion. The canonical pitch is in [0, π]. At a vertical approach only
one heading is identifiable, so the reported roll is zero and yaw absorbs the
twist. Compare rotations using the measured orientation error. Subtracting
the three displayed angles separately is ambiguous.

For a relative turn, the last three values describe a single axis times its
angle. The target is `R_measured @ Exp([rx,ry,rz])`. Split turns larger than
π radians into smaller increments. Use moves below π for a specific direction
at the half-turn boundary. Set the last three components to zero to track
the entire current orientation while translating.

```python
s = robo.state()
# In verified free space, twist 30 degrees about the hand's current approach.
t = robo.move(delta=[0, 0, 0, 0, 0, np.pi / 6])
print(t.status, t.error_m, t.orientation_error_rad, t.steps)
```

The same conventions apply to queued `pose` and `delta` actions. Use a
consistent absolute pose dimension throughout a blended `via` or `fly`
path. Each relative action starts from its actual execution-time pose.

## Verification

The Panda reachability check uses the full angular Jacobian. The trajectory
tracks the shortest rotation with all three OSC rotation channels. To reach
a six-value target, both the position and total rotation error must pass.
The maximum angular tolerance is 0.05 rad. For a nonzero turn the tolerance
is 20% of the initial angular error, clamped to [0.005, 0.05] rad.
A request already inside both tolerances can finish without a tick.
Check `t.orientation_tolerance_rad` and `t.orientation_error_rad`.
With diagnostics enabled, `t.diagnostic.remaining_rotvec_world_rad` is the
remaining world-frame rotation. A six-value progress check contains step,
position error in metres and total angular error in radians.

Run `python -m unittest discover -s tests` for the offline tests. The
server's `tools/check_libero_six_dof.py` also exercises Python Cells,
a queued turn and a blended path in a fixed LIBERO-PRO reset. This scripted
check uses no model calls. It tests free-space motion, with no task score.
A verified endpoint does not establish path clearance or grasp success.
Physical arms require separate validation of axes, control and safety limits.
