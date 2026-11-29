# Reconnection in the X-point frame

The moving window translates along y while retaining the production upstream reservoir
and downstream characteristic boundary-flux treatment. It does not remap the magnetic
field or pin a null algebraically to the central cell. Feedback keeps a persistent main
X near the centre, with finite lag and permitted excursions.

## Frame update

`src/pgen/reconnection_frame.hpp` runs after an accepted integration step through the
problem's `user_step_func`. During each step the frame is inertial. A change `dv` in
frame velocity applies the exact uniform boost to active conserved cells:

```
my_new = my_old - rho*dv
E_new  = E_old - dv*my_old + 0.5*rho*dv*dv
```

Density and magnetic fields remain unchanged. The driver then rebuilds boundary and
primitive states and recomputes the timestep. The upstream reference and user ghost
momentum/kinetic energy use the same frame velocity. Laboratory coordinates satisfy
`y_lab = y_grid + offset_y`; the offset advances with the velocity used for the
completed step.

## Main-X selection and smooth feedback

At the configured interval, the detector searches along the sheet inside an x strip
around the previous site. Bilinear magnetic nulls are classified by their Jacobian; only
X points are candidates. Selection is deterministic across MPI orderings. The previous
main X is retained through brief exchanges of peak current; a sufficiently stronger
replacement must persist for the confirmation interval. Lost or ambiguous identities do
not supply an inferred jump velocity.

With a positive `xframe_acceleration_limit`, uncertain handovers suspend feedback until
the new local identity settles. The filtered velocity change is bounded by acceleration
times the elapsed control time. With a zero limit, the original filtered controller
remains available for the earlier accepted 3072² runs. Both configurations belong to the
campaign; their distinction is intentional.

The revised production settings are an 8-cycle interval, radius 0.25, centering time
0.05 t_A, filtering time 0.02 t_A, confirmation time 0.02 t_A, 5% current advantage,
acquisition after 1 t_A, and acceleration limit 0.16666666610732282 in code units.
Runtime defaults and historical input fixtures are not substitutes for the archived
input of a particular production run.

## Outputs and restart

`*.xframe.hst` records time, offset, frame velocity, selected X position in grid and
laboratory coordinates, validity, candidate count, identity reset, and absolute current.
`*.xpoints.csv` and `*.opoints.csv` remain independent null catalogues. Reconnection
history uses the same electric-field normalization as the laboratory-frame run.

The `<xframe_state>` restart section saves the controller, pending challenger, settling
state, and frame position with round-trip precision. Continue with the native checkpoint
so that both fields and controller state are restored. A missing main X beyond the
configured tolerance stops the run explicitly.

## Verification

- `test_reconnection_dominant_x.cpp`: deterministic identity selection, delayed
  handovers, and bounded frame response.
- `test_reconnection_frame.py`: analytic advected X, uniform boost equivalence,
  restart state, and MPI agreement. Requires an MPI-enabled binary.
- `test_reconnection_frame_boundary.py --absorber`: quiet-sheet comparisons at
  production spacing for constant boosts.
- `test_reconnection_frame_acceleration.py --absorber`: repeated independent
  checkpoint boosts, including reversal of the moving outlets.
- `test_reconnection_common_flux.py --reference EXE`: short before/after solver
  parity, restart, and accepted-flux accounting.

The test-only potential field and prescribed laboratory velocity are retained for these
checks. They are disabled in production. Finite tests do not prove that every nonlinear
handover is harmless; inspect the frame history alongside movies and boundary transport
when evaluating a run.
