# Absorbing boundaries for replenished reconnection

Development direction agreed on 2026-11-18: reduce reflections at both upstream
and downstream boundaries while preserving sustained plasma and magnetic-flux
supply. This is a development plan, not an enabled or validated boundary method.

## Current evidence

The matched restored-upstream runs use commit `2c026034`, mode 4, and a fixed
Harris reservoir in the x1 ghost cells. Their only parameter differences are the
two x2 boundary flags. The outflow case retains a narrow sheet at 7.5 Alfven
times, while the diode case already has a broad, predominantly downward exhaust.
These observations establish sensitivity to the boundary prescription. They do
not measure a reflection coefficient or establish the cause of X-point trapping.

Mode 4 resets upstream ghost velocities to zero together with density, energy
and magnetic field. Native diode clips inward normal momentum and copies total
energy. Neither prescription separates incoming from outgoing MHD disturbances.

## Physical requirements

- Upstream: retain the exterior reservoir targets `rho=p=1`, `By=±B0`, `Bz=0`.
  Impose the compatible incoming information while allowing outgoing disturbances
  and the inflow velocity to evolve. Replenishment remains the default. The new
  method must not damp away the mean inflow or require every ghost primitive to
  remain at its initial value.
- Downstream: transmit the exhaust and reconnected magnetic structures. Set
  incoming wave information using a declared exterior model. Do not restore the
  initial Harris sheet or drive the exhaust velocity or reconnected field to zero.
  Exterior pressure and reference-state evolution require explicit tests.
- All faces: preserve the constrained-transport magnetic constraint and consistent
  mass, momentum and total-energy transport, including viscous and resistive terms.

The objective is measured, small reflection and an interior solution insensitive
to boundary placement. No local boundary prescription guarantees zero reflection
for every oblique wave and nonlinear magnetic structure.

## First implementation

Start with a characteristic boundary treatment feeding the existing HLLD solver.
Keep outgoing information from the interior and control incoming disturbances.
Recompute wave directions using the evolving local boundary state. A fixed
zero-velocity reference must not determine incoming/outgoing classification when
the actual flow changes regime. Retain the mean reservoir through compatible
incoming constraints rather than a second hard reset after the characteristic step.

The inactive `src/mhd/characteristic_boundary.hpp` provides the ideal-MHD
eigensystem and a projection about a supplied reference state. Its current
`ExteriorState` uses that reference for both the projection and wave speeds.
It is not yet a nonlinear absorbing boundary. Its local algebra regression was
rebuilt against the current worktree on 2026-11-18: 945 states and 15,120 oriented
projections passed. No end-to-end wave-transmission result exists yet.

Integration must cover boundary reconstruction and ghost stencils in
`mhd_fluxes.cpp`, the fallback in `mhd_fofc.cpp`, and the face/ghost contributions
to `mhd_corner_e.cpp`. Keep the physical normal magnetic face CT-evolved. Specify
the diffusive ghost gradients and audit the final numerical fluxes and edge EMFs.
Do not change the bulk solver, physical resistivity or viscosity to mask a
boundary defect.

## Validation sequence

1. Send resolved small fast, slow and Alfven packets through each boundary
   orientation on known uniform backgrounds. Include mean inflow/outflow, normal
   and oblique incidence, and zero/near-zero normal magnetic field. Compare with
   an extended-domain solution at identical interior resolution. A provisional
   normal-incidence target is reflected characteristic amplitude below 1 percent
   of incident amplitude, with convergence under refinement. This is our test
   target, not a published universal threshold.
2. Test an unperturbed equilibrium and a pressure-balanced magnetic island
   leaving the domain. Check force balance, positivity, CT divergence and actual
   numerical transport. Repeat with finite eta/nu, FOFC, multiple blocks, MPI
   and a restart before calling the boundary ready for reconnection.
3. If measured reflection remains significant, add a smooth absorbing buffer as
   a separate control. Its damping must target disturbances about a compatible
   mean flow and field. Vary width and damping time independently. Account for
   all added source terms, and do not independently relax magnetic components in
   a way that breaks CT. Keep the old outward-only upstream sponge disabled.
4. After these checks, test the boundary in reconnection with the established
   upstream supply, `S=10^6`, WENOZ/HLLD/RK3 and FOFC. Retain `20 t_A` and movie
   cadence `0.1 t_A`. Use boundary switches to isolate upstream and downstream
   changes before judging their combination. The existing two production runs
   remain unchanged as controls; this plan submits no additional campaign jobs.

## Verified references

Meier, Glasser, Lukin and Shumlak (2012), *Modeling open boundaries in dissipative
MHD simulation*, JCP 231, 2963–2976, DOI 10.1016/j.jcp.2012.01.003.
[Section 4.1](https://www.aa.washington.edu/sites/aa/files/research/cpdlab/docs/Meier_JCP12.pdf)
describes the incoming/exterior and outgoing/interior flux split. Section 6
documents limitations for oblique propagation and important diffusive effects.
Their lacuna method is distinct from the optional simple buffer proposed here.

Kee, Tarr, Schuck, Linton and Leake (2025), *Simulating the photospheric to coronal
plasma using magnetohydrodyanamic characteristics II: reflections on non-reflecting
boundary conditions*, arXiv:2501.17995v1.
[Sections IV–V](https://arxiv.org/html/2501.17995v1#S4)
compare an exiting magnetic structure with an extended-domain solution and show
that a nominally non-reflecting boundary can disrupt force balance. This motivates
the nonlinear exit test in addition to wave packets. Titles, authors, abstracts
and the cited sections were checked directly on 2026-11-18.
