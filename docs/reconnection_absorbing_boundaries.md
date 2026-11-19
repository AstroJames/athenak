# Absorbing boundaries for replenished reconnection

Development direction agreed on 2026-11-18: reduce reflections at both upstream
and downstream boundaries while preserving sustained plasma and magnetic-flux
supply. The first opt-in solver prototype is implemented and tested in
`tests/boundary_wave`. It is **not enabled for reconnection**: the nonlinear exit
and oblique-wave results do not yet justify a production run.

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

`src/mhd/characteristic_boundary.hpp` supplies a complete primitive eigenbasis,
including zero normal magnetic field, and a scaled pivoted characteristic solve.
The boundary wrapper now linearizes and classifies waves using the evolving
interior state. Invalid projected states fall back to interior extrapolation and
increment a visible counter. A pressure-only reference is retained as an explicit
benchmark option, but its measured reflections rule it out as the exhaust default.

The opt-in hooks cover reconstructed x1/x2 HLLD states and the single-pass FOFC
states and electric fields. Ghost thermodynamics and tangential magnetic fields
use the same prescription. The normal ghost field follows the discrete divergence
equation. Physical normal faces remain CT-evolved, and corner electric fields use
the standard CT calculation with these ghost primitives and face fluxes. Resistive
and viscous operators use the resulting ghost gradients without a separate sponge.
An optional numerical-transport counter follows the actual RK recurrence and final
fluxes after diffusion and FOFC. Counters reset on restart and cover the current
invocation, not the previous checkpoint's transport.

The supported prototype is uniform 1D/2D Newtonian ideal-gas MHD without passive
scalars or shearing, with single-pass FOFC. Unsupported configurations are rejected
by `ValidateCharacteristicBCs()`. Existing problems do not set the opt-in config.
The current-sheet modes 1–4 and the two Trillium controls are unchanged.

## First measured results (2026-11-18)

WENOZ/HLLD/RK3 and FOFC were used throughout. Normal packets have amplitude
`1e-5`, width `0.06`, rho=p=1, B_normal=1, B_t=(0.7,0.3), except the explicit
zero-normal-field and mean-flow cases. The short domain is [-0.5,0.5]. References
have identical cell spacing and boundaries outside the return-signal region.
The reported normal metric is the maximum characteristic residual relative to
that reference, divided by incident characteristic amplitude. It includes all
characteristic families, rather than asserting every residual is a reflected wave.

- Independent Jacobian/eigenpair checks: 945 backgrounds, 15,120 oriented
  projections, and additional tests for evolving superfast flow, rotated face
  states and explicit invalid-state fallbacks pass.
- Twenty end-to-end normal cases across +/-x and +/-y pass the provisional 1%
  amplitude target at 128 cells along propagation. These include fast, Alfven,
  slow and advected entropy packets, zero normal field, and superfast mean flows.
  No projection fallback occurs in these runs.
- The slow-packet residual with ordinary outflow is 16.10% at 128 cells and
  16.30% at 256. The characteristic result is 0.136% and 0.0350%, respectively.
  The exact-zero-normal-field fast case remains below 1%, but its 0.094% to
  0.192% refinement trend needs investigation. The peak lies in the last outlet
  cell, mainly in a stationary characteristic. Do not claim convergence for
  every degenerate case from the algebra tests.
- For a localized 45-degree packet, the 2D primitive-state relative L2 error is
  1.57% at 48² and 1.92% at 96², versus 2.89% and 3.34% with outflow.
- A force-balanced magnetic island advected at vy=0.5 leaves a relative L2
  state error of 7.76% and 8.41% at 48² and 96², versus 25.80% and 27.05%
  for outflow. The pressure-only reference gives 10.53% and 11.87% and gives
  30.0% and 58.5% for the oblique packet. It is rejected as an absorbing model.
  These L2 errors use the norm of the initial primitive perturbation for
  normalization. They are not reflection coefficients or reconnection rates.
- Uniform equilibrium, finite eta=nu=1.697056272e-5, one versus multiple blocks,
  1/2/4 MPI ranks, and restart comparisons pass. A deliberately corrupted
  predicted mass flux forces the production FOFC routine at all four physical
  face orientations: the repaired fluid fluxes and EMFs match the characteristic
  LLF states and leave the saved physical state unchanged.
- Active and ghost-cell CT divergence stays at round-off (below 3e-12 in these
  runs). Measured mass, momentum and total-energy changes balance the integrated
  numerical boundary fluxes to round-off. The unit-box budget probes have
  absolute residuals below 2e-14.

The island uses Az=amp*a*exp[-(x²+y²)/(2a²)], amp=0.8, a=0.08, guide Bz=0.2,
rho=1 and p=1+amp²(1-r²/a²)exp[-r²/a²]/2. Its continuum force balance and
magnetic divergence were independently verified symbolically. The island runs
finish at code time 1.4. These times are benchmark code units, not reconnection
t/t_A. The localized oblique packet has a divergence-free discrete vector-potential
initialization. It is not a globally pure plane-wave eigenmode after localization.

Build with `-DPROBLEM=tests/boundary_wave` and run
`ATHENA_CHARACTERISTIC_EXECUTABLE=/path/to/athena python tst/scripts/mhd/characteristic_boundary.py`.
The same regression detects MPI builds and adds 2/4-rank comparisons. Set
`ATHENA_CHARACTERISTIC_RESULTS` to retain its inputs, logs, state tables and JSON
summary outside the repository. Algebra tests use
`tst/unit/build_characteristic_test.sh BUILD_DIR OUTPUT_DIR` followed by the
resulting executable. The existing reservoir/diode regression also still passes.
CPU SERIAL and SERIAL+MPI builds were tested. GPU execution is not yet validated.

The first candidate therefore improves transmission but **fails the nonlinear
exhaust requirement**. The next development must address the transverse force
balance and evolving exterior mean, and resolve the zero-normal-field refinement
trend. A separately tested smooth buffer remains an option. No pressure clamp,
Harris reset at the exhaust, or old inflow-suppressing sponge should be promoted
on the strength of the normal-packet results. No new 20 t_A campaign was launched.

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
