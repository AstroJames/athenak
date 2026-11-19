# Absorbing boundaries for replenished reconnection

Development direction agreed on 2026-11-18: reduce reflections at both upstream
and downstream boundaries while preserving sustained plasma and magnetic-flux
supply. The opt-in solver prototype and a follow-up treatment for advected
equilibria are implemented in `tests/boundary_wave`. The latter resolves the
nonconvergent island-exit result in this benchmark. It is **not enabled for
reconnection**. Further tests below identify and fix independent solver symmetry
defects, but show that the equilibrium-gradient model retains an incoming-wave
offset after strong pulses. It is unsuitable as a general reconnection exhaust
boundary in its current form.

A separate, simpler ghost-state consistency repair is now available in
`current_sheet_2zone`. It corrects reservoir gas pressure and optionally extends
the normal fields with zero discrete ghost divergence at both boundary pairs. It retains
native outflow/diode velocities and is not a characteristic absorbing boundary.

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
  The original exact-zero-normal-field refinement numbers were invalid because
  the diagnostic eigenbasis was singular. The correction below supersedes that
  diagnosis. The solver's regularized eigenbasis did not require changing.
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

The first candidate improves transmission but fails the nonlinear exhaust test.
The following changes address that specific failure. No new 20 t_A campaign was
launched, and no existing reconnection input or current-sheet boundary changed.

## Diagnostic and magnetic-profile corrections

At exactly zero normal field, the generic Python eigensolver returned only five
independent vectors for the seven-dimensional system, with condition number
5.9e30. Inverting that basis produced meaningless stationary-mode amplitudes.
The diagnostic now constructs an orthonormal SVD basis for each repeated-speed
subspace and measures its vector norm, which is invariant to rotations within
that subspace. Independent Jacobian, conditioning and rotation checks cover
81 backgrounds. The corrected fast-packet relative residual is 0.534% at 64
cells, 0.0303% at 128, 0.000238% at 256 and 0.000240% at 512. The small plateau
scales with incident amplitude as expected for a locally linear boundary model.
The earlier claim of a worsening zero-normal-field solver error is withdrawn.

A separate implementation defect was real: averaging the full cell-centred
tangential-field target onto faces filtered the already staggered transverse
profile twice. Ghost faces now retain the native staggered profile plus the
averaged characteristic correction. A zero correction therefore leaves that
profile unchanged. A superfast island intersecting the outlet at initialization
exposed a 7.4e-4 field error before the fix and zero afterwards. The regression
also checks internal energy against the actual face-field averages. Normal
physical faces remain CT-evolved.

## Incoming gradients for advected equilibria

An exiting pressure-balanced island needs incoming characteristic information
to maintain transverse force balance. Repeatedly projecting its state towards
a uniform exterior removes part of that information. This is consistent with
the failure mechanism discussed by [Kee et al., section V](https://arxiv.org/html/2501.17995v1#S5).
Our follow-up is a conditional equilibrium model, not a generally transparent
exterior solution.

For the local primitive state
`q=(rho,v_n,v_t1,v_t2,p,B_t1,B_t2)`, write the ideal equations as
`partial_t q + A_n partial_n q + C = 0`, where `A_n=R Lambda L` and `C` contains
transverse derivatives. Removing transverse advection gives
`D=C-sum_t v_t partial_tangent q`. In the fluid frame,

```
L (partial_time + v . grad) q = -(Lambda - v_n I) g - L D,
g = L partial_n q.
```

For outward material flow, the new option retains the interior outgoing
gradients and sets each incoming gradient to
`g_j=-(L D)_j/(lambda_j-v_n)`. This preserves the incoming gradients of a
uniformly advected force-balanced structure. The denominator cannot vanish for
an incoming wave when material flows outwards. The cell-centred normal field
enters this local PDE calculation, while the physical Riemann solver retains
the CT face-normal field. One-sided second-order normal derivatives and central
transverse derivatives supply a linear ghost extension. The face-state and FOFC
paths use that extension instead of applying another uniform-reference reset.

Stagnation and backflow use the original characteristic reservoir prescription.
Invalid outward gradient solves and inadmissible ghost states are counted and
fall back explicitly. Cell-centred and reconstructed velocities can select
different branches near reversal. One bounded reversal test remains positive
and has no counted fallback, but does not establish general reversal accuracy.
Unrestricted linear or quadratic extrapolation was also tried and rejected:
the former failed and the latter generated errors exceeding 100% with many
fallbacks. Those alternatives are not exposed as supported options.

Enable only in the benchmark with `problem/equilibrium_outflow=true` and
`problem/equilibrium_face=3` for +y (`0,1,2,3` select -x,+x,-y,+y, and `-1`
selects all enabled faces). Two-dimensional use requires `mesh/nghost>=6`:
the WENOZ/FOFC stencil, staggered-field correction and transverse derivative
otherwise truncate the stencil where an internal block edge meets the outlet.
The code rejects an insufficient halo. The original characteristic option
still supports four layers. The pressure-only reference cannot be combined
with the equilibrium option.

## Follow-up measurements (2026-11-18)

The same island at code time 1.4 now gives the following primitive L2 errors,
normalized by the initial numerical perturbation. All equilibrium runs below
use six ghost layers. Analytic columns compare with the exact translated
continuum equilibrium. Numerical references use an extended domain at identical
cell spacing. They are distinct diagnostics, neither a reflection coefficient.

| Method | Grid | Analytic error | Extended numerical-reference error |
| --- | --- | --- | --- |
| Fixed-reference characteristic, corrected magnetic profile | 96² | 8.4025% | 8.4040% |
| Incoming equilibrium gradients | 48² | 3.9624% | 3.9278% |
| Incoming equilibrium gradients | 96² | 2.3028% | 2.3023% |
| Incoming equilibrium gradients | 192² | 1.3660% | Not computed |
| Incoming equilibrium gradients | 384² | 0.6990% | Not computed |

The final refinement has observed order 0.97. At 384², all fields remain finite,
rho_min=0.999956 and p_min=0.998028, maximum active divergence is 3.44e-12,
and globally summed conservation residuals are below 9.9e-13. There are no
counted projection fallbacks or FOFC faces. The four-rank result sums numerical
budgets globally, since individual ranks also exchange transport internally.
Sampling the analytic magnetic field through the same discrete vector potential
changes the finest error only to 0.69894%.
Most of the island has exited by this time: the remaining analytic perturbation
norm is 3.88% of its initial value, so the finest error is about 18% of that
remaining perturbation. The crossing-time comparisons below are also needed.

At 48² the island-crossing errors against extended references are 0.106% at
t=0.6, 2.243% at t=1, 3.928% at t=1.4 and 2.437% at t=3. At t=10 the residual
relative to the uniform background is 0.2734% of the initial perturbation norm.
There is no extended numerical reference at t=10. These finite-duration checks
show that the outgoing island is not retained by this boundary, not that an
arbitrary reconnection exhaust will behave similarly.

Eight normal packets on outward-flowing backgrounds give residuals below 0.1%
at 128 cells. However, a localized moving 45-degree packet gives 1.1503% error
with the equilibrium option versus 0.6780% with the fixed-reference method.
Thus the improvement for force-balanced structures comes with an oblique-wave
trade-off. The new model does not yet meet the goal of absorbing both boundaries.

The algebra suite adds 250 equilibrium-gradient cases across both signs and
zero/nonzero normal fields. The full SERIAL and SERIAL+MPI regressions pass,
including the corrected diagnostic, magnetic ghost profile, positivity, active
and ghost CT constraints, numerical budgets, multiple blocks, restart, forced
FOFC and 1/2/4 ranks for the equilibrium option. With six ghost layers the
smooth single/multiblock, restart and forced-FOFC states are bitwise identical.
Finite eta=nu=1.697056272e-5 also passes positivity, CT and flux budgets for the
equilibrium option. All tests are CPU tests. GPU execution remains unvalidated.

All four outlet directions are stable in a coarse 32² island test, but rotation
accuracy is unresolved. Rotated states differ by up to 9.98e-4 in a primitive
component, versus 8.67e-5 for the fixed-reference method and 2.10e-4 for native
outflow. Initial states agree to round-off, and exact velocity reversal retains
the discrepancy. The new method amplifies this existing orientation dependence.
Independent checks found no sign or cyclic-index error in its local gradient
operator. These tests do not establish rotational invariance of the integrated
method.
For exact +/-x velocity reversal, refinement from 32² to 64² reduces the maximum
difference from 9.98e-4 to 4.43e-4 and the RMS difference from 7.40e-5 to 1.34e-5.
The peaks lie near the outlet rather than the corners. This is encouraging
refinement evidence, but the source of the orientation dependence is unresolved.

Next, test departures from equilibrium and sustained flow reversals against an
extended domain, then test a characteristic upstream reservoir with emergent
inflow. A short reconnection replay should change only the downstream treatment
while retaining upstream supply. The present result supports that development
path but does not establish indefinite steady reconnection.

## Further tests and solver corrections (2026-11-18)

The following controls distinguish bulk numerical errors from an inadequate
boundary model. They do not establish the cause of X-point trapping in the
Trillium reconnection runs, which have not been rerun with these corrections.

### Symmetry defects in the interior solver

Reversed-island integrations in an extended domain develop the same asymmetry
as the short-domain tests on their first step, before a boundary can affect the
island. Three isolated changes resolve most of that error:

1. The 2D corner-electric-field calculation selected one donor when the mass
   flux was exactly zero. It now averages both corrections, as prescribed by
   [Gardiner and Stone (2005), equation 51](https://arxiv.org/pdf/astro-ph/0501557)
   and [Stone et al. (2008), equation 71](https://arxiv.org/pdf/0804.0402).
   Nonzero fluxes retain their original upwind donor. For HLLE the first-step
   extended-domain rotation error falls from 1.81e-4 to 3.33e-16. The analogous
   3D donor selections have not been changed or validated by this 2D test.
2. Ideal HLLD discarded its double-star states whenever normal magnetic pressure
   fell below a fraction of total pressure. At finite normal field this can
   leave unequal left and right transverse fluxes at a stationary contact.
   The code now retains the rotational waves whenever computed B_normal² is
   nonzero. The separate denominator-degeneracy guards remain unchanged.
   An actual-kernel test with rho=p=1, B_normal=.01, opposite B_t=±.002 and
   equal tangential velocity gives an old transverse-momentum flux jump of
   4e-5 as normal velocity crosses zero. The corrected stationary flux is
   approximately 1.7e-20, consistent with its analytic zero value.
3. The subsonic HLLD density flux now uses the algebraically identical
   `rho_star * S_contact`. Subtracting two large flux terms could previously
   leave a spurious sign at an exactly stationary contact, which selected a
   one-sided CT donor. Supersonic fluxes and all other flux components retain
   their existing formulas. No tolerance-based zeroing is introduced.

Together, the 32²/64² island rotation differences at t=1 decrease from
9.98e-4/4.43e-4 to 1.22e-9/4.25e-9. The 64² extended reference improves from
3.17e-4 to 8.26e-11. Removing this directional bias changes the candidate's
boundary error only slightly, so improved symmetry is not evidence of improved
absorption. The new kernel regression covers 1,215 mirrored state pairs,
large thermodynamic scale changes, weak/zero normal fields and stationary
contact flux identities. The original kernel fails 494 checks and the version
with only the weak-field correction fails 152. Both HLLD changes are required.
The corrected core passes all seven existing 3D WENOZ/HLLD/RK3 linear-wave
accuracy and 16-to-32 convergence thresholds. Brio-Wu runs at 512, 1024 and
2048 cells, plus weak/zero-normal-field controls, remain positive and conserve
to below 5.8e-14 in the checked integral balances. Successive density and
pressure L1 differences decrease under refinement. Full SERIAL and 1/2/4-rank
MPI boundary regressions, restart, FOFC, CT and numerical budgets also pass.
The added first-step HLLE rotation regression fails on the original code and
passes after the CT correction. These checks are CPU only.

### Evolving islands and reservoir supply

`problem/island_pressure_fraction` multiplies only the initial island pressure
perturbation, with default 1. A value of .5 releases an unforced, unbalanced
island. Positivity is checked against its analytic pressure minimum. On the
pre-symmetry-fix benchmark, a 96² evolving island gives equilibrium-boundary
errors of .522%, 1.095% and 2.233% at t=.6, 1 and 1.4, versus fixed-reference
.675%, 13.411% and 8.260%. These are matched extended-domain comparisons
normalized by the initial primitive perturbation. Core compression reaches
about 8%, but the island partly relaxes before reaching the outlet. The early
error barely improves with refinement. This is supportive evidence for island
exit, not general transparency during arbitrary deformation.

`problem/pressure_pulse=true` instead changes only initial pressure by a Gaussian
perturbation, leaving rho, velocity and B uniform. It cannot be combined with
the island fixture. A beta=1 pressure deficit `delta_p=-.5 exp[-(x/.12)²]`
draws plasma into the unit interval from a resting characteristic reservoir.
At 128 cells and t=.25, boundary-adjacent velocities are approximately
±.108 directed inward, without prescribed inflow speed. The mass rises to
1.009303 versus 1.009211 in the larger-domain reference. Its normalized
primitive error is .408%. This is transient replenishment, not a demonstration
of sustained supply in reconnection. Default island and eigenpacket fixtures
remain bitwise unchanged by the two new initialization options.

### Strong pulses rule out the current gradient-only exhaust

A finite fast packet with amplitude -.4 on an outward mean velocity .1 drives
the outlet temporarily into backflow. After it exits, the equilibrium option
retains an incoming fast-mode offset. Fresh runs with the corrected core and
matched extended-domain references give:

| Cells per unit length | Equilibrium-gradient error | Fixed-reference error |
| --- | --- | --- |
| 128 | 13.4072% | 3.2410% |
| 256 | 4.4335% | 3.6635% |
| 512 | 12.4348% | Not measured |
| 1024 | 10.5611% | Not measured |

These primitive L2 errors at t=.8 use the initial perturbation norm. Positivity,
divB, numerical budgets and fallback counters all pass despite the poor accuracy.
Resolution does not reliably remove the offset.

RK-stage instrumentation finds real disagreements between the cell and
reconstructed-face flow signs. A variant that synchronizes those decisions
slightly worsens the errors and is rejected. Delaying gradient activation until
after the sharp pulse reduces the 128-cell error to about 3.25%, but that
externally scheduled switch is only a diagnostic control. A separate mean-flow
.6 test never reverses, has no stage sign disagreement, and still retains an
offset. Thus backflow is not required: incoming-gradient conditions do not
control the accumulated incoming amplitude after a strong disturbance.

No flow-sign synchronization, scheduled activation, pressure clamp or relaxation
parameter has been added as an absorbing-boundary fix. Keep the equilibrium
option experimental. The next boundary model needs a declared exterior mean
and a tested way to control incoming amplitudes while preserving the force
balance of outgoing structures. Any relaxation or exterior buffer must be a
separate matched control. The independent solver corrections can be tested
with the simple restored-upstream setup without adopting this failed exhaust
model. The subsequent reconnection controls are described below.

## Reconnection failure and ghost consistency repair

The corrected solver with the original mode-4 boundary develops an off-sheet
current stripe at the upper exhaust around `2.5–3 t_A`, followed by strong inflow
from the lower exhaust around `5.5 t_A`. Active-cell CT divergence remains near
roundoff and gas pressure remains positive. Neither check establishes boundary
accuracy. The run was stopped near `6.48 t_A` with its outputs preserved.

A matched full-resolution four-way comparison at `3 t_A` gives the following
native maximum `|Jz|` in `0.6 < x < 1.3`, `5.5 < y < 6`:

| CT zero-donor average | HLLD corrections | Maximum `|Jz|` |
|---|---|---:|
| off | off | 0.000697 |
| on | off | 0.000668 |
| off | on | 0.000681 |
| on | on | 2.808962 |

This establishes sensitivity to their combination with the existing boundaries,
not an incorrect formula in either component. Exact-state probes of eight
native blocks at cycle 200 find no CT–HLLD corner-EMF interaction. In the central
sheet the weak-normal-field correction instead removes the previously identified
symmetry defect. Do not reinstate an arbitrary weak-field cutoff on this evidence.

Two independent ghost-state defects have been corrected:

* Reservoir modes 2, 3 and 4 now assemble ghost energy using the actual staggered
  field after all boundary field writes. The physical normal face remains
  CT-evolved, so its first ghost-cell average can differ from the analytic Harris
  field. Using analytic magnetic energy there imposed the wrong gas pressure.
* `problem/consistent_exhaust=true` enables a mode-4-only downstream repair for
  uniform 2D Newtonian ideal MHD with native outflow or diode x2 flags. It retains
  native density, momenta and tangential fields, continues normal ghost faces
  from the unchanged physical face to satisfy discrete zero divergence, and
  rebuilds energy from interior gas pressure and actual ghost kinetic/magnetic
  energy. A final reservoir energy pass handles shared corners. The default is
  `false`. Upstream magnetic continuation is unchanged.

Nine local regression groups cover nonzero evolved normal fields, corners,
affine divergence-free fields, inward flow, diode energy and unsupported inputs.
Active states and physical faces are unchanged by the fill. Disabled integration
matches the reservoir-only code bitwise; enabled continuous and restarted runs
also match bitwise. Independent outgoing packet/island and reversed backflow
tests improve with the repair but retain nonconvergent exit error. Incoming
information is still copied by native outflow: these checks do not establish a
nonreflecting exhaust or prevention of the reconnection failure.

Fresh full-resolution controls retain all solver corrections and reach
`6.5 t_A`, beyond the original failure onset. Both pass their 200-cycle startup
gate and final native-field checks. The reservoir pressure fix alone still
develops the upper stripe: its peak in the comparison box is `11.7017` at
`3 t_A`. Adding the downstream consistency repair reduces this to `5.687e-5`.
The full-domain movie through `6.4 t_A` retains a narrow sheet and compact
islands without the original broad jet entering the lower boundary.

At `6.4 t_A`, the lower active-row `rho*vy` proxy has net outward transport
`+0.1068`, compared with `-4.996` in the failed run. This is a cell-centred
diagnostic, not the Riemann mass flux. Local backflow remains, reaching
`0.155 v_A`, and upstream-edge currents require continued inspection. In the
actual `6.5 t_A` checkpoints, the maximum relative downstream ghost-pressure
error falls from `8.2%` to `5.53e-16`; normalized ghost divergence falls from
`0.0959` to `7.85e-17`. The repaired run's active-cell divergence remains at
roundoff, `max(|divB|)*dx/B0 = 1.895e-13`.

The continuation was stopped near `10.79 t_A` after inspecting its `10 t_A`
output. The original lower jet remains absent, but the upper active row now has
incoming transport proxy `2.5288` and outgoing `0.00413`, with maximum inward
speed `0.623 v_A`. Inflow faster than `0.1 v_A` spans `4.95` of the domain's
12-unit width. Upstream-edge current maxima rise from about `2.6` at `6.5 t_A`
to `37–40` at `10 t_A`, concentrated in the first active x cells. The intended
outflow state has not been established, despite finite positive fields.

The movie shows a large island growing inside the domain and approaching the
upper boundary. Strong incoming flow develops inside the domain before reaching
the top row, so these observations do not establish a boundary-launched wave or
prove that island growth itself is numerical. All outputs and the complete
`10 t_A` checkpoint are retained for diagnosis. No `20 t_A` or steady-state
validation is claimed.

A saved-state audit identifies a remaining upstream ghost inconsistency: the
physical normal `Bx` is CT-evolved while exterior `Bx` faces are zero. Its maximum
normalized ghost divergence is `0.008859` at `6.5 t_A`. Reservoir ghost pressure
already equals its prescribed value to roundoff. The next controlled correction
continues upstream normal faces consistently with the prescribed tangential
field, before the downstream repair and final energy rebuild. It is selected by
`problem/consistent_upstream=true`, defaults to `false`, and requires
`consistent_exhaust=true` with native outflow/diode x1 flags. The inherited
scope remains uniform 2D Newtonian ideal MHD in mode 4. The prescribed `By(x)`
has no y variation, so normal `Bx` is constant across each upstream ghost
column. The shared corners retain their analytic tangential field.

All 15 local boundary regression groups pass. Disabled behavior matches the
previous executable bitwise, as do enabled continuous and restarted evolutions.
Short outflow/diode evolutions remain positive with ghost divergence at
roundoff. The upstream reservoir targets, active cells, physical normal faces
and native exhaust velocities remain unchanged by this additional fill. Its
fresh full-resolution test nevertheless fails by `6.5 t_A`: incoming jets reach
`1.32 v_A` at the lower outlet and `1.47 v_A` at the upper outlet. Their net
outward active-row transport proxies are `-2.934` and `-2.074`, respectively.
The original early stripe remains absent at `3 t_A`.

The actual `5 t_A` checkpoint verifies both ghost repairs across all boundary
blocks and corners: upstream ghost divergence is zero, downstream normalized
ghost divergence is at most `7.85e-17`, and ghost-pressure errors are at roundoff.
The full checkpoint and `6.5 t_A` fields remain finite and positive. These
consistency checks therefore do not establish a physically acceptable outlet.
The run was stopped and its outputs preserved.

The strong lower jet appears first near the outlet at `5.8 t_A`, followed by
inward propagation in the sampled rows. The upper jet grows strongly over
`6.1–6.3 t_A`. Weaker interior backflow exists earlier, so these samples do not
identify the initial trigger or prove reflection. A fresh control uses
the same executable and both repairs, changing only the two native x2 flags
from outflow to diode. This tests the effect of copying incoming ghost momentum.
Diode clipping alone neither guarantees outward Riemann mass flux nor provides
an absorbing boundary.

The diode control suppresses the broad incoming jets through `6.5 t_A`, but
does not solve the later boundary attachment. At `10 t_A`, a one-sided upward
exhaust spans the box with its narrow throat at the lower boundary. The lower
first active row still has positive net outward transport, while rows 0.5, 1
and 3 units inside it have negative net outward proxies of `-0.135`, `-0.460`
and `-1.808`. The diode clips ghost momentum, and outward transport in the first
active row does not certify the interior flow. The run was stopped and its
checkpoint retained.

Upstream native current maxima reach `75.8`, concentrated in the first x cells.
In the 2-by-2 mean map, the complete first upstream columns have `|Jz|>5`, while
the pressure in the upstream strips lies between `0.49` and `0.76`, compared
with reservoir pressure 1. These observations motivate testing how the
reservoir admits incoming characteristics and releases outgoing disturbances.
They do not establish that the upstream treatment causes the downstream
attachment. Interior X points disappear from the saved lists after `8.7 t_A`,
but the detector excludes exact physical-boundary and degenerate nulls.
Disappearance alone does not establish reconnection shutdown or locate a
boundary X point.

The experimental `problem/characteristic_upstream=true` option replaces the
final x1 ghost prescription with the existing fixed-reference characteristic
reservoir. It defaults to false and requires mode 4, both consistency options,
`t_switch=0`, positive finite sheet thickness, and native outflow x1 flags.
The reference is `rho=p0^(1/gamma)`, `p=p0`, zero velocity, `By=-B0/+B0` and
`Bz=bg`. These tangential-field values assume asymptotic upstream boundaries,
as in the campaign's `x=+/-6`, `a0=0.05` setup. The physical normal `Bx` remains
CT-evolved. Zero reference velocity does not prescribe zero boundary velocity.

Characteristic filling runs after the current-sheet callback and owns the
final upstream strips and shared corners. Its projected pressure and actual
staggered field determine ghost energy. No subsequent Harris reset is applied.
The downstream prescription is retained, and neither the experimental
equilibrium-gradient exhaust nor a sponge is enabled. Local restart, mixed
corner, forced-FOFC and finite-diffusion checks pass. Four-block evolutions on
1, 2 and 4 MPI ranks have bitwise-identical native fields and clocks. These
implementation checks and the transient pressure-deficit benchmark do not
validate the failed reconnection case. A fresh full-resolution control held
the diode exhausts fixed and changed only this upstream option. It improved
the outlet flow through `6.5 t_A`, but again developed a lower-boundary throat
and a large upward exhaust by `10 t_A`. Inward velocities 0.25, 0.5 and 1 unit
inside the lower face reached `0.798`, `0.808` and `0.823 v_A`, despite positive
net outward transport in the first active row. The run was stopped.

The actual `5 t_A` checkpoint matches an independent primitive-Jacobian
projection throughout the upstream ghosts and corners to roundoff. The full
`10 t_A` checkpoint remains positive with normalized native divergence
`5.12e-13`. Neither check establishes a successful physical boundary. Mass and
total energy increased by 5.22% and 34.80% from their initial values, so restoring
supply did not prevent attachment with diode exhausts. This result motivated
a matched native-outflow control before adding another boundary model.

## Reconnection baseline through 20 t_A

The fresh `22_characteristic_upstream_outflow` control changes only the two x2
flags from diode to outflow relative to run19. It retains the characteristic
upstream reservoir, both ghost consistency repairs, the same executable and
initial perturbation, `3072^2` cells, `S=10^6`, WENOZ/HLLD/RK3 and FOFC.
It reaches exactly `20 t_A` with 201 saved states. All five native checkpoints
remain finite and positive, with maximum `|div B| dx/B0 = 3.95e-13`.
All 2304 ranks report zero characteristic projection fallbacks.

The movie, native velocity profiles and complete X/O coordinate lists support
this combination as the next campaign baseline. Narrow exhausts remain directed
outward, structures leave the domain, and the earlier sustained boundary throat
and inward jet do not develop. An interior X point is detected at every saved
output from `0.1` to `20 t_A`. At the endpoint, three X points lie between
`y=-2.179` and `-0.582`, at least 3.821 units from either exhaust boundary.
These lists contain all detected points without persistent identities. Exact
boundary and degenerate nulls remain excluded, so the velocity and movie checks
are necessary alongside the coordinates.

The existing `harris_beta1_upstream.athinput` now selects these three options
explicitly. Its effective parameters match run22 exactly. The C++ defaults
remain disabled, and the downstream treatment is ordinary outflow with
consistent ghost fields. Weak return flow and currents outside the central
sheet remain. Reflection amplitudes, indefinite steadiness and current-sheet
resolution convergence remain unvalidated by this finite-duration test.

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
   remain unchanged as controls.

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
