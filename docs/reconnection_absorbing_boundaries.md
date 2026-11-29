# Replenished reconnection boundaries

The production setup restores the upstream plasma and uses a convected-equilibrium
characteristic boundary-flux treatment at both exhausts. The objective is small
returning transport and disturbances relative to the exhaust. The method does not
guarantee zero reflection or indefinite steady reconnection.

## Upstream: x boundaries

`problem/characteristic_upstream=true`, `consistent_upstream=true`,
`consistent_exhaust=true`, `bc_mode=4`, and `t_switch=0` select the working setup.
Incoming characteristics use the initial reservoir: density `p0^(1/gamma)`, pressure
`p0`, reconnecting field `By=±b0`, and guide field `Bz=bg`. Outgoing and stationary
components use the interior. The reference velocity is not a prescribed boundary inflow.
In the moving window its y component is `lab_vy - frame_velocity`.

The consistent ghost continuation retains the evolved normal magnetic face and
reconstructs total energy using the prescribed pressure and continued field. The final
characteristic ghost update follows that continuation. Constrained transport continues
to evolve the physical normal magnetic faces.

## Downstream: y boundaries

Keep the mesh flags `ix2_bc=outflow` and `ox2_bc=outflow`, and enable
`problem/characteristic_flux_exhaust=true`. The implementation is
`src/mhd/reconnection_common_flux.hpp`; its task hooks are in `mhd_tasks.cpp`.

For outward material, outgoing normal characteristic gradients are retained. Incoming
gradients use a convected equilibrium that includes transverse force balance. The
resulting ideal flux and paired face electric fields replace the boundary values after
the Riemann solver. Physical diffusion, FOFC, the native corner electric-field
calculation, and constrained transport follow as usual. Nonoutgoing material or a failed
projection retains the native flux and is counted. This fallback permits inflow; it is
not a diode.

The transverse force is differenced as the combined quantity `p + (By*By + Bz*Bz)/2`,
avoiding a discrete product-rule mismatch that disturbed the quiet sheet after frame
changes. The same boundary treatment is used in the laboratory and moving frames. See
[moving-frame handling](reconnection_moving_frame.md).

The supported configuration is uniform 2D Newtonian ideal-EOS MHD, RK3, no passive
scalars, at least four ghost cells, native y-outflow flags, and no additional
y-characteristic ghost treatment. Runtime checks reject unsupported combinations.

## Accepted-flux diagnostics

`characteristic_flux_audit=true` enables the recorder on the native control without
changing its evolution. Enabling the boundary treatment also runs this recorder.
`characteristic_flux_report_interval` defaults to 1000 cycles.

`cbc_flux.rank*.txt` records cumulative mass and total-energy entry and exit at both
exhausts, over the full face and the central `|x|<0.5` region. It uses the accepted
fluxes after diffusion and FOFC, with RK3 weights 1/6, 1/6, and 2/3. Sum physical-owner
files. Totals reset on restart: combine segment increments, not overlapping cumulative
values. These transport ratios are not wave-reflection coefficients.

## Validation and limits

`test_reconnection_common_flux.py` checks disabled versus audit-only evolution, restart
equivalence, transport additivity, and optional reference-binary parity.
`test_reconnection_boundaries.py` checks ghost treatment and event-log scheduling. The
frame boundary and acceleration tests check quiet-sheet evolution under fixed and
changing boosts. Keep these tests even though their verification initial conditions are
not production runs.

The earlier fixed-window comparison over 15–20 Alfvén crossing times reduced the
saved-state whole-exit mass-return ratio from 11.17% to 4.52%. Historical island exit
tests improved, but an oblique-wave test worsened. These are case-specific results, not
universal transparency claims. The production-spacing quiet-sheet matrix and the
nonlinear campaign provide complementary checks; short tests do not establish indefinite
stationarity.

## Cleanup scope (2026-11-29)

The production-source comparison preceded cleanup. The inactive spatial viscosity
buffer, alternative exhaust layer, per-stage boundary tracing, and four-point probe-only
history mode were removed. Constant physical viscosity, the original boundary treatment,
accepted-flux diagnostics, reconnection histories, and frame handling are retained. No
production runs or boundary parameters were changed by cleanup. The pre-cleanup source
and development notes were preserved separately before editing. Historical failed
experiments are not part of this setup guide.
