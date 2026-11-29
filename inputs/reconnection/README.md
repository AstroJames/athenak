# Reconnection boundary controls

For current campaign inputs and build/launch/restart instructions, see
[production/README.md](production/README.md). The files below are historical
comparison fixtures.

Use `harris_beta1_upstream.athinput` for the native downstream-outflow control.
`harris_beta1_common_flux.athinput` selects the characteristic exhaust tested on
Trillium through `20 t_A` in a fixed window. Both restore the upstream from the initial
state. `harris_beta1_outflow.athinput` retains the historical case with restoration
disabled. Start each comparison fresh.

The domain is `[-6,6]^2`, with upstream boundaries in x1 and exhausts in x2. The
restored inputs use `characteristic_upstream=true`, `consistent_upstream=true` and
`consistent_exhaust=true`, with `t_switch=0` and `bc_mode=4`. Incoming x1
characteristics use the analytical reservoir (`rho=p=1`, `By=±B0`, `Bz=0`, reference
velocity zero). Outgoing and stationary components come from the interior. The reference
velocity does not prescribe the actual boundary inflow. The physical normal magnetic
faces remain evolved by constrained transport. Consistent ghost continuation retains the
evolved normal field and reconstructs total energy from the prescribed pressure and
continued magnetic field.

In the native control, x2 uses ordinary outflow and permits backflow. The common-flux
input keeps those ghost flags and enables `problem/characteristic_flux_exhaust=true`.
For outward material, incoming normal gradients retain the transverse force balance of a
translating structure and set a corrected ideal boundary flux. Outgoing gradients are
retained. Nonoutgoing material or invalid projections retain native flux and are
counted. Physical diffusion, FOFC, corner electric fields and CT follow unchanged.

The moving-window input `harris_beta1_xframe.athinput` retains this original boundary
treatment with corrected transverse force differencing: compute `p + (By*By + Bz*Bz)/2`
before taking its x difference. The continuum boundary condition, outgoing-mode
selection, flux construction, upstream replenishment, diffusion, FOFC and CT remain
unchanged. Production-spacing quiet and frame- reversal checks are described in
`docs/reconnection_moving_frame.md`. The accepted campaign uses this method in both
laboratory and moving frames; finite runs do not establish indefinite steady
reconnection.

The downstream flux option defaults to false. It requires uniform 2D Newtonian ideal-EOS
MHD, RK3, no passive scalars, at least four ghosts, native x2 outflow, and no x2
characteristic ghost boundary. `characteristic_flux_audit=true` also enables
accepted-flux diagnostics on the native control without changing its evolution.
`characteristic_flux_report_interval` defaults to 1000 cycles.

`cbc_flux.rank*.txt` records cumulative mass and total-energy entry/exit at both
exhausts, over their full width and over `|x|<0.5`. Totals use accepted RK3 fluxes after
diffusion and FOFC. Sum physical-owner files. Each restart segment resets the totals, so
combine segment increments rather than treating them as one continuous cumulative
series.

The supplied baseline templates retain full-box `S=10^6`, `Pm=1`, WENOZ/HLLD/RK3, FOFC,
and a 3072² mesh. The endpoint is `20 t_A`, where `t_A=12/B0=8.4852813884771408`. State,
current density, history and X/O lists are saved every `0.1 t_A`, giving about 201 movie
frames. Native restarts are saved every `5 t_A`. These are historical comparison
fixtures, not exact copies of every production input. The newer campaign uses 128²
blocks, outputs every `0.02 t_A` (1001 frames), and restarts every `1 t_A`; its revised
frame settings are documented in [the frame
guide](../../docs/reconnection_moving_frame.md). Use the archived run input to reproduce
a specific simulation.

Numerical and boundary validation comes first. Inspect sheet morphology, boundary
contact, backflow and positivity before interpreting reconnection statistics. A smooth
sheet or a missing interior null does not establish that reconnection has stopped.

Over `15–20 t_A`, the matched saved-state whole-exit mass-return ratio falls from 11.17%
for native outflow to 4.52%, while central outgoing mass increases 2.44%. The strongest
X point remains interior. Normal-wave and magnetic-island exit tests improve, but one
oblique-wave test worsens and the method does not exactly preserve a quiet resistive
Harris sheet. These are limits of the tested method, not evidence for universal
transparency or indefinite stationarity. See the [boundary
results](../../docs/reconnection_absorbing_boundaries.md) for diagnostics and validation
limits.
