# Reconnection boundary controls

Use `harris_beta1_upstream.athinput` for new runs. Upstream restoration is enabled
from the initial state and held fixed while the downstream boundary is varied.
`harris_beta1_outflow.athinput` remains the historical control with restoration
disabled. Start the restored-upstream baseline fresh, rather than switching the
reservoir on in an evolved all-outflow checkpoint.

The domain is `[-6,6]^2`, with upstream boundaries in x1 and exhausts in x2.
At every boundary update, `problem/t_switch=0` and `problem/bc_mode=4` restore
the x1 ghost cells to the analytical Harris reservoir: equilibrium density and
pressure, `By=B0*tanh(x/a0)`, `Bz=Bg`, and zero velocity. At the production
boundaries these give `rho=p=1`, `By=±B0`, and `Bg=0`. This is a fixed exterior
reservoir, not a prescribed inflow rate or a source throughout the active domain.
Only ghost magnetic faces are reset. The physical normal face remains evolved
by constrained transport. Corner ghosts take the upstream reservoir values.

Mode 4 leaves x2 to the native boundary implementation. The initial case uses
ordinary outflow. The next control changes only `mesh/ix2_bc=diode` and
`mesh/ox2_bc=diode`, retaining the same upstream mode. Native diode clips inward
normal momentum while copying total energy. Legacy mode 3 also subtracts the
removed kinetic energy, so it must not be substituted for mode 4 in this comparison.
A diode tests backflow and does not guarantee wave absorption or prevent trapping.

All new cases retain full-box `S=10^6`, `Pm=1`, WENOZ/HLLD/RK3, FOFC, and a
3072² mesh. The endpoint is `20 t_A`, where `t_A=12/B0=8.4852813884771408`.
State, current density, history and X/O lists are saved every `0.1 t_A`, giving
about 201 movie frames. Native restarts are saved every `5 t_A`.

Numerical and boundary validation comes first. Inspect sheet morphology,
boundary contact, backflow and positivity before interpreting reconnection
statistics. A smooth sheet or a missing interior null does not establish that
reconnection has stopped.

The next development step targets absorption on both upstream and downstream
boundaries while retaining upstream replenishment. See the
[absorbing-boundary plan](../../docs/reconnection_absorbing_boundaries.md).
The current input remains the fixed-reservoir control until the new method passes
wave-transmission and magnetic-island exit tests.
