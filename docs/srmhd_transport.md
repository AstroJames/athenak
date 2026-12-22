# Selecting Ohmic resistivity and causal shear in SRMHD

Use the two switches in `<mhd>` independently. For dynamic runs use
`<coord>/special_rel=true`, `eos=ideal` and `rsolver=llf`. The table lists
the cell-centred layout. All four systems evolve the magnetic field on faces.

| Model | `resistive_rel` | `relativistic_viscosity` | Cell variables | Example integrator |
|---|---|---|---|---|
| Ideal | false | false | 5 | `rk3` |
| Resistive | true | false | 5 + 3 electric | `imex3_ars443` |
| Viscous, ideal conductor | false | true | 5 + 6 shear | `imex3_ars443` |
| Visco-resistive | true | true | 5 + 3 electric + 6 shear | `imex3_ars443` |

Start with [the small periodic driven box](../inputs/tests/srmhd_ideal_viscous.athinput).
The command below runs 500 steps with causal viscosity and ideal induction.
Use a fresh output directory for each model.

~~~sh
/path/to/athena -i /path/to/inputs/tests/srmhd_ideal_viscous.athinput
~~~

For a visco-resistive comparison, append
`mhd/resistive_rel=true mhd/resistivity=2.5819888974716114e-5 mhd/resistive_edge=gs_c`.
Use `mhd/resistive_edge=maxwell` for the alternative edge interpolation.
Both [edge methods](maxwell_edges.md) require cell-centred electric fields.
For a resistive-only comparison append those options and
`mhd/relativistic_viscosity=false`. For the ideal control use
`mhd/relativistic_viscosity=false time/integrator=rk3` on the original example.
Compare histories at common physical times. The ideal solver uses the fast
magnetosonic bound, so its step count can differ. A shared random seed alone
does not guarantee identical forcing at a fixed physical time. Each model
requires its own initial conditions or matching restart layout.

For driven and antenna boxes, the Ohmic history integrates the comoving
electric invariant divided by the local resistivity at the accepted state.
The box-frame electromagnetic work uses the current dotted with the electric
field and can differ from this integral. Set `write_final_profile=false`
in `<problem>` for `rsrmhd_decaying_turbulence` to skip the final per-cell
text profile while retaining the safety diagnostics and requested state dumps.

## Viscous ideal conductors

Set `resistivity=0` or omit it. The fluid always satisfies
\( \mathbf{E}=-\mathbf{v}\times\mathbf{B} \). In particular, the coupled
primitive recovery evaluates this relation at every trial velocity and
subtracts the electromagnetic and shear contributions from the same total
energy and momentum. Only the six spatial components of \(D\pi^{ij}\) have
implicit source histories. There is no Ampère update or Ohmic heating.
The induction step uses the existing ideal SRMHD face fluxes and GS corners.
The [Maxwell and GS C options](maxwell_edges.md), electric CT and Ohmic
stage diagnostics require independently evolved electric fields.

For the shear source, the ideal Lorentz force still matters. With \(c=1\),
Faraday's law gives
\[
\mathbf J = \nabla\times\mathbf B - \partial_t\mathbf E
= \nabla\times\mathbf B + (\partial_t\mathbf v)\times\mathbf B
  - \mathbf v\times(\nabla\times\mathbf E).
\]
Writing \(q=\nabla\cdot\mathbf E\), the spatial force is
\((\mathbf J-q\mathbf v)\times\mathbf B\). Its time component is the
velocity dotted into the spatial force. Thus the force does no comoving
work. The displacement current depends linearly on the trial acceleration
through \(\partial_t\mathbf v\). It supplies the magnetic contribution to
inertia in the existing three-component acceleration solve. Adding the
force to the conserved momentum again would double count it.

The causal shear flux already uses the light-speed bound. The viscous ideal
solver uses the same bound for the entire LLF flux and timestep to cover
the extra shear waves. This can change numerical damping relative to
ordinary ideal SRMHD even at small viscosity. The linear causality check
and restrictions on mesh refinement, passive scalars, and forcing still
apply. Use mechanical forcing for driven turbulence. The example is a
short exercise of the solver and has insufficient resolution for inferring
dynamo saturation.

## Verification

Run the double-precision regression from the repository root, with a new
output directory. Omit `--mpi` for a serial build.

~~~sh
python3 tst/scripts/srmhd/srmhd_ideal_viscous.py --binary build/src/athena --output /tmp/viscous-check --mpi
~~~

The wave test evolves a Fourier mode of the linearized equations, including
a background moving at \(0.4c\). It checks velocity, magnetic field and
stress against the independently transformed linear system. The centered
spatial shear gradients give second-order convergence in this experiment.
The other tests check homogeneous stiff decay, the four state layouts,
total energy and momentum with driving and cooling, the ideal electric
field, first-order fallback and restart across MPI decompositions.
