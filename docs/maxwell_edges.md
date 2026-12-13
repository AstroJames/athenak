# Maxwell edges for cell-centred electric fields

`<mhd>/resistive_edge=maxwell` selects an opt-in Maxwell-wave edge electric
field for uniform-grid resistive SRMHD. The default remains `gs07` for controlled
comparisons. The published IMEX tableau, cell-centred LLF fluxes, wave-speed
bound, resistivity, viscosity, forcing and cooling are unchanged.

## Construction

For cyclic components `(c,q,r)`, the edge value is

```
E_c = (E_qface,Lr + E_qface,Rr + E_rface,Lq + E_rface,Rq)/4
      + (B_r,Rq - B_r,Lq)/2 - (B_q,Rr - B_q,Lr)/2.
```

Each face electric input is the undamped mean of reconstructed primitive
electric fields. The magnetic inputs are the evolved native face-normal fields,
reconstructed in the transverse direction to the common edge. Each Maxwell
jump enters once at the existing unit signal speed. The normal and transverse
reconstructions use the existing DC, PLM, or WENO-Z scalar functions.

For x-dependent `(B_y,E_z)`, both off-diagonal entries of the Maxwell flux
matrix are -1. Its LLF electric field is `mean(E_z)+jump(B_y)/2`. The edge
expression reduces to this field in one dimension; cyclic permutations give the
other signs. The existing one-dimensional face-to-edge path is retained.
In two dimensions only E3 requires the corner construction; E1 and E2 retain
their native face values on both degenerate z planes.

This is the Maxwell-specific CT construction discussed in section 3.7 of
[Mignone et al. (2024)](https://arxiv.org/html/2407.08519v1#S3.SS7), implemented
with AthenaK's existing finite-volume reconstruction. It is not their complete
fourth-order finite-volume algorithm. In particular, ordinary face-to-cell
averaging limits the tested full spatial method to approximately second order.

## Fallback and task order

Dedicated kernels reconstruct only the auxiliary electric face means from the
stage primitives. The ordinary face-flux loops and their ranges remain unchanged.
The stage's first-order-correction flags are retained until the edge task. An
edge incident on any flagged cell uses the complete donor-cell Maxwell formula:
the four-cell electric mean and donor jumps of the native magnetic faces.
Forced fallback therefore reproduces donor-cell edges term by term.

For multidimensional Maxwell runs with FOFC and viscosity, viscous fluxes cover
the same one-cell prediction halo as the ordinary fluxes. The ghost predictor
then includes the viscous contributions used by neighbouring owner cells. The
active-face formulas and the default GS07 and one-dimensional ranges are
unchanged. The existing approximate FOFC magnetic predictor is retained; this
port does not establish a positivity theorem.

The edge field passes through the existing shared-edge exchange before CT.
Consequently every adjacent face uses the same edge field and the discrete
divergence of its curl cancels. Conserved total energy remains governed by the
existing conservative flux and source updates. The native face magnetic norm
is a diagnostic, not a substitute for that conserved energy.

## Scope and verification

Supported: Cartesian uniform 1D/2D/3D, independently evolved cell E, relativistic
LLF, DC/PLM/WENO-Z, viscosity, forcing/cooling, MPI, and restart. Multidimensional
runs currently require at least four ghost cells. AMR/SMR, electric-CT, additional
EM sources and legacy GS07-specific operator/LLF attribution are rejected.

Run the focused independent regression with an existing executable:

```
python tst/scripts/srmhd/rsrmhd_maxwell_edge_validation.py \
  --binary build/src/athena --output /path/to/new/results --mpi
```

Supply `--baseline /path/to/prechange/athena` to verify ideal solutions remain
bitwise unchanged. The test also runs through AthenaK's regression runner.
It checks the independent native-field Maxwell symbol and original ARS443
tableau, stationary Ohmic stiffness, null-mode damping, flow independence,
block/rank decomposition, donor fallback, naturally activated viscous fallback,
and coupled energy/restart accounting. It deliberately fails on the old edge
implementation. These tests do not establish dynamo saturation or stability
for arbitrary nonlinear states.

## Symmetric GS interpolation with native Maxwell jumps

Set `<mhd>/resistive_edge=gs_c` to use a symmetric Gardiner–Stone (GS)
transverse correction on the same uniform-grid cell-electric path. This
experimental variant uses equal weights for both transverse slope candidates
on each side. It does not select them by the sign of the mass flux. If U is
the undamped electric mean on an incident face, the four GS corrections and
face average reduce to

```
E_c = sum(four incident U)/2 - sum(four adjacent cell E_c)/4
      + (B_r,Rq - B_r,Lq)/2 - (B_q,Rr - B_q,Lr)/2.
```

Here each face and each cell enters two candidate differences. Averaging the
two choices gives one copy of each face and one negative copy of each cell
in the summed corrections. The magnetic terms enter only through the native
jumps above. In a plane-parallel state the redundant transverse means cancel
the cell term. The ordinary LLF face field remains. With donor reconstruction
the electric part is the four-cell mean, also used for forced fallback.

The shared restrictions, first-order mask, edge exchange and CT update above
apply to both native-jump variants. The default remains `gs07`. Pass
`--edge gs_c` to the validation script for the symmetric variant, including
an independent diagonal WENO-Z wave calculation that distinguishes this
interpolation from `maxwell`.
