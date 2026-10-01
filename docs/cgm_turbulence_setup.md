# CGM Turbulence Setup

This note documents the stratified CGM turbulence setup developed in
`src/pgen/turb_cgm.cpp` and the canonical 32 x 32 x 64 input files
`inputs/turbulence/cgm_turbulence_hydro.input` and
`inputs/turbulence/cgm_turbulence_mhd.input`.

The setup is Wibking-inspired, not an exact reproduction of Wibking, Voit &
O'Shea (2024), "Precipitation possible: turbulence-driven thermal instability
with constrained entropy profiles", [arXiv:2410.03886](https://arxiv.org/abs/2410.03886).
It uses their basic stratified CGM atmosphere and entropy-profile-maintenance
philosophy, but it is implemented inside AthenaK with the local Fourier
turbulence driver, spatially windowed forcing, and a simplified baseline
energy-control model. Some of the energy-balance experiments were also
motivated by Mohapatra, Federrath & Sharma (2022), "Multiphase turbulence in
galactic halos: effect of the driving", [arXiv:2206.03602](https://arxiv.org/abs/2206.03602),
but the current cleaned baseline is simpler than the intermediate
global-balance variants.

## Current Baseline

The current default model has three active pieces:

1. A hydrostatic, isothermal, stratified CGM atmosphere in a fixed external
   vertical gravitational field.
2. Disk-confined Fourier turbulence driving, currently with the central engine
   component turned off and an ISM/background component active.
3. Thermal source terms split by role:
   - the atmosphere has radiative cooling plus a plane-averaged thermostat that
     balances the first-moment vertical cooling profile;
   - the disk has no radiative cooling and no explicit thermostat heating;
   - the disk does have an explicit thermal sink that offsets the measured
     turbulent work injected by the Fourier driver.

This baseline was selected because it gave the best long-time profile behavior
among the tested models: the atmospheric entropy profile stayed close to the
initial Wibking-like profile, the disk did not catastrophically condense, and
the global first-moment energy accounting stayed transparent.

## Iterative FOFC example

For an opt-in iterative Newtonian MHD correction example, use
[`cgm_turbulence_mhd_iterative_fofc.input`](../inputs/turbulence/cgm_turbulence_mhd_iterative_fofc.input).
It enables eight FOFC passes and CFL 0.3 with RK3/WENOZ/HLLD. It follows the
later CGM validation setup: diode vertical boundaries and compressive
`dedt=2.5e-4` driving, rather than this older baseline's reflecting boundaries
and `dedt=8e-5`. See [iterative FOFC](iterative_fofc.md) for its supported scope,
mesh, output schedule, and validation limits.

## Units

The default input uses:

```text
length_cgs = 1 kpc
time_cgs   = 1 Myr
density    = 1e-26 g cm^-3
mu         = 0.6
```

The problem generator converts physical temperatures and cooling coefficients
into code units using AthenaK's unit system.

## Mesh, Boundaries, and Solvers

The default smoke/diagnostic input is:

```text
nx1 x nx2 x nx3 = 32 x 32 x 64
x, y = [-50, 50] kpc
z    = [-100, 100] kpc
```

The boundary conditions are periodic in `x` and `y`, and reflecting in `z`.
The solver defaults are:

```text
integrator  = rk3
reconstruct = wenoz
gamma       = 5/3
fofc        = true
cfl_number  = 0.6
```

The hydro input uses HLLC. The MHD input uses HLLD and initializes a
divergence-free spectral random magnetic field through the shared
`SpectralICGenerator` utility in `src/utils/spectral_ic_gen.*`. The field is
generated from Fourier vector-potential modes, has zero mean by default, and is
normalized in `turb_cgm` to `beta_z0 = 100` by default. The mode band, spectrum,
and seed live in the input's `<spectral_ic>` block. The canonical MHD input uses
a large-scale parabolic spectrum with `nlow = 1`, `nhigh = 3`, and therefore a
peak at `k = 2`, with `iseed = 210989`.

WENO-Z plus FOFC became the preferred default after WENO-Z without FOFC showed
more fragile behavior near sharp thermal/source transitions.

### HEFFTE Build

For production MHD runs, build with the distributed heFFTe FFT backend:

```text
cmake -S . -B build_cgm_heffte \
  -DPROBLEM=turb_cgm \
  -DAthena_ENABLE_MPI=ON \
  -DAthena_FFT_BACKEND=HEFFTE \
  -DCMAKE_PREFIX_PATH=/Users/beattijr/.local/heffte-install
cmake --build build_cgm_heffte -j8
```

When AthenaK is compiled with `Athena_FFT_BACKEND=HEFFTE`,
`SpectralICGenerator` uses heFFTe automatically for the initial
vector-potential transform and reports `backend='heffte'` at startup.
KokkosFFT is not added to this configuration.

## Hydrostatic Atmosphere

The atmosphere is isothermal at `temp0_cgs = 1e7 K`, with gas pressure

```text
P = rho * theta0
```

where `theta0` is the code-unit temperature. The density profile is

```text
rho(z) = rho_z0 * exp[
    1 - |z|/z0 + (h/z0) * (tanh(|z|/h) - tanh(z0/h))
]
```

with default scale parameters

```text
z0 = 50 kpc
h  = 5 kpc
```

The fixed vertical gravity is

```text
g_z(z) = -sgn(z) * theta0/z0 * tanh^2(|z|/h)
```

This is chosen so that the isothermal pressure gradient balances gravity
analytically:

```text
dP/dz = rho * g_z .
```

The galaxy/disk midplane is at `z = 0`. The parameter `h` sets the vertical
disk scale height used by the forcing and by the thermal masks.

If `<problem>/rho_z0` is not supplied, the code computes it from the requested
cooling-time to free-fall-time ratio at `z0`:

```text
tcool_tff_z0 = 4.0
```

The default cooling coefficient is based on constant `Lambda0` cooling with
`lambda0_cgs = 1e-22` and hydrogen mass fraction `X_H = 0.75`.

## Turbulent Driving

The AthenaK turbulence driver now supports multiple independent Fourier forcing
components. The current CGM input uses:

```text
<turb_driving>
num_components = 2
```

Each component has independent `dedt`, `tcorr`, mode band, mode geometry,
solenoidal/compressive projection, and spatial windowing. Components are
normalized independently and summed into the public `pturb->force` array.

### Component 0: Central Engine

The central engine is configured but currently off by default:

```text
name             = central_engine
dedt             = 0.0
tcorr            = 500 Myr
nlow, nhigh      = 1, 3
driving_geometry = vertical
driving_profile  = parabola
vertical_window  = smooth_tophat, width 5 kpc, transition 2.5 kpc
transverse_window = smooth_tophat, radius 5 kpc, transition 2.5 kpc
```

When enabled, it represents a compact vertical central engine localized near
the disk and near the origin in the `x-y` plane.

### Component 1: Background ISM Driving

The active baseline forcing is:

```text
name             = background_ism
dedt             = 8.0e-5
tcorr            = 25 Myr
nlow, nhigh      = 4, 8
driving_geometry = isotropic
driving_profile  = band
sol_weight       = 0.0
vertical_window  = smooth_tophat, width 5 kpc, transition 2.5 kpc
transverse_window = none
```

This means the ISM forcing:

- is confined to the disk layer in `z`;
- is not truncated in `x` or `y`;
- drives smaller Fourier modes than the central engine;
- is purely compressive because `sol_weight = 0.0`;
- has a short OU correlation time of 25 Myr.

For this setup, the forced region is the disk. Velocity and density
fluctuations away from the disk are generated by disk-launched motions and
their interaction with the stratified atmosphere.

## Thermal Model

The cleaned baseline deliberately avoids a menu of thermal modes. The active
model is always:

```text
cooling      = true
thermostat   = true
thermal_mask = outer_tanh
```

with

```text
thermal_transition = 2.5 kpc
cooling_cfl        = 0.1
```

### Cooling

The local cooling rate is

```text
C(x, y, z) = w_th(z) * cooling_coef * rho^2 .
```

For the default `outer_tanh` mask:

```text
w_th(z) = 0,                         |z| < h
w_th(z) = tanh((|z| - h)/delta_th),  |z| >= h
```

where `delta_th = thermal_transition`. Thus there is no radiative cooling in
the disk layer. Cooling turns on smoothly above `|z| = h` and approaches the
constant-Lambda atmosphere cooling law outside the transition.

### Atmospheric Plane-Balance Thermostat

Before applying thermal source terms, `TcgPreparePlaneAverages` computes
plane-wise reductions over each global `z` index:

```text
C_plane(k) = integral_plane C dV
M_plane(k) = integral_plane rho dV
```

The heating coefficient for that plane is

```text
b(k) = C_plane(k) / M_plane(k)
```

and each cell receives

```text
H(x, y, z_k) = rho(x, y, z_k) * b(k).
```

Therefore the plane-integrated thermostat exactly balances the plane-integrated
cooling source before per-cell source clipping:

```text
integral_plane H dV = integral_plane C dV .
```

Because `w_th = 0` inside `|z| < h`, the disk planes have zero cooling and
therefore zero thermostat heating. The thermostat is intended to hold the
first-moment atmosphere entropy profile steady, not to suppress turbulent
second moments.

### Disk Drive-Balance Sink

The Fourier driver injects kinetic energy. In the current disk-confined setup,
that work is treated as disk-local energy input. The problem generator reads
the measured driver power from

```text
pturb->last_power
```

and sets

```text
P_turb = pturb->last_power .
```

The disk sink is distributed with a smooth top-hat weight:

```text
w_disk(z) = 1,                                      |z| <= h - delta_disk
w_disk(z) = smoothstep((h - |z|)/delta_disk),       h - delta_disk < |z| < h
w_disk(z) = 0,                                      |z| >= h
```

with defaults

```text
disk_balance_width      = 5.0 kpc
disk_balance_transition = 2.5 kpc
```

The normalization is density-weighted:

```text
R_disk = -P_turb / integral w_disk rho dV
```

and the cell source is

```text
D(x, y, z) = w_disk(z) * rho(x, y, z) * R_disk .
```

This gives

```text
integral D dV = -P_turb
```

before per-cell source clipping. In the current default, this balances the
background ISM forcing. If the central engine is enabled, its power is also
included in `pturb->last_power`; that is still consistent if the active forcing
remains inside the disk balance window.

### Source Clipping and Floors

Thermal source terms are explicitly applied. The code limits the per-step
thermal energy change using

```text
|Delta e_int| <= cooling_cfl * e_int
```

and then enforces the temperature floor through `temp_floor_cgs`.

The history reports instantaneous requested cooling, heating, and disk-balance
powers, plus the measured driving power. Source limiting and temperature-floor
corrections are not included in these thermal powers.

## Diagnostics

The default user history output is enabled with

```text
<output1>
file_type = hst
user_hist_only = true
dt = 5.0
```

The compact `.user.hst` contains 25 columns: these 17 baseline columns, followed by four turbulent
energies and four vorticity statistics:

| Columns | Meaning |
| --- | --- |
| `time`, `dt` | Simulation time and integration timestep, not output cadence. |
| `mass` | Total gas mass. |
| `mean_rho`, `mean_pgas` | Volume-averaged density and gas pressure. |
| `mean_T`, `mean_T_mid`, `mean_T_atm` | Volume averages of $p/\rho$, in code units (not kelvin). |
| `fcold_mid` | Midplane mass fraction with $p/\rho\le1.01\,\theta_{\rm floor}$. |
| `mean_mach` | Volume average of $|\mathbf v|/c_s$, using the full velocity. |
| `eth`, `ekin`, `emag` | Whole-box internal, kinetic, and magnetic energies (volume integrals). |
| `cool_src`, `heat_src` | Requested cooling and thermostat powers at the output state. |
| `disk_bal` | Requested disk thermal sink power, equal to minus `turb_src`. |
| `turb_src` | Measured Fourier-driver power, `pturb->last_power`. |

All values use the input's code units. The midplane is $|z|\le10$ code length
units (10 kpc in the canonical inputs); the atmosphere is $|z|\ge h$, so these
regions overlap when $h=5$. The cold threshold uses the configured temperature
floor converted to $p/\rho$. An empty region reports zero for its mean/fraction.

The integrated energies are $E_{\rm th}=\int p/(\gamma-1)\,dV$,
$E_{\rm kin}=\frac12\int\rho|\mathbf v|^2\,dV$, and
$E_{\rm mag}=\frac12\int|\mathbf B|^2\,dV$, using cell-centered fields;
`emag` is zero for hydro. Their sum excludes gravitational potential energy.
`mean_mach` is neither a turbulent Mach number nor an RMS Mach number.

This replaces the former 48-column history. Crash-debug extrema, source-fraction
checks, constant region volumes, duplicate/zero powers, and detailed disk-window
budgets are omitted. Column positions have changed: read the header by name.
When restarting an older run with this version, use a fresh basename/output
location so the new schema does not get appended to the old history file.
The four turbulent-energy columns are `ekin_pl`, `emag_pl`, `ekin_vol`, and `emag_vol`.
For each velocity/magnetic component $q^i$, `pl` subtracts the volume-weighted
horizontal mean $\langle q^i\rangle_{xy}(z)$, while `vol` subtracts the
volume-weighted whole-box mean $\langle q^i\rangle_V$. The energies are
$E_{\rm kin,turb}=\frac12\int\rho|\delta\mathbf v|^2\,dV$ and
$E_{\rm mag,turb}=\frac12\int|\delta\mathbf B|^2\,dV$.
Means combine all MeshBlocks and MPI ranks before forming residuals. These
histories require a uniform, non-AMR mesh. Kinetic energy is density weighted,
but the velocity mean is volume weighted; no additive mean/fluctuating kinetic
energy split is assumed. Magnetic turbulent energies vanish in hydro.

Plot `ekin_pl/emag_pl` and `ekin_vol/emag_vol` for the two turbulent energy
ratios. Plasma beta uses the **total** magnetic field:
$\beta_{\rm eff}=(\gamma-1)E_{\rm th}/E_{\rm mag}$, a ratio of integrated
pressures, not the volume mean of local beta. Do not substitute `emag_pl` or
`emag_vol` into beta. Ratios are derived during analysis, not duplicated as
history columns; zero denominators should be masked as undefined.
Native height profiles use `file_type = cgm_profiles` in a separate output block:

```text
<output5>
file_type = cgm_profiles
dt = 5.0
```

The canonical turbulence inputs enable this output every 5 Myr, independently of
3-D snapshot cadence. Files are `<basename>.cgm_profiles.00000.tab`, etc., with
17-digit precision, time/cycle metadata and one row per native signed cell-center
$z$. Restart files retain the profile counter and cadence. The usual `dcycle`
option can select a cycle cadence instead of `dt`. Use one `cgm_profiles` block
per run; it describes the full mesh, without slice or MeshBlock selection.

Columns are `z`, `volume`, `mean_rho`, `mean_pgas`, `mean_T`, the volume-weighted
component means `vx vy vz Bx By Bz`, `eth ekin emag`,
`ekin_pl emag_pl ekin_vol emag_vol`, `vort_mean vort_rms vort_xy vort_z`,
`ek_em_pl ek_em_vol`, and `beta`. All values use code units. `volume` is the
volume of the horizontal cell slab. Profile energies are **mean energy densities**;
summing them times `volume` recovers the corresponding whole-box history energies.
`mean_T` is the plane average of $p/\rho$, not the ratio of the means. Ratios
`ek_em_pl` and `ek_em_vol` use the plane-averaged turbulent energy densities;
`beta` is plane-averaged gas pressure divided by total magnetic energy density.
A zero denominator produces `nan`; hydro magnetic fields/energies are zero.

The plane and whole-box field means are reduced over all ranks before a second
pass forms the residual energies directly, using the same definitions as the
history. Vorticity definitions below apply separately within each plane; combine
RMS statistics by averaging their squares with volume weights before taking a
square root. Reflecting vertical boundaries are supported. These profiles require
uniform, non-AMR, 3-D Newtonian ideal hydro or MHD.

The cooperative device reductions, compact MPI plane sums, normalization, table
writer and output counters are shared with `khi_profiles`/`khi_hst`, factored from
`dev/khi-dynamo`. Existing KHI column names, all three plane orientations and
lower/upper shear-layer regions retain their definitions. No full 3-D fields are
gathered for profile output.

The vorticity statistics use $\boldsymbol\omega=\nabla\times\mathbf v$ of the
**full velocity**, including any height-dependent mean shear. All four are
volume weighted and have units of inverse code time (Myr$^{-1}$ in these inputs):

| Column | Definition |
| --- | --- |
| `vort_mean` | $\langle\lVert\boldsymbol\omega\rVert\rangle_V$ |
| `vort_rms` | $\sqrt{\langle\lVert\boldsymbol\omega\rVert^2\rangle_V}$ |
| `vort_xy` | $\sqrt{\langle(\omega^x)^2+(\omega^y)^2\rangle_V}$, horizontal RMS magnitude |
| `vort_z` | $\sqrt{\langle(\omega^z)^2\rangle_V}$, vertical RMS component |

The curl uses second-order centered differences with synchronized ghost cells
across MeshBlocks/MPI ranks and the configured physical boundaries. Moments are
summed globally before normalization and square roots. Mean enstrophy is
`0.5*vort_rms**2`; the horizontal statistic sums two components, so isotropic
vorticity has `vort_xy**2 = 2*vort_z**2`. Subtracting a constant whole-volume
velocity mean does not change the curl; subtracting a height-dependent planar
mean generally does, and is not applied to these columns.

For a clean run without severe source clipping, the key budget checks are:

```text
heat_src ~= cool_src
disk_bal ~= -turb_src
heat_src + turb_src + disk_bal - cool_src ~= 0
```

These are source-balance checks, not a complete conservation budget: they omit
gravity, boundary transport, source limiting, and temperature-floor corrections.
The validation examples below are historical and may quote removed columns.

## Validated Behavior

The restored baseline was run for 1000 Myr at 32 x 32 x 64 on 8 MPI ranks. The
final history showed:

```text
mean_T       = 0.146053
mean_T_mid   = 0.128122
mean_T_atm   = 0.147494
mean_mach    = 0.143217
max_mach     = 2.4112
fcold_mid    = 0
cool_src     = 358.508
heat_src     = 358.508
turb_src     = 160.017
disk_turb    = 160.017
disk_bal     = -160.017
```

The energy budget closed as:

```text
heat_src + disk_bal + turb_src - cool_src = 0
```

Plane-averaged profile ratios from 0 to 1000 Myr were:

| Region | rho ratio | T ratio | K ratio |
| --- | ---: | ---: | ---: |
| Disk, `|z| <= h` | 0.988 | 0.859 | 0.867 |
| Inner atmosphere, `10 <= |z| <= 50 kpc` | 1.007 | 0.996 | 1.000 |
| Outer atmosphere, `50 <= |z| <= 100 kpc` | 0.998 | 1.040 | 1.042 |

This is the main reason the current model was kept: the atmosphere entropy
profile is nearly stationary over 1 Gyr, and the disk avoids the severe
runaway cooling/heating behavior seen in several earlier variants.

After the cleanup that removed the old thermal-mode knobs, an 8-rank 20 Myr
smoke run gave:

```text
cool_src  = 3.48533e+02
heat_src  = 3.48533e+02
turb_src  = 1.64817e+02
disk_turb = 1.64817e+02
disk_bal  = -1.64817e+02
cool_disk = 0
heat_disk = 0
```

with

```text
heat_src + turb_src + disk_bal - cool_src = 0 .
```

## Running the Baseline

Configure and build:

```bash
cmake -S . -B build_cgm_mpi -DPROBLEM=turb_cgm -DAthena_ENABLE_MPI=ON
cmake --build build_cgm_mpi -j8
```

Run a short MPI test:

```bash
mkdir -p /private/tmp/athenak_cgm_test
cd /private/tmp/athenak_cgm_test
mpirun -n 8 /Users/beattijr/Documents/Research/2025/athenak/build_cgm_mpi/src/athena \
  -i /Users/beattijr/Documents/Research/2025/athenak/inputs/turbulence/cgm_turbulence_hydro.input \
  time/tlim=100.0 \
  job/basename=CGM_Turbulence_Hydro_Test
```

For longer runs, use restart output:

```text
<output4>
file_type = rst
dt = 500.0
```

## Profile Diagnostics

The preferred diagnostic for deciding whether the CGM setup is behaving well is
the Wibking-style plane-averaged vertical profile evolution:

- density `n(|z|)`;
- entropy proxy `K = T n_e^{-2/3}`;
- `t_cool / t_ff`;
- `t_cool / t_BV`;
- time colorbar across snapshots.

The key point is to diagnose the first moments of the atmosphere and disk
separately. The current thermal model is designed to keep the first-moment
profiles steady while allowing turbulence to develop in the second moments.

Slice plots remain useful for visual inspection, but profile evolution is the
primary acceptance diagnostic for the thermal balance.

## Known Limitations and Caveats

- The setup supports pure hydro or pure MHD, but not simultaneous `<hydro>` and
  `<mhd>` blocks.
- The current MHD field generator is a local random vector-potential
  initializer inside `turb_cgm.cpp`. It is divergence-free by construction on
  the AthenaK face-centered grid, but it is not yet a standalone shared utility.
- The atmosphere is initially isothermal and hydrostatic in a fixed external
  potential; self-gravity, conduction, cosmic rays, and explicit feedback
  physics are not included.
- Cooling is a constant-Lambda model, not a tabulated temperature-dependent CGM
  cooling curve.
- The thermal model is an idealized first-moment control model. It is not a
  physical feedback model.
- The disk balance uses `pturb->last_power`. This is appropriate for the current
  disk-confined forcing. If future forcing deposits substantial power outside
  the disk balance window, the balance should be revisited.
- `turb_wdsk` is a diagnostic estimate of disk-window turbulent work; the
  active disk balance uses `pturb->last_power`, not `turb_wdsk`.
- Restart files currently preserve the summed public force field, but not the
  full per-component OU forcing state.
- Reflecting `z` boundaries are inherited from the current baseline. They are
  useful for keeping the hydrostatic box closed, but outflow/open vertical
  boundaries should be considered separately if studying mass exchange.

## Historical Cleanup

Earlier experiments included selectable thermal modes and extra parameters:

```text
thermal_mode
disk_thermal_mode
disk_cooling_multiplier
thermostat_kp
thermostat_kp_disk
thermostat_kp_atm
```

Those have been removed from the cleaned baseline. The current source code now
has one intended CGM thermal model: atmosphere plane balance plus disk
drive-balance sink.
