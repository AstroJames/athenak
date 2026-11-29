# Current production setup

These inputs preserve the submitted campaign parameters, with only the four
removed, disabled experimental options omitted. `provenance.json` records the
archived input paths, hashes, and comparison. No live Trillium input was changed.

| Input | Global S | Grid | Frame | State/Jz cadence |
|---|---:|---:|---|---|
| S1e3_6144.athinput | 1000 | 6144² | Original filtered X controller | 0.02 t_A |
| S1e4_6144.athinput | 10000 | 6144² | Laboratory | 0.02 t_A |
| S1e5_6144.athinput | 100000 | 6144² | Acceleration-limited X controller | 0.02 t_A |
| S1e6_12288.athinput | 1000000 | 12288² | Acceleration-limited X controller | 0.02 t_A |
| S1e6_24576.athinput | 1000000 | 24576² | Acceleration-limited X controller | 0.1 t_A |

All run from zero to 20 t_A, with domain [-6,6]², beta=1, Pm=1,
WENOZ/HLLD/RK3, CFL=0.4, FOFC enabled, characteristic upstream replenishment,
and the characteristic downstream boundary-flux treatment. There is no damping
buffer. The code units give v_A=1.41421356, t_A=12/v_A, and
S=12 v_A/eta; viscosity equals eta. History cadence is 0.02 t_A and restart
cadence is 1 t_A. The 24k input uses larger blocks; retain its own block settings.

For the revised 6144² S=10^6 setup, use the 12288 input with
`mesh/nx1=6144 mesh/nx2=6144`. This changes only resolution. For a resolution
comparison at another S, change only those two mesh sizes and retain that
case's frame settings. Do not silently enable the acceleration limiter on the
original-controller case or tracking on the laboratory-frame case.

## Build

From a checkout containing the pending reconnection changes:

```sh
git submodule update --init kokkos
cmake -S . -B build-reconnection \
  -DPROBLEM=current_sheet_2zone -DAthena_ENABLE_MPI=ON \
  -DAthena_FFT_BACKEND=NONE -DCMAKE_BUILD_TYPE=Release
cmake --build build-reconnection -j 8
```

Use the cluster's MPI/compiler environment before configuring. FFT support is
unneeded for this setup, so the uninitialized kokkos-fft submodule is not a
blocker. Build from a fresh directory after changing compiler, backend, or MPI.
The binary is `build-reconnection/src/athena`. The source includes rank packing;
multiple meshblocks per MPI rank are supported. Choose ranks no greater than
the number of meshblocks and preferably dividing that count.

## Launch and restart

Run each simulation in its own directory: the input basename is shared.
`scripts/reconnection/trillium.slurm` records the production OpenMPI mapping,
ROMIO/VAST settings and native wall-time checkpoint limit. For the 6144² cases
its default allocation is 12 nodes / 2304 ranks / 24 hours. Override nodes when
submitting other resolutions; allocation size is not a plasma parameter.
Submit from the run directory using absolute paths:

```sh
sbatch /path/to/repo/scripts/reconnection/trillium.slurm \
  /path/to/athena /path/to/input.athinput
```

The script is a direct launcher. The existing campaign's Python monitor, startup
acceptance rules, node exclusions, and automatic status receipts remain in the
research archive; they are not silently applied by this launcher. No job is
submitted by the build or tests. Check storage and allocation limits before
launching: the archived estimate for each 6144², 1001-frame run is about 1.45 TB.

The native `-t 23:40:00` deadline allows final output before a 24-hour wall limit.
Adjust both when changing the allocation. Validate a checkpoint before restart:

```sh
python /path/to/repo/tst/unit/reconnection_restart_check.py /path/to/file.rst
sbatch /path/to/repo/scripts/reconnection/trillium.slurm \
  /path/to/athena /path/to/input.athinput /path/to/file.rst
```

The checker is specific to these uniform, double-precision, five-fluid-variable,
gamma=5/3 runs. Restart uses `-r` alone, preserving the saved frame/controller
state and output clocks. A checkpoint is not a fresh initial condition. Avoid
combining it with `-i` unless intentionally overriding checkpoint parameters.

## Required outputs and inspection

- `*.user.hst`: X-point reconnection-rate mean, population standard deviation,
  maximum, null counts and validity. Rate is |eta Jz(X)|/(B0 v_A0).
- `*.xpoints.csv`, `*.opoints.csv`: null catalogues at history output times.
- `*.xframe.hst`: controller and frame trajectory for moving-frame cases.
- State and Jz binary snapshots: native fields for movies and profiles.
- `cbc_flux.rank*.txt`: accepted boundary mass/energy transport; sum owner files
  and combine restart-segment increments, as explained in the boundary guide.
- Event log and native restart files: inspect EOS failures/floors and validate
  finite positive states and magnetic divergence. FOFC use itself is allowed.

Across-sheet profiles are already supported in `vis/python/reconnection_profiles.py`:

```sh
python /path/to/repo/vis/python/reconnection_profiles.py /path/to/run \
  --output /path/to/run/xpoint_profiles
```

It requires NumPy and exact snapshot/catalogue cycle matches. The saved fields
support the campaign movies, but the particular tracked-X movie layouts and
scientific plotting scripts remain research-analysis artifacts outside this repo.

See `docs/reconnection_absorbing_boundaries.md` and
`docs/reconnection_moving_frame.md` for numerical treatment, tests and limits.
