# Changelog

## v5.5.0 (2026-12-03)

Danskin differentiable certified transport bounds (`certify_bounds_gradient`,
`torch_certified_lower_bound`, `torch_certified_bounds`) with spatially varying
3D voxelwise uncertainty maps (`eps_I`) and `.uncertainty_attribution` active ROI
steering, interfacial symmetric-cell EIS reaction weighting (`source_mode="interface_area"`
matching Nguyen et al. 2020 / `TauFactor` `ElectrodeSolver`), and differentiable
`bulk_tortuosity` / box-clipping hardening.

- **Danskin differentiable certified bounds & voxelwise $\varepsilon_I$ uncertainty attribution** — `CertifiedBoundsSolver::certify` (`src/props/CertifiedBounds.H`/`.cpp`), `openimpala.certify_bounds(..., eps=..., return_sensitivities=True)`, and `openimpala.certify_bounds_gradient()` accept spatially varying 3D voxelwise observation tolerances $|A\theta - u|_I \le \varepsilon_I$ (including `VolumeSet.uncertainties` via `eps="auto"`) and evaluate exact Danskin / envelope subgradients $\partial J^\mp / \partial u_I$ and $\partial J^\mp / \partial \varepsilon_I$ directly from the optimal dual FISTA / volume-fraction multipliers with zero additional PDE solves; `CertifiedBoundsResult.uncertainty_attribution = grad_j_upper_eps - grad_j_lower_eps >= 0` quantifies local certificate-width sensitivity for active beamline ROI / dose steering, and `openimpala.autograd` adds `torch_certified_lower_bound(u, eps)` and `torch_certified_bounds(u, eps)` differentiable with respect to both `u` and scalar/3D `torch.Tensor` `eps`
- **Interfacial vs volumetric reaction source modes in `ElectrodeTortuosity` (`TauFactor` parity)** — `ElectrodeTortuosity` (`ElectrodeSourceMode::PoreVolume` / `InterfaceArea`), `electrode_tortuosity(..., source_mode="pore_volume" | "interface_area")`, `electrode_tortuosity_all()`, `to_pybamm_parameters(..., electrode_source_mode=...)`, `openimpala analyze --electrode-source-mode`, and `Diffusion` (`tortuosity.electrode_source_mode`) support both uniform pore-volume reaction (`"pore_volume"`) and solid-pore interfacial face-area weighting (`"interface_area"`, matching the $\omega \to 0$ AC transmission-line EIS impedance limit of Nguyen et al., *npj Comput. Mater.* 2020 / `TauFactor`), plus automatic AMReX directional semicoarsening on strongly anisotropic voxel grids
- **Binary parity (`d_low=1e-6`), `bulk_tortuosity` disambiguation & exact `[0, 1]` clipping** — lowered default `d_low` from `1e-3` to `1e-6` across `tortuosity_gradient` and `openimpala.autograd` (eliminating solid-leakage bias on binary masks), added `TortuosityResult.volume_fraction` and `.bulk_tortuosity` alongside `TortuositySensitivityResult.bulk_tortuosity` and `torch_bulk_tortuosity` to distinguish differentiable $\bar{\theta}$-normalised bulk tortuosity from non-differentiable percolating $\varepsilon_{\mathrm{active}}$ tortuosity, enforced exact chain-rule zero gradients (`0.0`) on out-of-box clamped entries (`theta < 0` or `theta > 1`) plus `strict_bounds=True`, and enabled real CPU PyTorch `torch.autograd.gradcheck` in CI

See the [v5.5.0 release notes](https://github.com/BASE-Laboratory/OpenImpala/releases/tag/v5.5.0).

## v5.4.0 (2026-12-02)

Differentiable self-adjoint transport sensitivities (`tortuosity_gradient`) with an
optional zero-runtime-dependency PyTorch `torch.autograd` bridge (`openimpala.autograd`),
plus blocking-electrode / reaction-source tortuosity (`ElectrodeTortuosity`,
`electrode_tortuosity`) across C++/MPI/CUDA and pure-Python backends.

- **Exact discrete Fréchet transport sensitivities & PyTorch `autograd` bridge (`Issue #66`)** — `VariationalNetworkObjective::evalSensitivity` (`src/props/CertifiedBounds.H`/`.cpp`) and `openimpala.tortuosity_gradient()` evaluate $D_{\mathrm{eff}}(\theta)$, $\tau(\theta)$, and their exact discrete voxelwise Fréchet gradients $\partial D_{\mathrm{eff}} / \partial\theta_p$ and $\partial\tau / \partial\theta_p$ in a single self-adjoint PDE solve across `"linear"`, `"harmonic"`, and `"simp"` ($p \ge 1$) phase-interpolation laws on both `MLMG` / `HYPRE` C++/MPI/CUDA and pure-Python backends; `openimpala.autograd` (`torch_effective_diffusivity`, `torch_tortuosity`, optional `pip install "openimpala[torch]"`) wraps these sensitivities as `torch.autograd.Function` primitives for 3D, 4D `(B, Z, Y, X)`, and 5D `(B, 1, Z, Y, X)` tensors with zero runtime PyTorch dependency in core `openimpala`
- **Blocking-electrode / reaction-source tortuosity (`Issue #12`)** — `ElectrodeTortuosity` (`src/props/ElectrodeTortuosity.H`/`.cpp`), `openimpala.electrode_tortuosity()`, and `openimpala.electrode_tortuosity_all()` solve the steady-state volumetric reaction-diffusion / low-frequency symmetric-cell EIS transmission-line problem ($-\nabla\cdot(D\nabla u) = s$ in $\Omega_{\mathrm{open}}$ with half-cell Dirichlet $u = 0$ on the open separator face `inlet="lo" | "hi"` and blocking Neumann collector & lateral faces, normalised by the exact discrete 1D uniform reference $\bar{u}_{\mathrm{1D,disc}} = \tfrac{1}{3} + \tfrac{1}{6 N_{\mathrm{dir}}^2}$) across `float64`, `float32`, and `mixed` `MLMG` precision as well as pure-Python `SciPy`, quantifying `open_volume_fraction`, `through_volume_fraction`, and `dead_end_volume_fraction`
- **PyBaMM, CLI & `ResultsJSON` integration** — `to_pybamm_parameters(..., tortuosity_mode="electrode", inlet="lo" | "hi")` parameterises electrolyte Bruggeman exponents directly on blocking or blind-pore electrodes, `openimpala analyze --electrode-tortuosity [--inlet lo|hi]` and `Diffusion` (`tortuosity.compute_electrode = 1`, `tortuosity.inlet = lo|hi`) emit `"electrode_tortuosity"` blocks in `ResultsJSON.H`

See the [v5.4.0 release notes](https://github.com/BASE-Laboratory/OpenImpala/releases/tag/v5.4.0).

## v5.3.1 (2026-12-02)

Dimensional multi-phase tortuosity & normalized `MLMG` residual fixes, CUDA 12
`openimpala-cuda` compatibility for `CertifiedBoundsSolver`, Colab/tutorial
visualisation polish, and zero-warning Doxygen/JOSS manuscript updates.

- **Dimensionless multi-phase tortuosity, MacMullin & Bruggeman metrics** — when `phase_diffusivities` / `phase_coeffs` uses physical SI units ($\mathrm{m}^2\,\mathrm{s}^{-1}$), `TortuositySolverBase`, `TortuosityHypre`, and pure-Python `_solver.py` now normalise $\tau = \varepsilon_{\mathrm{active}} / (D_{\mathrm{eff}} / D_{\mathrm{ref}})$ with $D_{\mathrm{ref}} = \max_i D_i$ while keeping `effective_diffusivity` in physical SI units (and preserving $D_{\mathrm{ref}} = 1$ on phase-free continuous fields); `TortuosityResult.macmullin_number` and `.bruggeman_exponent` evaluate $D_{\mathrm{eff}} / D_0 = \varepsilon_{\mathrm{active}} / \tau$ consistently across dimensionless and SI inputs
- **Normalised `TortuosityMLMG` relative residual norms** — `TortuosityMLMG` (`float64`, `float32`, and `mixed`) now normalises `residual_norm` by the boundary operator scale so `TortuosityResult.residual_norm` is always dimensionless across nanometre/micrometre SI voxel pitches, matching `EffectiveDiffusivityMLMG`, `TortuosityHypre`, and pure-Python `CG`
- **CUDA 12 `nvcc` compatibility for `CertifiedBoundsSolver`** — refactored `runNonNegativeLBFGSB`, `runFistaSeparable`, and dual objective functors in `CertifiedBounds.cpp` out of template/anonymous-namespace closures enclosing `AMREX_GPU_DEVICE` lambdas so `openimpala-cuda` GPU wheels compile cleanly under CUDA 12 (`--extended-lambda`, `AMReX_GPU_RDC=OFF`)
- **Tutorials, Colab MPI extras & documentation polish** — updated Colab install cells across Tutorials `01`–`06` to `openimpala[openmpi]`, switched Tutorial `01` to plot solver-native `res.flux_magnitude` (`return_flux=True`), fixed `yt` `"y"`-slice fixed-resolution buffer orientation and physical $\mu\mathrm{m}$ aspect ratio in Tutorial `06`, resolved all Doxygen `@param` warnings, and aligned `paper.md` (`v5.0`–`v5.3`, `MiB`/`GiB` memory units)

See the [v5.3.1 release notes](https://github.com/BASE-Laboratory/OpenImpala/releases/tag/v5.3.1).

## v5.3.0 (2026-12-01)

Continuous fill-fraction transport, half-cell outer-face Dirichlet boundary
conditions, and rigorous greyscale certified bounds (`[J^-, J^+]`) across C++,
MPI, and Python.

- **Half-cell outer-face & cell-centre Dirichlet boundary conditions** — `BCType::DirichletHalfCellFace` (`bc_mode="half_cell_face"`, matching default `BCType::DirichletExternal` / `"external"` on exterior voxel faces) places Dirichlet electrodes on the outer domain faces ($z = 0$ and $z = L_z$) via half-cell conductance $2 D_i / \Delta x^2$, eliminating the $(N-1)/N$ boundary-layer finite-size offset so uniform, Reuss series-slab, and Voigt parallel-column benchmarks hold to machine precision at any $N$ alongside ghost-cell solvers (`TauFactor`, variational Reuss/Voigt energy principles); `BCType::DirichletCellCenter` (`bc_mode="cell_center"`) preserves legacy cell-centre pinning, and `scripts/verify_tomomaths_twins.py` provides standalone binary twin cross-validation
- **Continuous diffusivity `amrex::MultiFab` & warm-started solvers** — `TortuositySolverBase`, `TortuosityMLMG`, and `TortuosityHypre` gain phase-free continuous diffusivity `MultiFab` constructors, `setDiffCoeffField(..., warm_start=true)` coefficient updates, and potential warm-starting across `float64`, `float32`, and `mixed` `MLMG` V-cycles as well as `HYPRE_StructVector` solves without leaking HYPRE handles
- **Scalable greyscale certified bounds (`CertifiedBoundsSolver`, `openimpala.certify_bounds`, & `openimpala certify`)** — `VariationalNetworkObjective`, `SeparableBlurBinOperator`, and `CertifiedBoundsSolver` compute guaranteed lower and upper effective diffusivity intervals $[J^-(u,\varepsilon),\, J^+(u,\varepsilon)]$ over all fine-grid microstructures $\chi \in \{0,1\}^n$ satisfying $\|A\chi - u\|_\infty \le \varepsilon$ via adaptive-restart FISTA on the exact separable forward/adjoint blur-and-bin operator (`mode="reflect"`, `truncate=4.0`), distributed reduced-subspace non-negative L-BFGS-B polytope projection, Farkas infeasibility certificates, 4-stage homotopy exact dual certificates with a posteriori DMP / 1D Poincaré linear-solve residual slack corrections, anisotropic voxel aspect ratios, and forced-conducting binary network certification when `sigma_ratio == 0`; `openimpala.certify_bounds()` and `openimpala certify` expose both compiled C++/MPI and zero-extra-dependency pure-Python (`numpy` + `scipy`) backends
- **Distributed greyscale I/O & `ResultsJSON` `"certified_bounds"` schema** — `HDF5Reader`, `TiffReader`, `RawReader`, and `ImageLoader` add distributed `readGreyscale(amrex::MultiFab&, u_phase0, u_phase1)` readers, `Diffusion` supports `io.is_greyscale` and `cert.*` `ParmParse` certification parameters, and `ResultsJSON.H` emits `"segmented_point_estimate"` alongside `"certified_bounds"` (`feasible`, `feasibility_violation`, `J_lower`, `J_upper`, `primal_lower`, `primal_upper`, `phi_bounds`, `tortuosity_interval`, `dual_gap_rel`, `inexact_solver_slack`, `eps`, `sigma_ratio`, `refinement`, `psf_sigma_fine`, `fine_grid`, `coarse_grid`, and `fista_iters`)

See the [v5.3.0 release notes](https://github.com/BASE-Laboratory/OpenImpala/releases/tag/v5.3.0).

## v5.2.0 (2026-11-26)

Local 3D diffusive flux fields, electrochemically active interfacial surface area,
single- and mixed-precision `MLMG` V-cycles, collective MPI-IO `.raw` streaming,
parallel checkpoint/restart, and `conda-forge` / `Spack` packaging recipes.

- **3D cell-centred diffusive flux vector & magnitude (`Issue #34`)** — `tortuosity(..., return_flux=True)` and `tortuosity_all(..., return_flux=True)` populate `TortuosityResult.flux_field` `(Nz, Ny, Nx, 3)` ordered `(Jz, Jy, Jx)` and `TortuosityResult.flux_magnitude` `(Nz, Ny, Nx)` across `TortuosityMLMG`, `TortuosityHypre`, and the pure-Python solver; `write_plotfile=True` + `return_flux=True` (or C++ `post_process.write_flux_field = true`) exports 7-component AMReX plotfiles (`flux_x`, `flux_y`, `flux_z`, `flux_magnitude`), and `openimpala analyze --flux-stats` / `post_process.calc_flux_stats` write flux summary statistics and histograms to JSON
- **Electrochemically active / participating interfacial SSA (`Issue #34`)** — `specific_surface_area(..., active_only=True, direction=..., active_phase=...)` and C++ `microstructure.compute_active_ssa = true` restrict Cauchy–Crofton interface counting to percolating voxels (`PercolationCheck::activeMask()`), excluding isolated and dead-end pockets
- **Single- & mixed-precision `MLMG` solvers (`Issues #13, #30`)** — `TortuosityMLMG` and `EffectiveDiffusivityMLMG` gain `mlmg_precision="float64" | "float32" | "mixed"` (`mlmg.precision`, `openimpala analyze --precision`, and `estimate_memory(..., precision=)`), combining coordinate/diffusivity non-dimensionalised `amrex::fMultiFab` V-cycles (~185 B/voxel in `float32`, ~235 B/voxel in `mixed`) with outer `float64` fine-grid residual defect correction in `"mixed"` mode to match `float64` accuracy to `< 1e-6` even at nanometre SI voxel spacings
- **Collective MPI-IO `.raw` streaming, parallel plotfiles & checkpoint/restart (`Issues #18, #32, #33`)** — `RawReader` streams per-rank 3D subarrays collectively via `MPI_File_read_all` + `MPI_Type_create_subarray` without allocating a full-volume host buffer (`ImageLoader` / `Diffusion` also gain `.raw` `ParmParse("raw")` support), `plotfile_nfiles=` / `plotfile.nfiles` controls `VisMF::SetNOutFiles` parallel plotfile concurrency, `rev_study(..., resume=True)` / `rev.resume` resumes interrupted REV CSV sweeps deterministically, and `Diffusion` supports `checkpoint.dir` / `checkpoint.restart`
- **HPC & Conda packaging (`Issues #147, #220`)** — added `packaging/conda-forge/` feedstock recipe (`openmpi`, `amrex`, `hypre`, `hdf5`, `libtiff`), `packaging/spack/packages/openimpala/package.py` (`CudaPackage` with `+mpi`, `+openmp`, `+python`, `+cuda` variants), and `cmake/FindHYPRE.cmake` `include/hypre` discovery

See the [v5.2.0 release notes](https://github.com/BASE-Laboratory/OpenImpala/releases/tag/v5.2.0).

## v5.1.0 (2026-11-26)

Matrix-free 3×3 periodic homogenisation (`EffectiveDiffusivityMLMG`) across CPU, MPI,
and CUDA GPUs, plus `BASE-Laboratory` Layer 3 `VolumeProtocol` and `.ome.zarr` polish.

- **Matrix-free periodic homogenisation (`EffectiveDiffusivityMLMG`)** — `effective_diffusivity()` and `rev_study()` now default (`solver="auto"` / `"mlmg"`) to a matrix-free AMReX `MLABecLaplacian` + `GMRESMLMG` periodic cell-problem solver across CPU, MPI, and `openimpala-cuda` GPUs (~3.3× lower peak RAM than HYPRE `FlexGMRES` and full $3\times 3$ periodic homogenisation on CUDA GPUs); HYPRE solvers (`"flexgmres"`, `"pcg"`, `"bicgstab"`, `"gmres"`, `"smg"`, `"pfmg"`) remain available via `solver=`
- **Zero-dependency `VolumeProtocol` & `UnitCalibrationError`** — all high-level solvers accept calibrated `openimpala.VolumeProtocol` and `VolumeSet`-like containers (including `basecoat.Volume` and `basecoat.VolumeSet` with `labels["phase"]`) with zero runtime `basecoat` dependency, converting physical spacing to SI metres (`spacing_in("m")`) and raising `UnitCalibrationError` on uncalibrated volumes unless `voxel_size=` is supplied
- **Lazy OME-Zarr `labels/<label_key>`, SI `[m]` safety & CLI `--label-key`** — phase solvers and `read_image(..., zarr_label_key=...)` inspect OME-Zarr metadata lazily without reading grayscale root chunks, `openimpala analyze / vf / percolation` gain `--label-key` (e.g. `phase`, `phase_lower`, `phase_upper`), and `to_pybamm_parameters()` / `export_bpx_json()` automatically convert calibrated OME-Zarr spatial units to SI metres
- **CUDA wheel linker & packaging fixes** — fixed the `openimpala-cuda` host-linker flag under `AMReX_GPU_RDC=OFF` and ensured `openimpala/protocol.py` is installed in compiled wheels

See the [v5.1.0 release notes](https://github.com/BASE-Laboratory/OpenImpala/releases/tag/v5.1.0).

## v5.0.0 (2026-11-20)

Major API consistency, runtime diagnostics, and JOSS 2026 release.

- **Breaking API clean-up — explicit `phase` parameter** — `volume_fraction()`, `percolation_check()`, `tortuosity()`, `tortuosity_all()`, `effective_diffusivity()`, `connected_components()`, `particle_size_distribution()`, `through_thickness_profile()`, and `rev_study()` now require `phase` explicitly on single-phase calls (eliminating the `phase=0` vs `phase=1` default split across functions; multi-phase `phase_diffusivities={...}` calls continue to require no `phase`)
- **Automatic OpenMPI discovery & loud fallback diagnostics** — compiled Linux wheels embed `$ORIGIN/../../..` ELF `DT_RUNPATH` and preload `pip`/`uv`/Conda `openmpi` libraries automatically (`pip install "openimpala[openmpi]"`), while HPC `module load openmpi` (`LD_LIBRARY_PATH`) retains precedence; if `_core` exists on disk yet fails to load, `import openimpala` now emits a one-time `RuntimeWarning` with exact `dlopen` diagnostics and remediation commands
- **Quiet default AMReX lifecycle** — `AMReX` startup banners, `TinyProfiler` timing tables, and Arena memory summaries are now silenced by default so scripts and notebooks remain clutter-free; pass `oi.Session(verbose=True)` or set `OPENIMPALA_PROFILE=1` to enable profiling output
- **Explicit `downsample_volume()` warnings & tie-breaking** — `downsample_volume()` emits a `UserWarning` when truncating non-divisible trailing slices and adds `tie_break="lowest" | "highest"` for deterministic modal tie resolution
- **Empirically calibrated `estimate_memory()` & wheel analytical V&V** — calibrated `estimate_memory()` against measured `MLMG` vs `HYPRE` peak RAM (`~310` vs `~1,030`–`1,400` B/voxel) and added automated 8-case analytical & cross-backend parity verification on every CI and PyPI wheel build
- **PyBaMM & Faraday BPX parameterisation helpers** — added `.macmullin_number` and `.bruggeman_exponent` properties on `TortuosityResult`, in-memory `to_pybamm_parameters()`, BattINFO-aligned `export_bpx_json()`, and CLI parity flags (`openimpala analyze --downsample --deff --bpx-electrode`), plus root `.zenodo.json` archive metadata

See the [v5.0.0 release notes](https://github.com/BASE-Laboratory/OpenImpala/releases/tag/v5.0.0).

## v4.7.0 (2026-11-19)

Cloud-native OME-Zarr I/O, zero-dependency Otsu segmentation, out-of-core `yt`
plotfile integration, synthetic porous-media ML dataset generators, and JOSS
release polish.

- **Cloud-native OME-NGFF v0.4 Zarr I/O** — `read_zarr_volume()`, `write_zarr_volume()`, `VoxelImage.from_zarr()` / `.to_zarr()`, and transparent `.zarr` store support in `read_image()` and all high-level solvers (`pip install 'openimpala[zarr]'`)
- **Zero-dependency Otsu thresholding** — `calculate_otsu_threshold()` / `binarize_otsu()`, `VoxelImage.from_grayscale_otsu()`, `read_image(..., threshold="otsu")`, and `--threshold otsu` in the `openimpala` CLI
- **High-level AMReX plotfiles & `yt` integration** — `write_plotfile=True` on `tortuosity()`, `tortuosity_all()`, and `effective_diffusivity()` plus `write_amrex_plotfile()` for out-of-core slicing and profiling with `yt` and ParaView
- **Synthetic microstructures & ML surrogate generator (`openimpala.synthetic`)** — `gaussian_blobs()`, `overlapping_spheres()`, `multiphase_electrode()`, `generate_ml_dataset()`, and `openimpala generate-dataset` CLI subcommand
- **Verified benchmark dataset registry** — `datasets.list_datasets()`, `datasets.fetch_example()`, and pinned SHA-256 integrity checks in `datasets.fetch_path()`
- **Discrete & grayscale volume coarsening** — `downsample_volume()` and `VoxelImage.downsample()` with exact majority-vote phase pooling and automatic `(dz, dy, dx)` scaling
- **Zero-dependency CIL & `xarray` ingestion** — pass STFC Core Imaging Library `ImageData` (with automatic `.geometry` voxel pitch extraction), `xarray.DataArray`, `zarr.Array`, or `h5py.Dataset` handles directly to any solver
- **Multi-component periodic homogenisation** — exact per-component pinning in `EffectiveDiffusivityHypre` (CPU/MPI/CUDA) and `_solver.py` eliminating near-singular modes on isolated pore pockets
- **Runtime & packaging hardening** — PEP 561 `py.typed` marker, `OPENIMPALA_BACKEND=auto|cpp|pure` override, `core_load_error` diagnostics in `build_info()`, and graceful pure-Python fallback when `openimpala-cuda` runs on GPU-less login/Colab nodes

See the [v4.7.0 release notes](https://github.com/BASE-Laboratory/OpenImpala/releases/tag/v4.7.0).

## v4.6.0 (2026-04-17)

Feature parity across the Python facade and C++ backends, full 3D field export,
and multi-phase / non-cubic voxel support.

- **3D solution and corrector fields** — `return_field=True` on `tortuosity()` (`result.solution_field`) and `return_fields=True` on `effective_diffusivity()` (`result.corrector_fields`)
- **Python `effective_diffusivity()`** — full symmetric $3\times 3$ homogenisation tensor exposed in the high-level Python API across both C++ HYPRE and pure-Python solvers
- **Multi-phase transport (`phase_diffusivities`)** — arbitrary per-phase conductivity/diffusivity dictionaries in `tortuosity()` and `effective_diffusivity()`
- **Anisotropic & physical `voxel_size`** — scalar or `(dz, dy, dx)` voxel pitches propagated consistently through `tortuosity()`, `specific_surface_area()`, `particle_size_distribution()`, `through_thickness_profile()`, and `rev_study()`
- **Complete microstructural suite in pure Python & C++** — `specific_surface_area` (with Cauchy–Crofton correction), `connected_components`, `particle_size_distribution`, `through_thickness_profile`, and `rev_study`

See the [v4.6.0 release notes](https://github.com/BASE-Laboratory/OpenImpala/releases/tag/v4.6.0).

## v4.5.0 (2026-04-17)

Boundary-condition accuracy upgrade and universal PyPI wheel distribution.

- **Exact half-cell harmonic Dirichlet BCs** — inlet and outlet boundary conditions enforced at outer voxel faces ($z = 0$ and $z = L$) across `TortuosityMLMG`, `TortuosityHypre`, and the pure-Python solver, eliminating the cell-centred $(N-1)/N$ discretisation offset and matching Voigt/Reuss laminates to machine precision
- **`TortuosityMLMG` default fast path** — matrix-free AMReX geometric multigrid is now the default solver across CPU and CUDA backends
- **Universal PyPI fallback wheel** — `pip install openimpala` provides pre-compiled AMReX/HYPRE wheels on Linux `x86_64` alongside a pure-Python SciPy/CuPy wheel for macOS, Windows, ARM64, and MPI-free environments

See the [v4.5.0 release notes](https://github.com/BASE-Laboratory/OpenImpala/releases/tag/v4.5.0).

## v4.0.0 (2026-03-29)

Major release introducing GPU acceleration, matrix-free geometric multigrid,
and C++ kernel modernisation.

- **CUDA GPU acceleration** via `openimpala-cuda` PyPI package
- **`TortuosityMLMG` solver** — matrix-free AMReX geometric multigrid
- **Microstructural parameterisation engine** — SSA, REV study, PSD, connected components
- **Fortran-to-C++ kernel migration** — all compute kernels native C++17 AMReX lambdas

See the [v4.0.0 release notes](https://github.com/BASE-Laboratory/OpenImpala/releases/tag/v4.0.0).

## v3.1.0 (2026-03-10)

- Replaced `pyamrex` dependency with native C++ NumPy ingestion via `VoxelImage`
- Self-contained PyPI wheels — `pip install openimpala` with zero compilation
- Memory-safe workflows: ingest data, free Python array, then solve

## v3.0.0 — v3.0.2

- Python bindings via pybind11
- CMake build system modernisation
- scikit-build-core + cibuildwheel integration
- Multi-phase transport support

## v2.0.0 — v2.1.1

- AMReX upgrade and CI/CD pipeline
- Catch2 test framework integration
- Code coverage with Codecov
- clang-format and clang-tidy enforcement

## v1.0.0 — v1.1.1

- Initial public release
- HYPRE-based tortuosity and effective diffusivity solvers
- TIFF, HDF5, RAW, DAT image readers
- Apptainer container builds
