/** @file CertifiedBounds.H
 *  @brief Variational greyscale transport bounds [J^-, J^+] with exact dual & residual
 * certificates.
 *
 *  Implements the first-order FISTA + separable blur/binning dual-certificate algorithm
 *  for rigorous lower and upper bounds on effective diffusivity / conductivity over the
 *  observation-consistent set Theta = {0 <= theta <= 1 : ||A theta - u||_inf <= eps}.
 */
#ifndef OPENIMPALA_CERTIFIED_BOUNDS_H
#define OPENIMPALA_CERTIFIED_BOUNDS_H

#include <limits>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include <AMReX_Box.H>
#include <AMReX_BoxArray.H>
#include <AMReX_DistributionMapping.H>
#include <AMReX_Geometry.H>
#include <AMReX_GpuContainers.H>
#include <AMReX_MultiFab.H>
#include <AMReX_REAL.H>
#include <AMReX_iMultiFab.H>

#include "Tortuosity.H"
#include "TortuosityHypre.H"
#include "TortuosityMLMG.H"

namespace OpenImpala {

/** @brief Result of a single network solve + Fréchet gradient + inexact-solve slack evaluation. */
struct VariationalEval {
    amrex::Real objective = 0.0;        ///< J(theta) for lower, 1 / J(theta) for upper
    amrex::Real dirichlet_energy = 0.0; ///< Extensive quadratic Dirichlet energy J(theta, v)
    amrex::Real rel_residual = 0.0;     ///< ||L v - b||_2 / ||b||_2
    amrex::Real cert_err = 0.0;         ///< Exact a posteriori certificate slack >= 0
    int solver_iterations = 0;          ///< Inner linear solver iterations
    bool solver_converged = false;      ///< Inner linear solver convergence flag
};

/** @brief Cellwise phase-interpolation law D_p(theta_p) for differentiable transport sensitivity.
 */
enum class SensitivityInterpolation {
    Linear = 0,   ///< Voigt / arithmetic: D(theta) = d_low + (d_high - d_low) * theta
    Harmonic = 1, ///< Reuss / harmonic:   D(theta) = 1 / (theta / d_high + (1 - theta) / d_low)
    SIMP = 2      ///< SIMP penalisation:  D(theta) = d_low + (d_high - d_low) * theta^p
};

/** @brief Result of exact discrete self-adjoint Fréchet sensitivity evaluation. */
struct SensitivityEval {
    amrex::Real effective_diffusivity = 0.0; ///< Effective diffusivity D_eff(theta)
    amrex::Real tortuosity = 0.0;       ///< Bulk density tortuosity d_high * mean(theta) / D_eff
    amrex::Real mean_theta = 0.0;       ///< Domain-averaged clipped indicator mean(theta)
    amrex::Real dirichlet_energy = 0.0; ///< Extensive Dirichlet energy J(theta, v)
    amrex::Real rel_residual = 0.0;     ///< ||L v - b||_2 / ||b||_2
    int solver_iterations = 0;          ///< Linear solver iteration count
    bool solver_converged = false;      ///< Linear solver convergence flag
};

/** @brief Evaluates the Reuss lower-endpoint and Voigt upper-endpoint variational network
 * objectives on unit-spaced fine grids with half-cell outer-face Dirichlet BCs.
 *
 *  Matches the discrete 7-point two-point-flux energy network in ``fo3d.py``:
 *    - ``evalLower``: cellwise harmonic mixture rho_i = theta_i / s1 + (1 - theta_i) / s2,
 *      exact DMP joint-convexity inexact-solver slack.
 *    - ``evalUpper``: cellwise arithmetic mixture a_i = s2 + (s1 - s2) * theta_i,
 *      minimising h(theta) = 1 / J(theta) with 1D Poincaré l1 perturbation slack.
 */
class VariationalNetworkObjective {
public:
    VariationalNetworkObjective(const amrex::Geometry& geom_fine, const amrex::BoxArray& ba_fine,
                                const amrex::DistributionMapping& dm_fine, Direction dir,
                                bool use_hypre = false, SolverType hypre_solver = SolverType::PCG,
                                amrex::Real inner_tol = 1.0e-11, int inner_maxiter = 200,
                                int verbose = 0);

    VariationalNetworkObjective(const VariationalNetworkObjective&) = delete;
    VariationalNetworkObjective& operator=(const VariationalNetworkObjective&) = delete;

    /** @brief Evaluate lower-endpoint objective f(theta) = J_Reuss(theta) and its gradient. */
    VariationalEval evalLower(const amrex::MultiFab& mf_theta, amrex::Real s1, amrex::Real s2,
                              amrex::MultiFab& mf_grad);

    /** @brief Evaluate upper-endpoint objective h(theta) = 1 / J_Voigt(theta) and its gradient. */
    VariationalEval evalUpper(const amrex::MultiFab& mf_theta, amrex::Real s1, amrex::Real s2,
                              amrex::MultiFab& mf_grad);

    /** @brief Evaluate effective diffusivity, bulk tortuosity, and their exact discrete Fréchet
     *  derivatives d(D_eff)/d(theta_p) and d(tau_bulk)/d(theta_p) in a single self-adjoint solve.
     *
     *  Inputs outside ``[0, 1]`` are clamped via ``clip(theta_p, 0, 1)`` with exact chain-rule
     *  zero gradients wherever ``theta_p < 0`` or ``theta_p > 1``.
     *
     *  @param mf_theta          Cellwise phase indicator / density field (1 comp).
     *  @param d_high            Diffusivity at theta = 1 (must be > 0).
     *  @param d_low             Background / contrast diffusivity at theta = 0 (must be > 0).
     *  @param interp            Cellwise interpolation law (Linear, Harmonic, or SIMP).
     *  @param simp_power        SIMP exponent p >= 1 when interp == SIMP.
     *  @param mf_d_deff         Output MultiFab populated with d(D_eff) / d(theta_p).
     *  @param mf_d_tau          Output MultiFab populated with d(tau_bulk) / d(theta_p).
     *  @param mf_potential_out  Optional output MultiFab populated with the potential field v.
     *  @return Scalar transport and solver diagnostics.
     */
    SensitivityEval evalSensitivity(const amrex::MultiFab& mf_theta, amrex::Real d_high,
                                    amrex::Real d_low, SensitivityInterpolation interp,
                                    amrex::Real simp_power, amrex::MultiFab& mf_d_deff,
                                    amrex::MultiFab& mf_d_tau,
                                    amrex::MultiFab* mf_potential_out = nullptr);

    /** @brief Extensive conductance J_uniform = A_perp / N_dir of a unit-conductivity cube. */
    amrex::Real uniformConductance() const {
        return m_j_uniform;
    }

    const amrex::Geometry& unitGeometry() const {
        return m_geom_unit;
    }

    const amrex::GpuArray<amrex::Real, AMREX_SPACEDIM>& axisWeights() const {
        return m_axis_weight;
    }

private:
    const amrex::MultiFab& solveWithConductivity(bool first_eval);

    amrex::Geometry m_geom_unit;
    amrex::BoxArray m_ba;
    amrex::DistributionMapping m_dm;
    Direction m_dir;
    bool m_use_hypre = false;
    SolverType m_hypre_solver = SolverType::PCG;
    amrex::Real m_inner_tol = 1.0e-11;
    int m_inner_maxiter = 200;
    int m_verbose = 0;
    amrex::Real m_j_uniform = 1.0;
    amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> m_axis_weight{AMREX_D_DECL(1.0, 1.0, 1.0)};
    bool m_has_solved = false;

    amrex::MultiFab m_mf_dc;
    std::unique_ptr<TortuosityMLMG> m_mlmg;
    std::unique_ptr<TortuosityHypre> m_hypre;
};

/** @brief Sparse 1-D operator CSR table mirrored to host and GPU device memory. */
struct SparseAxisTable {
    int n_rows = 0;
    int n_cols = 0;
    std::vector<int> h_row_ptr;
    std::vector<int> h_col_idx;
    std::vector<amrex::Real> h_val;
    amrex::Gpu::DeviceVector<int> d_row_ptr;
    amrex::Gpu::DeviceVector<int> d_col_idx;
    amrex::Gpu::DeviceVector<amrex::Real> d_val;
};

/** @brief Distributed matrix-free Kronecker blur + k-cell block-averaging operator
 *  A = A_x (x) A_y (x) A_z and its exact algebraic transpose A^T.
 *
 *  Constructs folded 1-D reflective Gaussian convolution (matching
 *  ``scipy.ndimage.gaussian_filter1d(..., mode="reflect", truncate=4.0)``) followed by
 *  exact k-voxel block averaging, with zero row-mass truncation (``delta = 0``).
 */
class SeparableBlurBinOperator {
public:
    /** @brief Build a 1-D dense row-major matrix (n_coarse x n_fine) for reflective Gaussian blur
     *  on the fine grid followed by ``refinement``-cell block averaging.
     */
    static std::vector<amrex::Real> buildGaussianBinMatrix1D(int n_coarse, int refinement,
                                                             amrex::Real psf_sigma_fine,
                                                             amrex::Real truncate = 4.0);

    SeparableBlurBinOperator(const amrex::Geometry& geom_coarse, const amrex::BoxArray& ba_coarse,
                             const amrex::DistributionMapping& dm_coarse, int refinement = 1,
                             amrex::Real psf_sigma_fine = 0.0, amrex::Real truncate = 4.0);

    /** @brief Construct from explicit 1-D row-major matrices A_x, A_y, A_z (sizes Nc_d x Nf_d). */
    SeparableBlurBinOperator(const amrex::Geometry& geom_coarse, const amrex::BoxArray& ba_coarse,
                             const amrex::DistributionMapping& dm_coarse, int refinement,
                             const std::vector<amrex::Real>& mat_x,
                             const std::vector<amrex::Real>& mat_y,
                             const std::vector<amrex::Real>& mat_z, int ghost_radius_fine = -1);

    SeparableBlurBinOperator(const SeparableBlurBinOperator&) = delete;
    SeparableBlurBinOperator& operator=(const SeparableBlurBinOperator&) = delete;

    /** @brief Apply forward operator mf_out = A * mf_theta (fine -> coarse). */
    void fwd(const amrex::MultiFab& mf_theta, amrex::MultiFab& mf_out) const;

    /** @brief Apply exact algebraic transpose mf_out = A^T * mf_y (coarse -> fine). */
    void adj(const amrex::MultiFab& mf_y, amrex::MultiFab& mf_out) const;

    /** @brief Populate binary mask of fine cells mathematically forced to chi_j = 1 by u - eps. */
    void buildForcedConductingMask(const amrex::MultiFab& mf_lo, amrex::iMultiFab& mf_forced) const;

    const amrex::Geometry& coarseGeometry() const {
        return m_geom_coarse;
    }
    const amrex::Geometry& fineGeometry() const {
        return m_geom_fine;
    }
    const amrex::BoxArray& coarseBoxArray() const {
        return m_ba_coarse;
    }
    const amrex::BoxArray& fineBoxArray() const {
        return m_ba_fine;
    }
    const amrex::DistributionMapping& DistributionMap() const {
        return m_dm;
    }
    int refinement() const {
        return m_refinement;
    }
    long long numCoarseCells() const {
        return m_geom_coarse.Domain().numPts();
    }
    long long numFineCells() const {
        return m_geom_fine.Domain().numPts();
    }

private:
    void initTables(const std::vector<amrex::Real>& mat_x, const std::vector<amrex::Real>& mat_y,
                    const std::vector<amrex::Real>& mat_z, int ghost_radius_fine);

    amrex::Geometry m_geom_coarse;
    amrex::Geometry m_geom_fine;
    amrex::BoxArray m_ba_coarse;
    amrex::BoxArray m_ba_fine;
    amrex::DistributionMapping m_dm;
    int m_refinement = 1;
    int m_ng_fine = 0;
    int m_ng_coarse = 0;

    SparseAxisTable m_fwd_axis[AMREX_SPACEDIM];
    SparseAxisTable m_adj_axis[AMREX_SPACEDIM];

    mutable amrex::MultiFab m_work_fine;
    mutable amrex::MultiFab m_work_coarse;
};

/** @brief Configuration parameters for ``CertifiedBoundsSolver``. */
struct CertifiedBoundsConfig {
    int refinement = 1;               ///< Fine-to-coarse subdivision factor k >= 1
    amrex::Real psf_sigma_fine = 0.0; ///< Gaussian PSF standard deviation in fine voxels
    amrex::Real psf_truncate = 4.0;   ///< Gaussian kernel truncation in units of sigma
    amrex::Real eps = 0.05;           ///< L_inf observation error budget ||A theta - u||_inf
    amrex::Real s1 = 1.0;             ///< Conducting phase normalised diffusivity/conductivity
    amrex::Real sigma_ratio = 1.0e-3; ///< Contrast ratio s2 / s1 (0 => strictly insulating s2=0)
    amrex::Real upper_reg_ratio = 1.0e-4; ///< Regularised s2/s1 for J^+ when sigma_ratio == 0
    int max_fista_iters = 120;            ///< Max outer FISTA iterations per endpoint
    amrex::Real rtol = 1.0e-2;            ///< Relative primal-dual gap stopping tolerance
    int check_every = 20;                 ///< Dual certificate evaluation interval
    amrex::Real inner_tol = 1.0e-11;      ///< Inner linear solver relative residual tolerance
    int inner_maxiter = 200;              ///< Inner linear solver max iterations
    bool use_hypre = false;               ///< Use HYPRE instead of matrix-free AMReX MLMG
    SolverType hypre_solver = SolverType::PCG;
    amrex::Real time_limit = 1.0e9; ///< Wall-clock budget per endpoint (seconds)
    bool compute_lower = true;      ///< Compute certified lower bound J^-
    bool compute_upper = true;      ///< Compute certified upper bound J^+
    int verbose = 0;                ///< Verbosity level (0=silent)
    amrex::Array<amrex::Real, AMREX_SPACEDIM> voxel_size = {
        AMREX_D_DECL(0.0, 0.0, 0.0)}; ///< Optional (dx, dy, dz) override; <=0 uses geom_coarse
};

/** @brief Per-checkpoint FISTA convergence trace entry. */
struct FistaHistoryEntry {
    int iter = 0;
    amrex::Real best_f = 0.0;
    amrex::Real best_lb = 0.0;
    amrex::Real rel_gap = 0.0;
    amrex::Real rel_residual = 0.0;
    amrex::Real elapsed_s = 0.0;
};

/** @brief Detailed primal/dual summary for a single endpoint (lower or upper). */
struct EndpointBoundSummary {
    amrex::Real primal_value = 0.0;        ///< Normalised D_eff/D_0 at best feasible iterate
    amrex::Real certified = 0.0;           ///< Certified normalised bound J^-/s1 or J^+/s1
    amrex::Real extensive_primal = 0.0;    ///< Extensive conductance J at best iterate
    amrex::Real extensive_certified = 0.0; ///< Extensive certified conductance bound
    amrex::Real dual_lb_uncorrected = 0.0; ///< Exact LP dual bound before inner-solver slack
    amrex::Real solver_cert_err = 0.0;     ///< Subtracted inner-solver residual slack
    amrex::Real solver_rel_residual = 0.0; ///< ||L v - b||_2 / ||b||_2 at certificate iterate
    int fista_iters = 0;
    amrex::Real elapsed_s = 0.0;
    std::vector<FistaHistoryEntry> history;
};

/** @brief Certified greyscale transport bounds [J^-, J^+] for a flow direction. */
struct CertifiedBoundsResult {
    Direction direction = Direction::Z;
    bool feasible = true;                    ///< False if Theta_eps(u) is empty (infeasible budget)
    amrex::Real feasibility_violation = 0.0; ///< Residual min_{0<=th<=1} ||(A th - u)_+-eps||_inf
    amrex::Real eps = 0.0;
    int refinement = 1;
    amrex::Real psf_sigma_fine = 0.0;
    amrex::Real s1 = 1.0;
    amrex::Real s2 = 0.0;
    amrex::Real delta_truncation = 0.0;
    amrex::Real j_uniform = 1.0;
    amrex::Real phi_min = 0.0;
    amrex::Real phi_max = 1.0;
    amrex::Real j_lower = 0.0; ///< Certified lower bound on D_eff / D_0 = J / s1
    amrex::Real j_upper = 1.0; ///< Certified upper bound on D_eff / D_0 = J / s1
    amrex::Real tau_lower = 1.0;
    bool tau_upper_finite = false;
    amrex::Real tau_upper = std::numeric_limits<amrex::Real>::infinity();
    EndpointBoundSummary lower;
    EndpointBoundSummary upper;
};

/** @brief Distributed FISTA + L-BFGS-B dual-certificate driver for [J^-(u, eps), J^+(u, eps)]. */
class CertifiedBoundsSolver {
public:
    /** @brief Project fine field ``mf_x0`` onto Theta = {0 <= theta <= 1, lo <= A theta <= hi}
     *  via distributed box-constrained L-BFGS-B on the smooth dual problem.
     */
    static void projectSeparablePolytope(const SeparableBlurBinOperator& sop,
                                         const amrex::MultiFab& mf_x0, const amrex::MultiFab& mf_lo,
                                         const amrex::MultiFab& mf_hi, amrex::MultiFab& mf_theta,
                                         amrex::MultiFab& mf_y, bool use_y_init = false,
                                         int maxiter = 70);

    /** @brief Compute an exact dual lower bound on min_{s in Theta} <c, s> via 4-stage quadratic
     *  penalty homotopy + closed-form dual evaluation (valid for any approximate multiplier y).
     */
    static amrex::Real separableExactDualLB(const SeparableBlurBinOperator& sop,
                                            const amrex::MultiFab& mf_c,
                                            const amrex::MultiFab& mf_theta_ref,
                                            const amrex::MultiFab& mf_lo,
                                            const amrex::MultiFab& mf_hi, amrex::MultiFab& mf_y,
                                            bool use_y_init = false, int maxiter_per_stage = 140);

    /** @brief Compute certified lower and upper effective-diffusivity bounds for ``mf_u`` in ``[0,
     * 1]``, optionally with spatially varying error budget ``mf_eps_map`` and Danskin subgradients.
     *
     *  @param geom_coarse              Coarse grid geometry.
     *  @param ba_coarse                Coarse grid BoxArray.
     *  @param dm_coarse                MPI DistributionMapping.
     *  @param mf_u                     Coarse greyscale field u in [0, 1] (1 comp).
     *  @param dir                      Flow axis (X, Y, or Z).
     *  @param cfg                      Certification parameters.
     *  @param mf_theta_lower_out       Optional fine MultiFab filled with worst-case theta^-.
     *  @param mf_theta_upper_out       Optional fine MultiFab filled with best-case theta^+.
     *  @param mf_eps_map               Optional coarse MultiFab of voxelwise eps_I >= 0.
     *  @param mf_d_j_lower_d_u_out     Optional coarse MultiFab filled with d(j_lower)/d(u_I).
     *  @param mf_d_j_lower_d_eps_out   Optional coarse MultiFab filled with d(j_lower)/d(eps_I).
     *  @param mf_d_j_upper_d_u_out     Optional coarse MultiFab filled with d(j_upper)/d(u_I).
     *  @param mf_d_j_upper_d_eps_out   Optional coarse MultiFab filled with d(j_upper)/d(eps_I).
     *  @return Certified bounds summary.
     */
    static CertifiedBoundsResult
    certify(const amrex::Geometry& geom_coarse, const amrex::BoxArray& ba_coarse,
            const amrex::DistributionMapping& dm_coarse, const amrex::MultiFab& mf_u, Direction dir,
            const CertifiedBoundsConfig& cfg, amrex::MultiFab* mf_theta_lower_out = nullptr,
            amrex::MultiFab* mf_theta_upper_out = nullptr,
            const amrex::MultiFab* mf_eps_map = nullptr,
            amrex::MultiFab* mf_d_j_lower_d_u_out = nullptr,
            amrex::MultiFab* mf_d_j_lower_d_eps_out = nullptr,
            amrex::MultiFab* mf_d_j_upper_d_u_out = nullptr,
            amrex::MultiFab* mf_d_j_upper_d_eps_out = nullptr);
};

} // namespace OpenImpala

#endif // OPENIMPALA_CERTIFIED_BOUNDS_H
