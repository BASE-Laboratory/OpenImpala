/** @file TortuosityMLMG.H
 *  @brief Matrix-free voxel diffusion solver using AMReX MLMG.
 *
 *  Conductance vanishes at the interface between active and inactive voxels.
 *  Exterior Dirichlet faces are half a cell away from the nearest unknown.
 */
#ifndef TortuosityMLMG_H
#define TortuosityMLMG_H

#include <string>

#include <AMReX.H>
#include <AMReX_BoxArray.H>
#include <AMReX_DistributionMapping.H>
#include <AMReX_Geometry.H>
#include <AMReX_MultiFab.H>
#include <AMReX_iMultiFab.H>

#include "TortuositySolverBase.H"

namespace OpenImpala {

/** @brief Computes tortuosity using AMReX's native matrix-free MLMG solver.
 *
 *  Solves div(D * grad(phi)) = 0 with Dirichlet BCs at inlet/outlet
 *  and zero-flux Neumann on lateral faces.  The diffusion coefficient D
 *  is set per-cell from the phase map (harmonic-mean face averaging is
 *  handled internally by AMReX's MLABecLaplacian operator).
 *
 *  Inherits from TortuositySolverBase which provides shared infrastructure:
 *  phase preconditioning, diffusion coefficient field construction,
 *  activity mask generation, flux integration, and tortuosity calculation.
 */
class TortuosityMLMG : public TortuositySolverBase {

public:
    /** @brief Construct a new MLMG tortuosity solver.
     *
     *  @param geom            AMReX Geometry defining the domain.
     *  @param ba              AMReX BoxArray defining grid patch layout.
     *  @param dm              AMReX DistributionMapping for processor assignment.
     *  @param mf_phase_input  Input iMultiFab of phase IDs (1 component, >=1 ghost).
     *  @param vf              Total volume fraction of the target phase (reference).
     *  @param phase           Phase ID to solve for.
     *  @param dir             Flow direction (X, Y, or Z).
     *  @param resultspath     Output directory for results files.
     *  @param vlo             Dirichlet potential at inlet face. Default 0.0.
     *  @param vhi             Dirichlet potential at outlet face. Default 1.0.
     *  @param verbose         Verbosity level (0=silent). Default 0.
     *  @param write_plotfile  Write AMReX plotfile of solution. Default false.
     *  @param eps             Solver relative tolerance. Default 1e-8.
     *  @param maxiter         Max V-cycles before giving up. Default 200.
     *  @param max_coarsening_level  Deepest MG level. Default 30 (i.e. unlimited
     *                               in practice — bounded by the grid).
     *  @param phase_coeffs          Optional multi-phase diffusivity map {phase_id -> D_i}.
     *  @param precision             MLMG V-cycle precision mode (Float64, Float32, or Mixed).
     *
     *  Explicit params are the starting values; a ``[mlmg]`` block in the inputs
     *  file (``mlmg.eps``, ``mlmg.maxiter``, ``mlmg.max_coarsening_level``,
     *  ``mlmg.use_gmres``, ``mlmg.gmres_restart``) can still override at runtime.
     */
    TortuosityMLMG(const amrex::Geometry& geom, const amrex::BoxArray& ba,
                   const amrex::DistributionMapping& dm, const amrex::iMultiFab& mf_phase_input,
                   const amrex::Real vf, const int phase, const OpenImpala::Direction dir,
                   const std::string& resultspath, const amrex::Real vlo = 0.0,
                   const amrex::Real vhi = 1.0, int verbose = 0, bool write_plotfile = false,
                   amrex::Real eps = 1.0e-8, int maxiter = 200, int max_coarsening_level = 30,
                   const std::map<int, amrex::Real>& phase_coeffs = {},
                   MLMGPrecision precision = MLMGPrecision::Float64);

    /** @brief Construct an MLMG solver directly from a continuous diffusivity MultiFab. */
    TortuosityMLMG(const amrex::Geometry& geom, const amrex::BoxArray& ba,
                   const amrex::DistributionMapping& dm, const amrex::MultiFab& mf_diff_coeff_input,
                   const OpenImpala::Direction dir, const std::string& resultspath = ".",
                   const amrex::Real vlo = 0.0, const amrex::Real vhi = 1.0, int verbose = 0,
                   bool write_plotfile = false, amrex::Real eps = 1.0e-8, int maxiter = 200,
                   int max_coarsening_level = 30, MLMGPrecision precision = MLMGPrecision::Float64,
                   bool all_positive_active = true);

    ~TortuosityMLMG() override = default;

    // Non-copyable
    TortuosityMLMG(const TortuosityMLMG&) = delete;
    TortuosityMLMG& operator=(const TortuosityMLMG&) = delete;

    /** @brief Solve the masked voxel equations and populate m_mf_solution. */
    bool solve() override;

    MLMGPrecision getPrecision() const {
        return m_precision;
    }
    void setSolverTolerance(amrex::Real eps) {
        if (eps > 0.0) {
            m_eps = eps;
        }
    }
    void setMaxIterations(int maxiter) {
        if (maxiter > 0) {
            m_maxiter = maxiter;
        }
    }
    void setUseGMRES(bool use_gmres) {
        m_use_gmres = use_gmres;
    }

    // Public for CUDA __device__ lambda compatibility
    bool solveFloat64();
    bool solveFloat32();
    bool solveMixed();
    void initializeLinearRampSolution();
    void applyBoundaryGhostValues();

private:
    amrex::Real m_eps = 1.0e-8;
    int m_maxiter = 200;
    int m_max_coarsening_level = 30;
    bool m_use_gmres = true;
    int m_gmres_restart = 24;
    MLMGPrecision m_precision = MLMGPrecision::Float64;
    bool m_has_solution = false;
};

} // namespace OpenImpala

#endif // TortuosityMLMG_H
