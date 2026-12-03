/** @file ElectrodeTortuosity.H
 *  @brief Blocking-electrode / reaction-source tortuosity solver (symmetric-cell EIS / Newman TLM).
 *
 *  Solves the steady-state volumetric reaction-diffusion / low-frequency blocking-electrode
 *  impedance problem (Landesfeind et al., J. Electrochem. Soc. 163 (2016) A1373; Nguyen et al.,
 *  npj Comput. Mater. 6 (2020) 123):
 *
 *      -div(D grad u) = s   in Omega_open,
 *      u = 0                on Gamma_sep  (open separator face, half-cell Dirichlet),
 *      d_n u = 0            on Gamma_cc   (blocking current collector) and pore-solid walls,
 *
 *  on the 6-connected cluster Omega_open reachable from the separator face alone, capturing both
 *  through-pores and blind / dead-end pore branches that participate in electrochemical charging.
 */
#ifndef OPENIMPALA_ELECTRODE_TORTUOSITY_H
#define OPENIMPALA_ELECTRODE_TORTUOSITY_H

#include <map>
#include <string>

#include <AMReX.H>
#include <AMReX_BoxArray.H>
#include <AMReX_DistributionMapping.H>
#include <AMReX_Geometry.H>
#include <AMReX_MultiFab.H>
#include <AMReX_iMultiFab.H>

#include "SolverConfig.H"
#include "Tortuosity.H"

namespace OpenImpala {

/** @brief Spatial weighting of electrochemical reaction / capacitive charging source in Omega_open.
 */
enum class ElectrodeSourceMode {
    PoreVolume = 0,   ///< Uniform source per open pore voxel (volumetric depletion limit)
    InterfaceArea = 1 ///< Weighted by reactive solid-pore face area (Nguyen et al. 2020 EIS TLM)
};

/** @brief Parse ``"pore_volume"`` or ``"interface_area"`` string into ``ElectrodeSourceMode``. */
inline ElectrodeSourceMode parseElectrodeSourceMode(const std::string& mode_str) {
    if (mode_str == "pore_volume" || mode_str == "volume" || mode_str == "volumetric") {
        return ElectrodeSourceMode::PoreVolume;
    }
    if (mode_str == "interface_area" || mode_str == "interface" || mode_str == "surface_area" ||
        mode_str == "surface") {
        return ElectrodeSourceMode::InterfaceArea;
    }
    amrex::Abort("Invalid electrode source mode '" + mode_str +
                 "': expected 'pore_volume' or 'interface_area'");
    return ElectrodeSourceMode::PoreVolume;
}

/** @brief Matrix-free AMReX MLMG solver for blocking-electrode tortuosity (tau_{e-chem}). */
class ElectrodeTortuosity {
public:
    /** @brief Construct a blocking-electrode tortuosity solver on a segmented phase field.
     *
     *  @param geom                  AMReX Geometry defining the physical domain.
     *  @param ba                    AMReX BoxArray defining patch decomposition.
     *  @param dm                    AMReX DistributionMapping for MPI rank assignment.
     *  @param mf_phase_input        Input iMultiFab of integer phase IDs (1 comp, >=1 ghost).
     *  @param vf                    Reference volume fraction (<=0 auto-computes from phase map).
     *  @param phase                 Target conducting phase ID when phase_coeffs is empty.
     *  @param dir                   Through-plane electrode axis (X, Y, or Z).
     *  @param inlet_is_lo           True if open separator is at the low domain face, false for hi.
     *  @param resultspath           Output directory for optional plotfiles.
     *  @param verbose               Verbosity level (0=silent).
     *  @param write_plotfile        Write AMReX plotfile of potential field when true.
     *  @param eps                   Relative linear solver tolerance.
     *  @param maxiter               Maximum MLMG / GMRES iterations.
     *  @param max_coarsening_level  Maximum multigrid coarsening depth.
     *  @param phase_coeffs          Optional multi-phase diffusivity map {phase_id -> D_i}.
     *  @param precision             MLMG V-cycle precision mode (Float64, Float32, or Mixed).
     *  @param source_mode           Spatial reaction weighting (PoreVolume or InterfaceArea).
     */
    ElectrodeTortuosity(const amrex::Geometry& geom, const amrex::BoxArray& ba,
                        const amrex::DistributionMapping& dm,
                        const amrex::iMultiFab& mf_phase_input, amrex::Real vf, int phase,
                        Direction dir, bool inlet_is_lo = true,
                        const std::string& resultspath = ".", int verbose = 0,
                        bool write_plotfile = false, amrex::Real eps = 1.0e-9, int maxiter = 200,
                        int max_coarsening_level = 30,
                        const std::map<int, amrex::Real>& phase_coeffs = {},
                        MLMGPrecision precision = MLMGPrecision::Float64,
                        ElectrodeSourceMode source_mode = ElectrodeSourceMode::PoreVolume);

    ElectrodeTortuosity(const ElectrodeTortuosity&) = delete;
    ElectrodeTortuosity& operator=(const ElectrodeTortuosity&) = delete;

    /** @brief Compute (or return cached) dimensionless blocking-electrode tortuosity tau_{e-chem}.
     *
     *  @param refresh  Re-run the PDE solve even if cached.
     *  @return Blocking-electrode tortuosity (>= 0, inf if no open pore reaches separator).
     */
    amrex::Real value(bool refresh = false);

    /** @brief Effective blocking-electrode diffusivity D_eff^{e-chem} = eps_open * D_ref / tau. */
    amrex::Real effectiveDiffusivity() {
        if (m_first_call) {
            value();
        }
        return m_deff;
    }

    /** @brief Volume fraction of traversable cells 6-connected to the open separator face. */
    amrex::Real openVolumeFraction() const {
        return m_open_vf;
    }

    /** @brief Volume fraction of traversable cells spanning both separator and collector faces. */
    amrex::Real throughVolumeFraction() const {
        return m_through_vf;
    }

    /** @brief Volume fraction of blind / dead-end pores reachable from separator only. */
    amrex::Real deadEndVolumeFraction() const {
        return m_dead_end_vf;
    }

    /** @brief Total geometric volume fraction of all traversable cells (D_p > 0). */
    amrex::Real totalVolumeFraction() const {
        return m_total_vf;
    }

    /** @brief True if the open separator boundary is on the low domain face. */
    bool inletIsLo() const {
        return m_inlet_is_lo;
    }

    /** @brief Active spatial reaction source weighting mode. */
    ElectrodeSourceMode sourceMode() const {
        return m_source_mode;
    }

    Direction direction() const {
        return m_dir;
    }

    int getSolverIterations() const {
        return m_num_iterations;
    }

    amrex::Real getSolverResidual() const {
        return m_final_res_norm;
    }

    bool getSolverConverged() const {
        return m_converged;
    }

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

    const amrex::MultiFab& getSolutionField() const {
        return m_mf_solution;
    }

    const amrex::iMultiFab& getOpenMask() const {
        return m_mf_open_mask;
    }

    /** @brief Exact discrete 1-D uniform-slab average u_bar = 1/3 + 1/(6 N_dir^2). */
    static amrex::Real discreteUniformMeanPotential(int n_dir) {
        const amrex::Real nd = static_cast<amrex::Real>(n_dir);
        return (1.0 / 3.0) + (1.0 / (6.0 * nd * nd));
    }

    // Public for CUDA __device__ lambda launch compatibility
    void buildFieldsAndMasks();
    bool solve();
    bool solveFloat64();
    bool solveFloat32();
    bool solveMixed();

private:
    void writeSolutionPlotfile(const std::string& prefix) const;

    amrex::Geometry m_geom;
    amrex::BoxArray m_ba;
    amrex::DistributionMapping m_dm;
    amrex::iMultiFab m_mf_phase;
    int m_phase = 1;
    amrex::Real m_vf_input = 0.0;
    Direction m_dir = Direction::Z;
    bool m_inlet_is_lo = true;
    std::string m_resultspath;
    bool m_write_plotfile = false;
    int m_verbose = 0;

    amrex::Real m_eps = 1.0e-9;
    int m_maxiter = 200;
    int m_max_coarsening_level = 30;
    bool m_use_gmres = true;
    int m_gmres_restart = 24;
    MLMGPrecision m_precision = MLMGPrecision::Float64;
    ElectrodeSourceMode m_source_mode = ElectrodeSourceMode::PoreVolume;

    bool m_is_multi_phase = false;
    std::map<int, amrex::Real> m_phase_coeff_map;
    amrex::Real m_max_diff_coeff = 1.0;

    amrex::Real m_total_vf = 0.0;
    amrex::Real m_open_vf = 0.0;
    amrex::Real m_through_vf = 0.0;
    amrex::Real m_dead_end_vf = 0.0;
    long long m_open_cells = 0;
    bool m_has_active_source = false;

    bool m_first_call = true;
    bool m_converged = false;
    int m_num_iterations = 0;
    amrex::Real m_final_res_norm = 0.0;
    amrex::Real m_value = 0.0;
    amrex::Real m_deff = 0.0;

    amrex::MultiFab m_mf_solution;
    amrex::iMultiFab m_mf_open_mask;
    amrex::MultiFab m_mf_diff_coeff;
    amrex::MultiFab m_mf_source_weight;
};

} // namespace OpenImpala

#endif // OPENIMPALA_ELECTRODE_TORTUOSITY_H
