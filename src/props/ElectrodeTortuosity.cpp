/** @file ElectrodeTortuosity.cpp
 *  @brief Matrix-free AMReX MLMG solver for blocking-electrode / reaction-source tortuosity.
 */

#include "ElectrodeTortuosity.H"
#include "FloodFill.H"
#include "SingleLevelGMRESMLMG.H"

#include <algorithm>
#include <array>
#include <cmath>
#include <filesystem>
#include <iomanip>
#include <limits>
#include <memory>
#include <vector>

#include <AMReX_Array.H>
#include <AMReX_BLassert.H>
#include <AMReX_Box.H>
#include <AMReX_CoordSys.H>
#include <AMReX_GMRES_MLMG.H>
#include <AMReX_Gpu.H>
#include <AMReX_GpuContainers.H>
#include <AMReX_GpuLaunch.H>
#include <AMReX_GpuQualifiers.H>
#include <AMReX_IntVect.H>
#include <AMReX_MLABecLaplacian.H>
#include <AMReX_MLMG.H>
#include <AMReX_MultiFab.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_ParmParse.H>
#include <AMReX_PlotFileUtil.H>
#include <AMReX_Print.H>
#include <AMReX_RealBox.H>
#include <AMReX_Reduce.H>
#include <AMReX_Vector.H>

namespace OpenImpala {

namespace detail {

inline amrex::Geometry makeElectrodeGeometry(const amrex::Geometry& geom, Direction dir,
                                             bool normalize_by_hdir) {
    const int idir = static_cast<int>(dir);
    const amrex::Real h_ref = normalize_by_hdir ? geom.CellSize(idir) : amrex::Real(1.0);
    amrex::RealBox rb({AMREX_D_DECL(0.0, 0.0, 0.0)},
                      {AMREX_D_DECL(geom.ProbLength(0) / h_ref, geom.ProbLength(1) / h_ref,
                                    geom.ProbLength(2) / h_ref)});
    amrex::Array<int, AMREX_SPACEDIM> is_per{
        AMREX_D_DECL(geom.isPeriodic(0), geom.isPeriodic(1), geom.isPeriodic(2))};
    is_per[idir] = 0;
    return amrex::Geometry(geom.Domain(), &rb, amrex::CoordSys::cartesian, is_per.data());
}

inline void configureAnisotropicLPInfo(amrex::LPInfo& lp_info, const amrex::Geometry& geom) {
    const amrex::Real h[3] = {geom.CellSize(0), geom.CellSize(1), geom.CellSize(2)};
    int d_max = 0;
    if (h[1] > h[d_max]) {
        d_max = 1;
    }
    if (h[2] > h[d_max]) {
        d_max = 2;
    }
    const int d1 = (d_max + 1) % 3;
    const int d2 = (d_max + 2) % 3;
    const amrex::Real h_perp_max = std::max(h[d1], h[d2]);
    if (h_perp_max > 0.0 && h[d_max] >= 1.8 * h_perp_max) {
        const int sc_levs =
            std::max(1, static_cast<int>(std::llround(std::log2(h[d_max] / h_perp_max))));
        lp_info.setSemicoarsening(true);
        lp_info.setSemicoarseningDirection(d_max);
        lp_info.setMaxSemicoarseningLevel(sc_levs);
    }
}

} // namespace detail

ElectrodeTortuosity::ElectrodeTortuosity(const amrex::Geometry& geom, const amrex::BoxArray& ba,
                                         const amrex::DistributionMapping& dm,
                                         const amrex::iMultiFab& mf_phase_input, amrex::Real vf,
                                         int phase, Direction dir, bool inlet_is_lo,
                                         const std::string& resultspath, int verbose,
                                         bool write_plotfile, amrex::Real eps, int maxiter,
                                         int max_coarsening_level,
                                         const std::map<int, amrex::Real>& phase_coeffs,
                                         MLMGPrecision precision, ElectrodeSourceMode source_mode)
    : m_geom(detail::makeElectrodeGeometry(geom, dir, false)), m_ba(ba), m_dm(dm),
      m_mf_phase(ba, dm, 1, 1), m_phase(phase), m_vf_input(vf), m_dir(dir),
      m_inlet_is_lo(inlet_is_lo), m_resultspath(resultspath), m_write_plotfile(write_plotfile),
      m_verbose(verbose), m_eps(eps), m_maxiter(maxiter),
      m_max_coarsening_level(max_coarsening_level), m_precision(precision),
      m_source_mode(source_mode), m_mf_solution(ba, dm, 1, 1), m_mf_open_mask(ba, dm, 1, 1),
      m_mf_diff_coeff(ba, dm, 1, 1), m_mf_source_weight(ba, dm, 1, 0) {
    m_mf_phase.setVal(0);
    amrex::Copy(m_mf_phase, mf_phase_input, 0, 0, 1, 0);
    m_mf_phase.FillBoundary(m_geom.periodicity());
    m_mf_solution.setVal(0.0);
    m_mf_source_weight.setVal(0.0);

    amrex::ParmParse pp_mlmg("mlmg");
    pp_mlmg.query("eps", m_eps);
    pp_mlmg.query("maxiter", m_maxiter);
    pp_mlmg.query("max_coarsening_level", m_max_coarsening_level);
    pp_mlmg.query("use_gmres", m_use_gmres);
    pp_mlmg.query("gmres_restart", m_gmres_restart);
    std::string prec_str;
    if (pp_mlmg.query("precision", prec_str)) {
        m_precision = parseMLMGPrecision(prec_str);
    }

    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(m_eps > 0.0, "Solver tolerance must be positive");
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(m_maxiter > 0, "Max iterations must be positive");
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(m_gmres_restart > 0, "GMRES restart length must be positive");

    if (!phase_coeffs.empty()) {
        for (const auto& kv : phase_coeffs) {
            AMREX_ALWAYS_ASSERT_WITH_MESSAGE(kv.second >= 0.0,
                                             "Phase diffusivities must be non-negative");
            m_phase_coeff_map[kv.first] = kv.second;
        }
        m_is_multi_phase = true;
    } else {
        amrex::ParmParse pp_tort("tortuosity");
        amrex::Vector<int> active_phases_vec;
        amrex::Vector<amrex::Real> phase_diffs_vec;
        pp_tort.queryarr("active_phases", active_phases_vec);
        pp_tort.queryarr("phase_diffusivities", phase_diffs_vec);
        if (!active_phases_vec.empty() && !phase_diffs_vec.empty()) {
            AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
                active_phases_vec.size() == phase_diffs_vec.size(),
                "tortuosity.active_phases and tortuosity.phase_diffusivities must have the same "
                "length");
            for (size_t idx = 0; idx < active_phases_vec.size(); ++idx) {
                AMREX_ALWAYS_ASSERT_WITH_MESSAGE(phase_diffs_vec[idx] >= 0.0,
                                                 "Phase diffusivities must be non-negative");
                m_phase_coeff_map[active_phases_vec[idx]] = phase_diffs_vec[idx];
            }
            m_is_multi_phase = true;
        } else {
            m_phase_coeff_map[m_phase] = 1.0;
            m_is_multi_phase = false;
        }
    }

    m_max_diff_coeff = 0.0;
    for (const auto& kv : m_phase_coeff_map) {
        if (kv.second > m_max_diff_coeff) {
            m_max_diff_coeff = kv.second;
        }
    }
    if (m_max_diff_coeff <= 0.0) {
        m_max_diff_coeff = 1.0;
    }

    buildFieldsAndMasks();
}

void ElectrodeTortuosity::buildFieldsAndMasks() {
    m_mf_diff_coeff.setVal(0.0);
    if (m_is_multi_phase) {
        int max_pid = 0;
        for (const auto& kv : m_phase_coeff_map) {
            max_pid = std::max(max_pid, kv.first);
        }
        amrex::Gpu::DeviceVector<amrex::Real> d_lut(max_pid + 1, 0.0);
        amrex::Gpu::HostVector<amrex::Real> h_lut(max_pid + 1, 0.0);
        for (const auto& kv : m_phase_coeff_map) {
            if (kv.first >= 0) {
                h_lut[kv.first] = kv.second;
            }
        }
        amrex::Gpu::copy(amrex::Gpu::hostToDevice, h_lut.begin(), h_lut.end(), d_lut.begin());
        const amrex::Real* lut_ptr = d_lut.data();
        const int lut_size = max_pid + 1;

        for (amrex::MFIter mfi(m_mf_diff_coeff, amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi) {
            const amrex::Box& bx = mfi.growntilebox();
            const auto dca = m_mf_diff_coeff.array(mfi);
            const auto pa = m_mf_phase.const_array(mfi);
            amrex::ParallelFor(bx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
                const int pid = pa(i, j, k, 0);
                dca(i, j, k, 0) = (pid >= 0 && pid < lut_size) ? lut_ptr[pid] : 0.0;
            });
        }
    } else {
        const int target_phase = m_phase;
        for (amrex::MFIter mfi(m_mf_diff_coeff, amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi) {
            const amrex::Box& bx = mfi.growntilebox();
            const auto dca = m_mf_diff_coeff.array(mfi);
            const auto pa = m_mf_phase.const_array(mfi);
            amrex::ParallelFor(bx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
                dca(i, j, k, 0) = (pa(i, j, k, 0) == target_phase) ? 1.0 : 0.0;
            });
        }
    }
    m_mf_diff_coeff.FillBoundary(m_geom.periodicity());

    // Build binary traversable mask (D_p > 0) WITH dead-end pore tips preserved.
    amrex::iMultiFab mf_traversable(m_ba, m_dm, 1, 1);
    mf_traversable.setVal(0);
    for (amrex::MFIter mfi(mf_traversable, amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        const amrex::Box& bx = mfi.growntilebox();
        const auto ta = mf_traversable.array(mfi);
        const auto dca = m_mf_diff_coeff.const_array(mfi);
        amrex::ParallelFor(bx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
            ta(i, j, k, 0) = (dca(i, j, k, 0) > 0.0) ? 1 : 0;
        });
    }
    mf_traversable.FillBoundary(m_geom.periodicity());

    const int idir = static_cast<int>(m_dir);
    amrex::Vector<amrex::IntVect> lo_seeds;
    amrex::Vector<amrex::IntVect> hi_seeds;
    collectBoundarySeeds(mf_traversable, 1, idir, m_geom, lo_seeds, hi_seeds);

    const auto& sep_seeds = m_inlet_is_lo ? lo_seeds : hi_seeds;
    const auto& cc_seeds = m_inlet_is_lo ? hi_seeds : lo_seeds;

    m_mf_open_mask.setVal(FLOOD_INACTIVE);
    if (!sep_seeds.empty()) {
        parallelFloodFill(m_mf_open_mask, mf_traversable, 1, sep_seeds, m_geom, m_verbose);
    }
    m_mf_open_mask.FillBoundary(m_geom.periodicity());

    amrex::iMultiFab mf_cc_mask(m_ba, m_dm, 1, 1);
    mf_cc_mask.setVal(FLOOD_INACTIVE);
    if (!sep_seeds.empty() && !cc_seeds.empty()) {
        parallelFloodFill(mf_cc_mask, mf_traversable, 1, cc_seeds, m_geom, m_verbose);
    }

    amrex::ReduceOps<amrex::ReduceOpSum, amrex::ReduceOpSum, amrex::ReduceOpSum> count_op;
    amrex::ReduceData<amrex::Long, amrex::Long, amrex::Long> count_data(count_op);
    using CountTuple = amrex::GpuTuple<amrex::Long, amrex::Long, amrex::Long>;

    for (amrex::MFIter mfi(m_mf_open_mask, amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        const amrex::Box& bx = mfi.tilebox();
        const auto trav = mf_traversable.const_array(mfi);
        const auto opm = m_mf_open_mask.const_array(mfi);
        const auto ccm = mf_cc_mask.const_array(mfi);
        count_op.eval(bx, count_data, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
            const amrex::Long is_trav = (trav(i, j, k, 0) != 0) ? amrex::Long(1) : amrex::Long(0);
            const amrex::Long is_open =
                (opm(i, j, k, 0) == FLOOD_ACTIVE) ? amrex::Long(1) : amrex::Long(0);
            const amrex::Long is_thru =
                (is_open != 0 && ccm(i, j, k, 0) == FLOOD_ACTIVE) ? amrex::Long(1) : amrex::Long(0);
            return CountTuple{is_trav, is_open, is_thru};
        });
    }

    auto ct = count_data.value();
    amrex::Long counts[3] = {amrex::get<0>(ct), amrex::get<1>(ct), amrex::get<2>(ct)};
    amrex::ParallelDescriptor::ReduceLongSum(counts, 3);

    const amrex::Real n_tot = static_cast<amrex::Real>(m_geom.Domain().numPts());
    m_open_cells = static_cast<long long>(counts[1]);
    m_total_vf = (n_tot > 0.0) ? (static_cast<amrex::Real>(counts[0]) / n_tot) : 0.0;
    m_open_vf = (n_tot > 0.0) ? (static_cast<amrex::Real>(counts[1]) / n_tot) : 0.0;
    m_through_vf = (n_tot > 0.0) ? (static_cast<amrex::Real>(counts[2]) / n_tot) : 0.0;
    m_dead_end_vf = std::max<amrex::Real>(0.0, m_open_vf - m_through_vf);

    // Build normalised spatial reaction source weights w_tilde (mean over Omega_open == 1)
    m_mf_source_weight.setVal(0.0);
    m_has_active_source = false;
    if (m_open_cells > 0) {
        if (m_source_mode == ElectrodeSourceMode::PoreVolume) {
            for (amrex::MFIter mfi(m_mf_source_weight, amrex::TilingIfNotGPU()); mfi.isValid();
                 ++mfi) {
                const amrex::Box& bx = mfi.tilebox();
                const auto sw = m_mf_source_weight.array(mfi);
                const auto opm = m_mf_open_mask.const_array(mfi);
                amrex::ParallelFor(bx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
                    sw(i, j, k, 0) = (opm(i, j, k, 0) == FLOOD_ACTIVE) ? 1.0 : 0.0;
                });
            }
            m_has_active_source = true;
        } else {
            const amrex::Geometry geom_nd = detail::makeElectrodeGeometry(m_geom, m_dir, true);
            const amrex::Box dom = geom_nd.Domain();
            const amrex::Real h0 = geom_nd.CellSize(0);
            const amrex::Real h1 = geom_nd.CellSize(1);
            const amrex::Real h2 = geom_nd.CellSize(2);
            const amrex::Real vol_cell = h0 * h1 * h2;
            const amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> face_area{
                AMREX_D_DECL(vol_cell / h0, vol_cell / h1, vol_cell / h2)};
            const amrex::GpuArray<int, AMREX_SPACEDIM> is_per{
                AMREX_D_DECL(geom_nd.isPeriodic(0), geom_nd.isPeriodic(1), geom_nd.isPeriodic(2))};

            amrex::ReduceOps<amrex::ReduceOpSum> w_op;
            amrex::ReduceData<amrex::Real> w_data(w_op);
            using TupleW = amrex::GpuTuple<amrex::Real>;

            for (amrex::MFIter mfi(m_mf_source_weight, amrex::TilingIfNotGPU()); mfi.isValid();
                 ++mfi) {
                const amrex::Box& bx = mfi.tilebox();
                const auto sw = m_mf_source_weight.array(mfi);
                const auto opm = m_mf_open_mask.const_array(mfi);
                const auto trav = mf_traversable.const_array(mfi);
                w_op.eval(bx, w_data, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
                    if (opm(i, j, k, 0) != FLOOD_ACTIVE) {
                        sw(i, j, k, 0) = 0.0;
                        return TupleW{0.0};
                    }
                    amrex::Real w_loc = 0.0;
                    const int offsets[6][3] = {{-1, 0, 0}, {1, 0, 0},  {0, -1, 0},
                                               {0, 1, 0},  {0, 0, -1}, {0, 0, 1}};
                    for (int nb = 0; nb < 6; ++nb) {
                        const int axis = nb / 2;
                        const int ni = i + offsets[nb][0];
                        const int nj = j + offsets[nb][1];
                        const int nk = k + offsets[nb][2];
                        const int coords[3] = {ni, nj, nk};
                        const bool inside =
                            (is_per[axis] != 0) || (coords[axis] >= dom.smallEnd(axis) &&
                                                    coords[axis] <= dom.bigEnd(axis));
                        if (inside && trav(ni, nj, nk, 0) == 0) {
                            w_loc += face_area[axis];
                        }
                    }
                    sw(i, j, k, 0) = w_loc;
                    return TupleW{w_loc};
                });
            }
            amrex::Real sum_raw_w = amrex::get<0>(w_data.value());
            amrex::ParallelDescriptor::ReduceRealSum(sum_raw_w);
            if (sum_raw_w > 0.0) {
                const amrex::Real norm_factor = static_cast<amrex::Real>(m_open_cells) / sum_raw_w;
                m_mf_source_weight.mult(norm_factor, 0, 1, 0);
                m_has_active_source = true;
            }
        }
    }
}

bool ElectrodeTortuosity::solveFloat64() {
    const int idir = static_cast<int>(m_dir);
    const amrex::Geometry geom_nd = detail::makeElectrodeGeometry(m_geom, m_dir, true);
    const amrex::Box& domain = geom_nd.Domain();
    const amrex::Real n_dir = static_cast<amrex::Real>(domain.length(idir));
    const amrex::Real src_nd = 1.0 / (n_dir * n_dir);
    const amrex::Real d_scale = (m_max_diff_coeff > 0.0) ? m_max_diff_coeff : 1.0;
    const amrex::Real inv_d_scale = 1.0 / d_scale;

    amrex::LPInfo lp_info;
    lp_info.setMaxCoarseningLevel(m_max_coarsening_level);
    detail::configureAnisotropicLPInfo(lp_info, geom_nd);
    amrex::MLABecLaplacian op({geom_nd}, {m_ba}, {m_dm}, lp_info);
    op.setMaxOrder(2);

    std::array<amrex::LinOpBCType, AMREX_SPACEDIM> lo_bc{};
    std::array<amrex::LinOpBCType, AMREX_SPACEDIM> hi_bc{};
    for (int d = 0; d < AMREX_SPACEDIM; ++d) {
        if (d == idir) {
            lo_bc[d] = m_inlet_is_lo ? amrex::LinOpBCType::Dirichlet : amrex::LinOpBCType::Neumann;
            hi_bc[d] = m_inlet_is_lo ? amrex::LinOpBCType::Neumann : amrex::LinOpBCType::Dirichlet;
        } else if (geom_nd.isPeriodic(d)) {
            lo_bc[d] = amrex::LinOpBCType::Periodic;
            hi_bc[d] = amrex::LinOpBCType::Periodic;
        } else {
            lo_bc[d] = amrex::LinOpBCType::Neumann;
            hi_bc[d] = amrex::LinOpBCType::Neumann;
        }
    }
    op.setDomainBC(lo_bc, hi_bc);
    m_mf_solution.setVal(0.0);
    op.setLevelBC(0, nullptr);
    op.setScalars(src_nd, 1.0);

    amrex::MultiFab acoef(m_ba, m_dm, 1, 0);
    amrex::MultiFab rhs(m_ba, m_dm, 1, 0);
    for (amrex::MFIter mfi(acoef, amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        const amrex::Box& bx = mfi.tilebox();
        const auto a = acoef.array(mfi);
        const auto r = rhs.array(mfi);
        const auto mask = m_mf_open_mask.const_array(mfi);
        const auto sw = m_mf_source_weight.const_array(mfi);
        amrex::ParallelFor(bx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
            const bool active = (mask(i, j, k, 0) != 0);
            a(i, j, k, 0) = active ? 0.0 : 1.0;
            r(i, j, k, 0) = active ? (src_nd * sw(i, j, k, 0)) : 0.0;
        });
    }
    op.setACoeffs(0, acoef);

    amrex::Array<amrex::MultiFab, AMREX_SPACEDIM> bcoefs;
    for (int d = 0; d < AMREX_SPACEDIM; ++d) {
        bcoefs[d].define(amrex::convert(m_ba, amrex::IntVect::TheDimensionVector(d)), m_dm, 1, 0);
        const auto shift = amrex::IntVect::TheDimensionVector(d);
        const bool per_d = geom_nd.isPeriodic(d);
        for (amrex::MFIter mfi(bcoefs[d], amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi) {
            const auto b = bcoefs[d].array(mfi);
            const auto dc = m_mf_diff_coeff.const_array(mfi);
            const auto mask = m_mf_open_mask.const_array(mfi);
            amrex::ParallelFor(mfi.tilebox(), [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
                amrex::IntVect hi(i, j, k), lo = hi - shift;
                if (!per_d) {
                    if (!domain.contains(lo)) {
                        lo = hi;
                    }
                    if (!domain.contains(hi)) {
                        hi = lo;
                    }
                }
                const amrex::Real left = dc(lo) * inv_d_scale;
                const amrex::Real right = dc(hi) * inv_d_scale;
                b(i, j, k) = (mask(lo) && mask(hi) && (left + right > 0.0))
                                 ? (2.0 * left * right / (left + right))
                                 : 0.0;
            });
        }
    }
    op.setBCoeffs(0, amrex::GetArrOfConstPtrs(bcoefs));

    const amrex::Real rhs_norm_inf = std::max<amrex::Real>(rhs.norm0(), 1.0e-30);
    const amrex::Real rhs_norm_2 = std::max<amrex::Real>(rhs.norm2(), 1.0e-30);

    amrex::MLMG mlmg(op);
    mlmg.setMaxIter(m_maxiter);
    mlmg.setVerbose(m_verbose);
    mlmg.setBottomVerbose(0);
    mlmg.setThrowException(true);

    amrex::Real res_norm = -1.0;
    try {
        if (m_use_gmres) {
            amrex::GMRESMLMG gmres(mlmg);
            gmres.getGMRES().setRestartLength(m_gmres_restart);
            gmres.setMaxIters(m_maxiter);
            if (m_verbose > 1) {
                gmres.setVerbose(m_verbose - 1);
            }
            gmres.getGMRES().setVerbose(m_verbose);
            gmres.solve({&m_mf_solution}, {&rhs}, m_eps, m_eps * rhs_norm_2);
            res_norm = gmres.getResidualNorm();
            m_num_iterations = gmres.getNumIters();
            m_converged = (gmres.getGMRES().getStatus() == 0);
        } else {
            res_norm = mlmg.solve({&m_mf_solution}, {&rhs}, m_eps, m_eps * rhs_norm_inf);
            m_num_iterations = mlmg.getNumIters();
            m_converged = true;
        }
    } catch (const std::exception& e) {
        if (m_verbose >= 0 && amrex::ParallelDescriptor::IOProcessor()) {
            amrex::Print() << "ElectrodeTortuosity: MLMG solver failed: " << e.what() << std::endl;
        }
        m_converged = false;
    }

    const amrex::Real ref_norm = m_use_gmres ? rhs_norm_2 : rhs_norm_inf;
    m_final_res_norm = (res_norm >= 0.0 && ref_norm > 0.0) ? (res_norm / ref_norm) : res_norm;
    m_mf_solution.FillBoundary(m_geom.periodicity());
    return m_converged;
}

bool ElectrodeTortuosity::solveFloat32() {
    const int idir = static_cast<int>(m_dir);
    const amrex::Geometry geom_nd = detail::makeElectrodeGeometry(m_geom, m_dir, true);
    const amrex::Box& domain = geom_nd.Domain();
    const float n_dir = static_cast<float>(domain.length(idir));
    const float src_nd = 1.0f / (n_dir * n_dir);
    const amrex::Real d_scale = (m_max_diff_coeff > 0.0) ? m_max_diff_coeff : 1.0;
    const amrex::Real inv_d_scale = 1.0 / d_scale;

    amrex::LPInfo lp_info;
    lp_info.setMaxCoarseningLevel(m_max_coarsening_level);
    detail::configureAnisotropicLPInfo(lp_info, geom_nd);
    amrex::MLABecLaplacianT<amrex::fMultiFab> op_f({geom_nd}, {m_ba}, {m_dm}, lp_info);
    op_f.setMaxOrder(2);

    std::array<amrex::LinOpBCType, AMREX_SPACEDIM> lo_bc{};
    std::array<amrex::LinOpBCType, AMREX_SPACEDIM> hi_bc{};
    for (int d = 0; d < AMREX_SPACEDIM; ++d) {
        if (d == idir) {
            lo_bc[d] = m_inlet_is_lo ? amrex::LinOpBCType::Dirichlet : amrex::LinOpBCType::Neumann;
            hi_bc[d] = m_inlet_is_lo ? amrex::LinOpBCType::Neumann : amrex::LinOpBCType::Dirichlet;
        } else if (geom_nd.isPeriodic(d)) {
            lo_bc[d] = amrex::LinOpBCType::Periodic;
            hi_bc[d] = amrex::LinOpBCType::Periodic;
        } else {
            lo_bc[d] = amrex::LinOpBCType::Neumann;
            hi_bc[d] = amrex::LinOpBCType::Neumann;
        }
    }
    op_f.setDomainBC(lo_bc, hi_bc);
    op_f.setLevelBC(0, nullptr);
    op_f.setScalars(src_nd, 1.0f);

    amrex::fMultiFab sol_f(m_ba, m_dm, 1, 1);
    sol_f.setVal(0.0f);
    amrex::fMultiFab acoef_f(m_ba, m_dm, 1, 0);
    amrex::fMultiFab rhs_f(m_ba, m_dm, 1, 0);
    for (amrex::MFIter mfi(acoef_f, amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        const amrex::Box& bx = mfi.tilebox();
        const auto a = acoef_f.array(mfi);
        const auto r = rhs_f.array(mfi);
        const auto mask = m_mf_open_mask.const_array(mfi);
        const auto sw = m_mf_source_weight.const_array(mfi);
        amrex::ParallelFor(bx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
            const bool active = (mask(i, j, k, 0) != 0);
            a(i, j, k, 0) = active ? 0.0f : 1.0f;
            r(i, j, k, 0) = active ? static_cast<float>(src_nd * sw(i, j, k, 0)) : 0.0f;
        });
    }
    op_f.setACoeffs(0, acoef_f);

    amrex::Array<amrex::fMultiFab, AMREX_SPACEDIM> bcoefs_f;
    for (int d = 0; d < AMREX_SPACEDIM; ++d) {
        bcoefs_f[d].define(amrex::convert(m_ba, amrex::IntVect::TheDimensionVector(d)), m_dm, 1, 0);
        const auto shift = amrex::IntVect::TheDimensionVector(d);
        const bool per_d = geom_nd.isPeriodic(d);
        for (amrex::MFIter mfi(bcoefs_f[d], amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi) {
            const auto b = bcoefs_f[d].array(mfi);
            const auto dc = m_mf_diff_coeff.const_array(mfi);
            const auto mask = m_mf_open_mask.const_array(mfi);
            amrex::ParallelFor(mfi.tilebox(), [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
                amrex::IntVect hi(i, j, k), lo = hi - shift;
                if (!per_d) {
                    if (!domain.contains(lo)) {
                        lo = hi;
                    }
                    if (!domain.contains(hi)) {
                        hi = lo;
                    }
                }
                const amrex::Real left = dc(lo) * inv_d_scale;
                const amrex::Real right = dc(hi) * inv_d_scale;
                b(i, j, k) = (mask(lo) && mask(hi) && (left + right > 0.0))
                                 ? static_cast<float>(2.0 * left * right / (left + right))
                                 : 0.0f;
            });
        }
    }
    op_f.setBCoeffs(0, amrex::GetArrOfConstPtrs(bcoefs_f));

    const float eps_f = std::max(static_cast<float>(m_eps), 5.0e-6f);
    const float rhs_norm_inf =
        std::max(src_nd * static_cast<float>(m_mf_source_weight.norm0()), 1.0e-30f);
    const float rhs_norm_2 =
        std::max(src_nd * static_cast<float>(m_mf_source_weight.norm2()), 1.0e-30f);

    amrex::MLMGT<amrex::fMultiFab> mlmg_f(op_f);
    mlmg_f.setMaxIter(m_maxiter);
    mlmg_f.setVerbose(m_verbose);
    mlmg_f.setBottomVerbose(0);
    mlmg_f.setThrowException(true);

    float res_norm_f = -1.0f;
    try {
        if (m_use_gmres) {
            SingleLevelGMRESMLMG gmres_f(mlmg_f, m_ba, m_dm);
            gmres_f.getGMRES().setRestartLength(m_gmres_restart);
            gmres_f.setMaxIters(m_maxiter);
            if (m_verbose > 1) {
                gmres_f.setVerbose(m_verbose - 1);
            }
            gmres_f.getGMRES().setVerbose(m_verbose);
            gmres_f.solve(sol_f, rhs_f, eps_f, eps_f * rhs_norm_2);
            res_norm_f = gmres_f.getResidualNorm();
            m_num_iterations = gmres_f.getNumIters();
            m_converged = (gmres_f.getGMRES().getStatus() == 0);
        } else {
            res_norm_f = mlmg_f.solve({&sol_f}, {&rhs_f}, eps_f, eps_f * rhs_norm_inf);
            m_num_iterations = mlmg_f.getNumIters();
            m_converged = true;
        }
    } catch (const std::exception& e) {
        if (m_verbose >= 0 && amrex::ParallelDescriptor::IOProcessor()) {
            amrex::Print() << "ElectrodeTortuosity(float32): MLMG solver failed: " << e.what()
                           << std::endl;
        }
        m_converged = false;
    }

    m_mf_solution.setVal(0.0);
    for (amrex::MFIter mfi(m_mf_solution, amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        const amrex::Box& bx = mfi.tilebox();
        const auto sd = m_mf_solution.array(mfi);
        const auto sf = sol_f.const_array(mfi);
        amrex::ParallelFor(bx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
            sd(i, j, k, 0) = static_cast<amrex::Real>(sf(i, j, k, 0));
        });
    }
    m_mf_solution.FillBoundary(m_geom.periodicity());
    const float ref_norm_f = m_use_gmres ? rhs_norm_2 : rhs_norm_inf;
    m_final_res_norm = (res_norm_f >= 0.0f && ref_norm_f > 0.0f)
                           ? static_cast<amrex::Real>(res_norm_f / ref_norm_f)
                           : static_cast<amrex::Real>(res_norm_f);
    return m_converged;
}

bool ElectrodeTortuosity::solveMixed() {
    const int idir = static_cast<int>(m_dir);
    const amrex::Geometry geom_nd = detail::makeElectrodeGeometry(m_geom, m_dir, true);
    const amrex::Box& domain = geom_nd.Domain();
    const amrex::Real n_dir = static_cast<amrex::Real>(domain.length(idir));
    const amrex::Real src_nd = 1.0 / (n_dir * n_dir);
    const amrex::Real d_scale = (m_max_diff_coeff > 0.0) ? m_max_diff_coeff : 1.0;
    const amrex::Real inv_d_scale = 1.0 / d_scale;

    std::array<amrex::LinOpBCType, AMREX_SPACEDIM> lo_bc{};
    std::array<amrex::LinOpBCType, AMREX_SPACEDIM> hi_bc{};
    for (int d = 0; d < AMREX_SPACEDIM; ++d) {
        if (d == idir) {
            lo_bc[d] = m_inlet_is_lo ? amrex::LinOpBCType::Dirichlet : amrex::LinOpBCType::Neumann;
            hi_bc[d] = m_inlet_is_lo ? amrex::LinOpBCType::Neumann : amrex::LinOpBCType::Dirichlet;
        } else if (geom_nd.isPeriodic(d)) {
            lo_bc[d] = amrex::LinOpBCType::Periodic;
            hi_bc[d] = amrex::LinOpBCType::Periodic;
        } else {
            lo_bc[d] = amrex::LinOpBCType::Neumann;
            hi_bc[d] = amrex::LinOpBCType::Neumann;
        }
    }

    m_mf_solution.setVal(0.0);

    amrex::LPInfo lp_fine;
    lp_fine.setMaxCoarseningLevel(0);
    amrex::MLABecLaplacian op_fine_d({geom_nd}, {m_ba}, {m_dm}, lp_fine);
    op_fine_d.setMaxOrder(2);
    op_fine_d.setDomainBC(lo_bc, hi_bc);
    op_fine_d.setLevelBC(0, nullptr);
    op_fine_d.setScalars(src_nd, 1.0);

    amrex::LPInfo lp_mg;
    lp_mg.setMaxCoarseningLevel(m_max_coarsening_level);
    detail::configureAnisotropicLPInfo(lp_mg, geom_nd);
    amrex::MLABecLaplacianT<amrex::fMultiFab> op_mg_f({geom_nd}, {m_ba}, {m_dm}, lp_mg);
    op_mg_f.setMaxOrder(2);
    op_mg_f.setDomainBC(lo_bc, hi_bc);
    op_mg_f.setLevelBC(0, nullptr);
    op_mg_f.setScalars(static_cast<float>(src_nd), 1.0f);

    amrex::MultiFab rhs_d(m_ba, m_dm, 1, 0);
    {
        amrex::MultiFab acoef_d(m_ba, m_dm, 1, 0);
        amrex::fMultiFab acoef_f(m_ba, m_dm, 1, 0);
        for (amrex::MFIter mfi(acoef_d, amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi) {
            const amrex::Box& bx = mfi.tilebox();
            const auto ad = acoef_d.array(mfi);
            const auto af = acoef_f.array(mfi);
            const auto rd = rhs_d.array(mfi);
            const auto mask = m_mf_open_mask.const_array(mfi);
            const auto sw = m_mf_source_weight.const_array(mfi);
            amrex::ParallelFor(bx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
                const bool act = (mask(i, j, k, 0) != 0);
                ad(i, j, k, 0) = act ? 0.0 : 1.0;
                af(i, j, k, 0) = act ? 0.0f : 1.0f;
                rd(i, j, k, 0) = act ? (src_nd * sw(i, j, k, 0)) : 0.0;
            });
        }
        op_fine_d.setACoeffs(0, acoef_d);
        op_mg_f.setACoeffs(0, acoef_f);

        amrex::Array<amrex::MultiFab, AMREX_SPACEDIM> bcoefs_d;
        amrex::Array<amrex::fMultiFab, AMREX_SPACEDIM> bcoefs_f;
        for (int d = 0; d < AMREX_SPACEDIM; ++d) {
            const auto face_ba = amrex::convert(m_ba, amrex::IntVect::TheDimensionVector(d));
            bcoefs_d[d].define(face_ba, m_dm, 1, 0);
            bcoefs_f[d].define(face_ba, m_dm, 1, 0);
            const auto shift = amrex::IntVect::TheDimensionVector(d);
            const bool per_d = geom_nd.isPeriodic(d);
            for (amrex::MFIter mfi(bcoefs_d[d], amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi) {
                const auto bd = bcoefs_d[d].array(mfi);
                const auto bf = bcoefs_f[d].array(mfi);
                const auto dc = m_mf_diff_coeff.const_array(mfi);
                const auto mask = m_mf_open_mask.const_array(mfi);
                amrex::ParallelFor(
                    mfi.tilebox(), [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
                        amrex::IntVect hi(i, j, k), lo = hi - shift;
                        if (!per_d) {
                            if (!domain.contains(lo)) {
                                lo = hi;
                            }
                            if (!domain.contains(hi)) {
                                hi = lo;
                            }
                        }
                        const amrex::Real left = dc(lo) * inv_d_scale;
                        const amrex::Real right = dc(hi) * inv_d_scale;
                        const amrex::Real val = (mask(lo) && mask(hi) && (left + right > 0.0))
                                                    ? (2.0 * left * right / (left + right))
                                                    : 0.0;
                        bd(i, j, k) = val;
                        bf(i, j, k) = static_cast<float>(val);
                    });
            }
        }
        op_fine_d.setBCoeffs(0, amrex::GetArrOfConstPtrs(bcoefs_d));
        op_mg_f.setBCoeffs(0, amrex::GetArrOfConstPtrs(bcoefs_f));
    }

    amrex::MultiFab res_d(m_ba, m_dm, 1, 0);
    amrex::fMultiFab rhs_f(m_ba, m_dm, 1, 0);
    amrex::fMultiFab cor_f(m_ba, m_dm, 1, 1);

    const amrex::Real rhs_norm_inf = std::max<amrex::Real>(rhs_d.norm0(), 1.0e-30);
    const amrex::Real rhs_norm_2 = std::max<amrex::Real>(rhs_d.norm2(), 1.0e-30);
    const amrex::Real tol_abs_2 = m_eps * rhs_norm_2;
    const amrex::Real tol_abs_inf = m_eps * rhs_norm_inf;

    amrex::MLMG mlmg_fine_d(op_fine_d);
    mlmg_fine_d.setVerbose(0);

    amrex::MLMGT<amrex::fMultiFab> mlmg_f(op_mg_f);
    mlmg_f.setMaxIter(m_maxiter);
    mlmg_f.setVerbose(m_verbose > 1 ? m_verbose - 1 : 0);
    mlmg_f.setBottomVerbose(0);
    mlmg_f.setThrowException(true);

    std::unique_ptr<SingleLevelGMRESMLMG> gmres_f;
    if (m_use_gmres) {
        gmres_f = std::make_unique<SingleLevelGMRESMLMG>(mlmg_f, m_ba, m_dm);
        gmres_f->getGMRES().setRestartLength(m_gmres_restart);
        gmres_f->setMaxIters(std::min(m_maxiter, 60));
        gmres_f->setVerbose(m_verbose > 1 ? m_verbose - 1 : 0);
        gmres_f->getGMRES().setVerbose(m_verbose > 1 ? m_verbose - 1 : 0);
    }

    int total_iters = 0;
    amrex::Real cur_res = 0.0;
    amrex::Real r0_norm = -1.0;
    m_converged = false;

    constexpr int max_outer = 10;
    constexpr float inner_rel_tol = 1.0e-4f;

    try {
        for (int outer = 0; outer <= max_outer; ++outer) {
            mlmg_fine_d.compResidual({&res_d}, {&m_mf_solution}, {&rhs_d});
            cur_res = m_use_gmres ? res_d.norm2() : res_d.norm0();
            const amrex::Real abs_target = m_use_gmres ? tol_abs_2 : tol_abs_inf;
            if (r0_norm < 0.0) {
                r0_norm = cur_res;
            }
            if (cur_res <= std::max(abs_target, m_eps * r0_norm)) {
                m_converged = true;
                break;
            }
            if (outer == max_outer || total_iters >= m_maxiter) {
                break;
            }

            const amrex::Real scale_r = res_d.norm0();
            if (scale_r <= 0.0) {
                m_converged = true;
                break;
            }
            const amrex::Real inv_scale_r = 1.0 / scale_r;
            for (amrex::MFIter mfi(rhs_f, amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi) {
                const amrex::Box& bx = mfi.tilebox();
                const auto rf = rhs_f.array(mfi);
                const auto rd = res_d.const_array(mfi);
                amrex::ParallelFor(bx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
                    rf(i, j, k, 0) = static_cast<float>(rd(i, j, k, 0) * inv_scale_r);
                });
            }
            cor_f.setVal(0.0f);

            const int rem = std::max(1, m_maxiter - total_iters);
            if (m_use_gmres) {
                gmres_f->setMaxIters(std::min(rem, 60));
                gmres_f->solve(cor_f, rhs_f, inner_rel_tol, 0.0f);
                total_iters += gmres_f->getNumIters();
            } else {
                mlmg_f.setMaxIter(std::min(rem, 60));
                mlmg_f.solve({&cor_f}, {&rhs_f}, inner_rel_tol, 0.0f);
                total_iters += mlmg_f.getNumIters();
            }

            for (amrex::MFIter mfi(m_mf_solution, amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi) {
                const amrex::Box& bx = mfi.tilebox();
                const auto sd = m_mf_solution.array(mfi);
                const auto cf = cor_f.const_array(mfi);
                amrex::ParallelFor(bx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
                    sd(i, j, k, 0) += scale_r * static_cast<amrex::Real>(cf(i, j, k, 0));
                });
            }
            m_mf_solution.FillBoundary(m_geom.periodicity());
        }
    } catch (const std::exception& e) {
        if (m_verbose >= 0 && amrex::ParallelDescriptor::IOProcessor()) {
            amrex::Print() << "ElectrodeTortuosity(mixed): MLMG solver failed: " << e.what()
                           << std::endl;
        }
        cur_res = -1.0;
        m_converged = false;
    }

    m_num_iterations = total_iters;
    const amrex::Real ref_norm = m_use_gmres ? rhs_norm_2 : rhs_norm_inf;
    m_final_res_norm = (cur_res >= 0.0 && ref_norm > 0.0) ? (cur_res / ref_norm) : cur_res;
    m_mf_solution.FillBoundary(m_geom.periodicity());
    return m_converged;
}

bool ElectrodeTortuosity::solve() {
    BL_PROFILE("ElectrodeTortuosity::solve");

    m_mf_open_mask.FillBoundary(m_geom.periodicity());
    m_mf_diff_coeff.FillBoundary(m_geom.periodicity());

    bool ok = false;
    switch (m_precision) {
    case MLMGPrecision::Float32:
        ok = solveFloat32();
        break;
    case MLMGPrecision::Mixed:
        ok = solveMixed();
        break;
    case MLMGPrecision::Float64:
    default:
        ok = solveFloat64();
        break;
    }

    if (m_write_plotfile && ok) {
        const std::string side = m_inlet_is_lo ? "lo" : "hi";
        writeSolutionPlotfile("electrode_tortuosity_" + side + "_" +
                              std::to_string(static_cast<int>(m_dir)));
    }
    return ok;
}

void ElectrodeTortuosity::writeSolutionPlotfile(const std::string& prefix) const {
    if (m_resultspath.empty()) {
        return;
    }
    const std::filesystem::path out_dir = std::filesystem::path(m_resultspath) / prefix;
    amrex::Vector<std::string> varnames{"reaction_potential"};
    amrex::WriteSingleLevelPlotfile(out_dir.string(), m_mf_solution, varnames, m_geom, 0.0, 0);
}

amrex::Real ElectrodeTortuosity::value(bool refresh) {
    if (!m_first_call && !refresh) {
        return m_value;
    }
    m_first_call = false;

    if (m_open_cells <= 0 || m_open_vf <= std::numeric_limits<amrex::Real>::epsilon() ||
        !m_has_active_source) {
        m_mf_solution.setVal(0.0);
        m_converged = true;
        m_num_iterations = 0;
        m_final_res_norm = 0.0;
        m_deff = 0.0;
        m_value = std::numeric_limits<amrex::Real>::infinity();
        return m_value;
    }

    const bool ok = solve();
    if (!ok) {
        m_deff = std::numeric_limits<amrex::Real>::quiet_NaN();
        m_value = std::numeric_limits<amrex::Real>::quiet_NaN();
        return m_value;
    }

    amrex::ReduceOps<amrex::ReduceOpSum> u_op;
    amrex::ReduceData<amrex::Real> u_data(u_op);
    using Tuple1 = amrex::GpuTuple<amrex::Real>;

    for (amrex::MFIter mfi(m_mf_solution, amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        const amrex::Box& bx = mfi.tilebox();
        const auto ua = m_mf_solution.const_array(mfi);
        const auto mask = m_mf_open_mask.const_array(mfi);
        const auto sw = m_mf_source_weight.const_array(mfi);
        u_op.eval(bx, u_data, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
            return Tuple1{(mask(i, j, k, 0) != 0) ? (sw(i, j, k, 0) * ua(i, j, k, 0))
                                                  : amrex::Real(0.0)};
        });
    }
    amrex::Real sum_u = amrex::get<0>(u_data.value());
    amrex::ParallelDescriptor::ReduceRealSum(sum_u);

    const amrex::Real mean_u = sum_u / static_cast<amrex::Real>(m_open_cells);
    const int n_dir = m_geom.Domain().length(static_cast<int>(m_dir));
    const amrex::Real u_1d_disc = discreteUniformMeanPotential(n_dir);
    const amrex::Real d_scale = (m_max_diff_coeff > 0.0) ? m_max_diff_coeff : 1.0;
    const amrex::Real d_ref = m_is_multi_phase ? d_scale : 1.0;

    if (!(mean_u > 0.0) || !std::isfinite(mean_u)) {
        m_deff = 0.0;
        m_value = std::numeric_limits<amrex::Real>::infinity();
        return m_value;
    }

    m_deff = d_scale * m_open_vf * (u_1d_disc / mean_u);
    m_value = (d_ref / d_scale) * (mean_u / u_1d_disc);

    if (m_verbose > 0 && amrex::ParallelDescriptor::IOProcessor()) {
        amrex::Print() << "  ElectrodeTortuosity (" << (m_inlet_is_lo ? "lo" : "hi")
                       << "): tau_echem=" << std::fixed << std::setprecision(8) << m_value
                       << ", open_vf=" << m_open_vf << ", dead_end_vf=" << m_dead_end_vf
                       << ", iterations=" << m_num_iterations << std::endl;
    }
    return m_value;
}

} // namespace OpenImpala
