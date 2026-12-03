/** @file tV54SensitivityAndElectrode.cpp
 *  @brief V&V tests for v5.4 differentiable sensitivity and blocking-electrode tortuosity.
 */

#include "CertifiedBounds.H"
#include "ElectrodeTortuosity.H"
#include "TortuosityMLMG.H"

#include <AMReX.H>
#include <AMReX_BoxArray.H>
#include <AMReX_CoordSys.H>
#include <AMReX_DistributionMapping.H>
#include <AMReX_Geometry.H>
#include <AMReX_GpuLaunch.H>
#include <AMReX_MultiFab.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_RealBox.H>
#include <AMReX_Reduce.H>
#include <AMReX_iMultiFab.H>

#include <HYPRE.h>

#include <cmath>
#include <filesystem>
#include <map>
#include <stdexcept>
#include <string>

namespace test_v54 {

void requireTrue(bool cond, const std::string& msg) {
    if (!cond) {
        amrex::Abort("tV54SensitivityAndElectrode FAILED: " + msg);
    }
}

amrex::Real dotMultiFab(const amrex::MultiFab& a, const amrex::MultiFab& b) {
    amrex::ReduceOps<amrex::ReduceOpSum> rop;
    amrex::ReduceData<amrex::Real> rdata(rop);
    using Tuple1 = amrex::GpuTuple<amrex::Real>;
    for (amrex::MFIter mfi(a, amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        const amrex::Box& bx = mfi.tilebox();
        const auto aa = a.const_array(mfi);
        const auto ba = b.const_array(mfi);
        rop.eval(bx, rdata, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
            return Tuple1{aa(i, j, k, 0) * ba(i, j, k, 0)};
        });
    }
    amrex::Real val = amrex::get<0>(rdata.value());
    amrex::ParallelDescriptor::ReduceRealSum(val);
    return val;
}

void testSensitivityFiniteDifference() {
    const int n = 8;
    amrex::Box domain(amrex::IntVect(0, 0, 0), amrex::IntVect(n - 1, n - 1, n - 1));
    amrex::RealBox rb({AMREX_D_DECL(0.0, 0.0, 0.0)},
                      {AMREX_D_DECL(8.0 * 50.0e-9, 8.0 * 50.0e-9, 8.0 * 75.0e-9)});
    amrex::Array<int, AMREX_SPACEDIM> is_per{AMREX_D_DECL(0, 0, 0)};
    amrex::Geometry geom(domain, &rb, amrex::CoordSys::cartesian, is_per.data());

    amrex::BoxArray ba(domain);
    ba.maxSize(4);
    amrex::DistributionMapping dm(ba);

    amrex::MultiFab mf_theta(ba, dm, 1, 0);
    amrex::MultiFab mf_eta(ba, dm, 1, 0);
    amrex::MultiFab mf_plus(ba, dm, 1, 0);
    amrex::MultiFab mf_minus(ba, dm, 1, 0);
    amrex::MultiFab mf_g_deff(ba, dm, 1, 0);
    amrex::MultiFab mf_g_tau(ba, dm, 1, 0);
    amrex::MultiFab mf_pot(ba, dm, 1, 0);
    amrex::MultiFab mf_dummy1(ba, dm, 1, 0);
    amrex::MultiFab mf_dummy2(ba, dm, 1, 0);

    // 1. Analytical uniform theta == 1 check
    mf_theta.setVal(1.0);
    {
        OpenImpala::VariationalNetworkObjective net_u(geom, ba, dm, OpenImpala::Direction::Z, false,
                                                      OpenImpala::SolverType::PCG, 1.0e-13, 300, 0);
        const amrex::Real d1 = 2.0e-10;
        const amrex::Real d0 = 2.0e-12;
        const auto ev =
            net_u.evalSensitivity(mf_theta, d1, d0, OpenImpala::SensitivityInterpolation::Linear,
                                  3.0, mf_g_deff, mf_g_tau, &mf_pot);
        requireTrue(ev.solver_converged, "Uniform sensitivity solve did not converge");
        requireTrue(std::abs(ev.effective_diffusivity - d1) < 1.0e-11 * d1,
                    "Uniform D_eff != d_high");
        requireTrue(std::abs(ev.tortuosity - 1.0) < 1.0e-11, "Uniform tortuosity != 1.0");
        amrex::MultiFab mf_ones(ba, dm, 1, 0);
        mf_ones.setVal(1.0);
        const amrex::Real sum_g_deff = dotMultiFab(mf_g_deff, mf_ones);
        const amrex::Real sum_g_tau = dotMultiFab(mf_g_tau, mf_ones);
        requireTrue(std::abs(sum_g_deff - (d1 - d0)) < 1.0e-10 * d1,
                    "Sum of d(D_eff)/d(theta) != d_high - d_low at theta=1");
        requireTrue(std::abs(sum_g_tau - (d0 / d1)) < 1.0e-10,
                    "Sum of d(tau)/d(theta) != d_low / d_high at theta=1");
    }

    // 2. Smooth 3D interior field: central finite-difference directional derivative check
    for (amrex::MFIter mfi(mf_theta, amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        const amrex::Box& bx = mfi.tilebox();
        const auto th = mf_theta.array(mfi);
        const auto et = mf_eta.array(mfi);
        amrex::ParallelFor(bx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
            const amrex::Real x = (static_cast<amrex::Real>(i) + 0.5) / 8.0;
            const amrex::Real y = (static_cast<amrex::Real>(j) + 0.5) / 8.0;
            const amrex::Real z = (static_cast<amrex::Real>(k) + 0.5) / 8.0;
            th(i, j, k, 0) =
                0.50 + 0.30 * std::sin(3.1 * x + 1.7 * y) * std::cos(2.3 * z - 0.4 * x);
            et(i, j, k, 0) = std::cos(2.0 * x - 1.3 * y + 2.9 * z);
        });
    }

    const amrex::Real delta = 1.0e-6;
    for (amrex::MFIter mfi(mf_plus, amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        const amrex::Box& bx = mfi.tilebox();
        const auto th = mf_theta.const_array(mfi);
        const auto et = mf_eta.const_array(mfi);
        const auto tp = mf_plus.array(mfi);
        const auto tm = mf_minus.array(mfi);
        amrex::ParallelFor(bx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
            tp(i, j, k, 0) = th(i, j, k, 0) + delta * et(i, j, k, 0);
            tm(i, j, k, 0) = th(i, j, k, 0) - delta * et(i, j, k, 0);
        });
    }

    const OpenImpala::SensitivityInterpolation laws[3] = {
        OpenImpala::SensitivityInterpolation::Linear,
        OpenImpala::SensitivityInterpolation::Harmonic, OpenImpala::SensitivityInterpolation::SIMP};

    for (int idx = 0; idx < 3; ++idx) {
        const bool use_hypre = (idx == 1);
        OpenImpala::VariationalNetworkObjective net(geom, ba, dm, OpenImpala::Direction::Z,
                                                    use_hypre, OpenImpala::SolverType::PCG, 1.0e-13,
                                                    400, 0);
        const amrex::Real d1 = 1.5;
        const amrex::Real d0 = 0.05;
        const auto ev0 = net.evalSensitivity(mf_theta, d1, d0, laws[idx], 3.0, mf_g_deff, mf_g_tau);
        const auto evp = net.evalSensitivity(mf_plus, d1, d0, laws[idx], 3.0, mf_dummy1, mf_dummy2);
        const auto evm =
            net.evalSensitivity(mf_minus, d1, d0, laws[idx], 3.0, mf_dummy1, mf_dummy2);

        const amrex::Real fd_deff =
            (evp.effective_diffusivity - evm.effective_diffusivity) / (2.0 * delta);
        const amrex::Real ad_deff = dotMultiFab(mf_g_deff, mf_eta);
        const amrex::Real rel_deff =
            std::abs(fd_deff - ad_deff) / std::max<amrex::Real>(std::abs(fd_deff), 1.0e-12);
        requireTrue(ev0.solver_converged && rel_deff < 1.0e-7,
                    "Sensitivity d(D_eff)/d(theta) FD mismatch: rel=" + std::to_string(rel_deff));

        const amrex::Real fd_tau = (evp.tortuosity - evm.tortuosity) / (2.0 * delta);
        const amrex::Real ad_tau = dotMultiFab(mf_g_tau, mf_eta);
        const amrex::Real rel_tau =
            std::abs(fd_tau - ad_tau) / std::max<amrex::Real>(std::abs(fd_tau), 1.0e-12);
        requireTrue(rel_tau < 1.0e-7,
                    "Sensitivity d(tau)/d(theta) FD mismatch: rel=" + std::to_string(rel_tau));
    }
}

void testElectrodeTortuosityAnalytical() {
    // 1. Uniform cube & straight channels across Float64, Float32, Mixed + SI spacing
    {
        const int n = 8;
        amrex::Box domain(amrex::IntVect(0, 0, 0), amrex::IntVect(n - 1, n - 1, n - 1));
        amrex::RealBox rb({AMREX_D_DECL(0.0, 0.0, 0.0)},
                          {AMREX_D_DECL(8.0 * 40.0e-9, 8.0 * 40.0e-9, 8.0 * 60.0e-9)});
        amrex::Array<int, AMREX_SPACEDIM> is_per{AMREX_D_DECL(0, 0, 0)};
        amrex::Geometry geom(domain, &rb, amrex::CoordSys::cartesian, is_per.data());
        amrex::BoxArray ba(domain);
        ba.maxSize(4);
        amrex::DistributionMapping dm(ba);

        amrex::iMultiFab mf_chan(ba, dm, 1, 1);
        mf_chan.setVal(0);
        for (amrex::MFIter mfi(mf_chan, amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi) {
            const amrex::Box& bx = mfi.tilebox();
            const auto pa = mf_chan.array(mfi);
            amrex::ParallelFor(bx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
                amrex::ignore_unused(k);
                // Half the cross-section is straight Z-channels (phase 1), half solid (phase 0)
                pa(i, j, k, 0) = (i < 4) ? 1 : 0;
            });
        }
        mf_chan.FillBoundary(geom.periodicity());

        const std::filesystem::path plt_dir =
            std::filesystem::temp_directory_path() / "oi_v54_et_plot";
        if (amrex::ParallelDescriptor::IOProcessor()) {
            std::filesystem::create_directories(plt_dir);
        }
        amrex::ParallelDescriptor::Barrier();

        OpenImpala::ElectrodeTortuosity et_f64(
            geom, ba, dm, mf_chan, 0.5, 1, OpenImpala::Direction::Z, true, plt_dir.string(), 0,
            true, 1.0e-12, 200, 30, {}, OpenImpala::MLMGPrecision::Float64);
        requireTrue(std::abs(et_f64.value() - 1.0) < 1.0e-10,
                    "Straight channel Float64 tau_echem != 1.0");
        requireTrue(std::abs(et_f64.effectiveDiffusivity() - 0.5) < 1.0e-10,
                    "Straight channel Float64 Deff != 0.5");
        requireTrue(std::abs(et_f64.openVolumeFraction() - 0.5) < 1.0e-12, "open_vf != 0.5");
        requireTrue(std::abs(et_f64.deadEndVolumeFraction()) < 1.0e-12, "dead_end_vf != 0.0");

        OpenImpala::ElectrodeTortuosity et_mix(
            geom, ba, dm, mf_chan, 0.5, 1, OpenImpala::Direction::Z, false, ".", 0, false, 1.0e-10,
            200, 30, {}, OpenImpala::MLMGPrecision::Mixed);
        requireTrue(std::abs(et_mix.value() - 1.0) < 1.0e-8,
                    "Straight channel Mixed (hi) tau_echem != 1.0");

        OpenImpala::ElectrodeTortuosity et_f32(
            geom, ba, dm, mf_chan, 0.5, 1, OpenImpala::Direction::Z, true, ".", 0, false, 1.0e-5,
            200, 30, {}, OpenImpala::MLMGPrecision::Float32);
        requireTrue(std::abs(et_f32.value() - 1.0) < 5.0e-4,
                    "Straight channel Float32 tau_echem != 1.0");

        // Also exercise pure V-cycle path (use_gmres = false)
        OpenImpala::ElectrodeTortuosity et_nogmres(geom, ba, dm, mf_chan, 0.5, 1,
                                                   OpenImpala::Direction::Z, true, ".", 0, false,
                                                   1.0e-11, 200, 30);
        et_nogmres.setUseGMRES(false);
        requireTrue(std::abs(et_nogmres.value() - 1.0) < 1.0e-9,
                    "Straight channel V-cycle tau_echem != 1.0");

        amrex::ParallelDescriptor::Barrier();
        if (amrex::ParallelDescriptor::IOProcessor()) {
            std::filesystem::remove_all(plt_dir);
        }
    }

    // 2. Two-layer series electrode orientation asymmetry:
    //    D1 = 2.0e-10 in z < Nz/2, D2 = 0.4e-10 in z >= Nz/2 (ratio 5:1):
    //    Continuum exact: tau(lo) = 7/8*(1) + 1/8*(5) = 1.50;
    //                     tau(hi) = 7/8*(5) + 1/8*(1) = 4.50.
    {
        const int nx = 4, ny = 4, nz = 32;
        amrex::Box domain(amrex::IntVect(0, 0, 0), amrex::IntVect(nx - 1, ny - 1, nz - 1));
        amrex::RealBox rb({AMREX_D_DECL(0.0, 0.0, 0.0)}, {AMREX_D_DECL(4.0e-6, 4.0e-6, 32.0e-6)});
        amrex::Array<int, AMREX_SPACEDIM> is_per{AMREX_D_DECL(0, 0, 0)};
        amrex::Geometry geom(domain, &rb, amrex::CoordSys::cartesian, is_per.data());
        amrex::BoxArray ba(domain);
        ba.maxSize(8);
        amrex::DistributionMapping dm(ba);

        amrex::iMultiFab mf_layers(ba, dm, 1, 1);
        for (amrex::MFIter mfi(mf_layers, amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi) {
            const amrex::Box& bx = mfi.tilebox();
            const auto pa = mf_layers.array(mfi);
            amrex::ParallelFor(bx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
                pa(i, j, k, 0) = (k < 16) ? 1 : 2;
            });
        }
        mf_layers.FillBoundary(geom.periodicity());

        const std::map<int, amrex::Real> coeffs{{1, 2.0e-10}, {2, 0.4e-10}};
        OpenImpala::ElectrodeTortuosity et_lo(geom, ba, dm, mf_layers, 1.0, 1,
                                              OpenImpala::Direction::Z, true, ".", 0, false,
                                              1.0e-11, 200, 30, coeffs);
        OpenImpala::ElectrodeTortuosity et_hi(geom, ba, dm, mf_layers, 1.0, 1,
                                              OpenImpala::Direction::Z, false, ".", 0, false,
                                              1.0e-11, 200, 30, coeffs);

        requireTrue(std::abs(et_lo.value() - 1.50) < 5.0e-3,
                    "2-layer series lo tau_echem != 1.50 (got " + std::to_string(et_lo.value()) +
                        ")");
        requireTrue(std::abs(et_hi.value() - 4.50) < 1.0e-2,
                    "2-layer series hi tau_echem != 4.50 (got " + std::to_string(et_hi.value()) +
                        ")");
        requireTrue(std::abs(et_lo.effectiveDiffusivity() - (2.0e-10 / et_lo.value())) < 1.0e-20,
                    "2-layer SI effectiveDiffusivity mismatch");
    }

    // 3. Dead-end collector pocket (tau_echem > tau_flow) + blind-only electrode
    {
        const int n = 8;
        amrex::Box domain(amrex::IntVect(0, 0, 0), amrex::IntVect(n - 1, n - 1, n - 1));
        amrex::RealBox rb({AMREX_D_DECL(0.0, 0.0, 0.0)}, {AMREX_D_DECL(8.0, 8.0, 8.0)});
        amrex::Array<int, AMREX_SPACEDIM> is_per{AMREX_D_DECL(0, 0, 0)};
        amrex::Geometry geom(domain, &rb, amrex::CoordSys::cartesian, is_per.data());
        amrex::BoxArray ba(domain);
        ba.maxSize(4);
        amrex::DistributionMapping dm(ba);

        // Trunk: 2x2 channel along Z (i<2, j<2, all k -> 32 cells)
        // Collector pocket: attached at k=6 (i>=2 && i<6 && j<4 && k==6 -> 16 dead-end cells, NOT
        // touching k=7!)
        amrex::iMultiFab mf_pocket(ba, dm, 1, 1);
        mf_pocket.setVal(0);
        for (amrex::MFIter mfi(mf_pocket, amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi) {
            const amrex::Box& bx = mfi.tilebox();
            const auto pa = mf_pocket.array(mfi);
            amrex::ParallelFor(bx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
                const bool trunk = (i < 2 && j < 2);
                const bool pocket = (k == 6 && i >= 1 && i < 7 && j < 4);
                const bool blind_sep = (k < 3 && i < 2 && j >= 6);
                pa(i, j, k, 0) = (trunk || pocket || blind_sep) ? 1 : 0;
            });
        }
        mf_pocket.FillBoundary(geom.periodicity());

        OpenImpala::ElectrodeTortuosity et_pk(geom, ba, dm, mf_pocket, 0.0, 1,
                                              OpenImpala::Direction::Z, true, ".", 0, false,
                                              1.0e-11, 200, 30);
        OpenImpala::TortuosityMLMG fl_pk(geom, ba, dm, mf_pocket, et_pk.openVolumeFraction(), 1,
                                         OpenImpala::Direction::Z, ".", 0.0, 1.0, 0, false, 1.0e-11,
                                         200, 30);
        const amrex::Real tau_echem = et_pk.value();
        (void)fl_pk.value();
        const amrex::Real deff_flow = fl_pk.getEffectiveDiffusivity();
        const amrex::Real tau_flow_total = et_pk.openVolumeFraction() / deff_flow;
        requireTrue(et_pk.deadEndVolumeFraction() > 0.0, "Pocket dead_end_vf must be > 0");
        requireTrue(tau_echem > tau_flow_total,
                    "Collector dead-end pocket must yield tau_echem > tau_flow");

        // Blind-only electrode (k < 6 open to lo, k >= 6 solid wall -> hi blocked!)
        amrex::iMultiFab mf_blind(ba, dm, 1, 1);
        mf_blind.setVal(0);
        for (amrex::MFIter mfi(mf_blind, amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi) {
            const amrex::Box& bx = mfi.tilebox();
            const auto pa = mf_blind.array(mfi);
            amrex::ParallelFor(bx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
                pa(i, j, k, 0) = (k < 6 && i < 4 && j < 4) ? 1 : 0;
            });
        }
        mf_blind.FillBoundary(geom.periodicity());

        OpenImpala::ElectrodeTortuosity et_blind_lo(geom, ba, dm, mf_blind, 0.0, 1,
                                                    OpenImpala::Direction::Z, true, ".", 0, false,
                                                    1.0e-11, 200, 30);
        requireTrue(std::isfinite(et_blind_lo.value()) && et_blind_lo.value() > 0.0,
                    "Blind-only electrode from lo must have finite tau_echem");
        requireTrue(et_blind_lo.throughVolumeFraction() == 0.0,
                    "Blind-only electrode must have through_vf == 0");
        requireTrue(std::abs(et_blind_lo.deadEndVolumeFraction() -
                             et_blind_lo.openVolumeFraction()) < 1.0e-12,
                    "Blind-only electrode dead_end_vf != open_vf");

        OpenImpala::ElectrodeTortuosity et_blind_hi(geom, ba, dm, mf_blind, 0.0, 1,
                                                    OpenImpala::Direction::Z, false, ".", 0, false,
                                                    1.0e-11, 200, 30);
        requireTrue(std::isinf(et_blind_hi.value()) && et_blind_hi.effectiveDiffusivity() == 0.0,
                    "Blocked hi separator must return inf tortuosity and 0 Deff");
    }

    // 4. Graded surface-area bilayer (ElectrodeSourceMode::InterfaceArea vs PoreVolume):
    //    k < Nz/2: 100% open electrolyte reservoir (pa=1, zero solid walls in interior)
    //    k >= Nz/2: 50% porosity symmetric Z-channels [1,0,0,1,1,0,0,1] along X so EVERY
    //    pore voxel has identically 1 solid X-face!
    //    Continuum exact (Nz -> inf, lateral wall area >> k=Nz/2 step tip):
    //      open_vf = 0.75
    //      PoreVolume(lo)    -> 5/8  = 0.625
    //      InterfaceArea(lo) -> 15/8 = 1.875
    //      InterfaceArea(hi) -> 3/4  = 0.750
    {
        const int nx = 8, ny = 8, nz = 64;
        amrex::Box domain(amrex::IntVect(0, 0, 0), amrex::IntVect(nx - 1, ny - 1, nz - 1));
        amrex::RealBox rb({AMREX_D_DECL(0.0, 0.0, 0.0)},
                          {AMREX_D_DECL(2.0, 2.0, 64.0)}); // dx=dy=0.25, dz=1.0 (4:1 aspect)
        amrex::Array<int, AMREX_SPACEDIM> is_per{AMREX_D_DECL(0, 0, 0)};
        amrex::Geometry geom(domain, &rb, amrex::CoordSys::cartesian, is_per.data());
        amrex::BoxArray ba(domain);
        ba.maxSize(8);
        amrex::DistributionMapping dm(ba);

        amrex::iMultiFab mf_bi(ba, dm, 1, 1);
        mf_bi.setVal(0);
        for (amrex::MFIter mfi(mf_bi, amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi) {
            const amrex::Box& bx = mfi.tilebox();
            const auto pa = mf_bi.array(mfi);
            amrex::ParallelFor(bx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
                amrex::ignore_unused(j);
                if (k < 32) {
                    pa(i, j, k, 0) = 1;
                } else {
                    pa(i, j, k, 0) = (i == 0 || i == 3 || i == 4 || i == 7) ? 1 : 0;
                }
            });
        }
        mf_bi.FillBoundary(geom.periodicity());

        OpenImpala::ElectrodeTortuosity et_vol_lo(
            geom, ba, dm, mf_bi, 0.0, 1, OpenImpala::Direction::Z, true, ".", 0, false, 1.0e-11,
            300, 30, {}, OpenImpala::MLMGPrecision::Float64,
            OpenImpala::ElectrodeSourceMode::PoreVolume);
        OpenImpala::ElectrodeTortuosity et_surf_lo(
            geom, ba, dm, mf_bi, 0.0, 1, OpenImpala::Direction::Z, true, ".", 0, false, 1.0e-11,
            300, 30, {}, OpenImpala::MLMGPrecision::Float64,
            OpenImpala::ElectrodeSourceMode::InterfaceArea);
        OpenImpala::ElectrodeTortuosity et_surf_hi(
            geom, ba, dm, mf_bi, 0.0, 1, OpenImpala::Direction::Z, false, ".", 0, false, 1.0e-11,
            300, 30, {}, OpenImpala::MLMGPrecision::Float64,
            OpenImpala::ElectrodeSourceMode::InterfaceArea);
        OpenImpala::ElectrodeTortuosity et_surf_mix(
            geom, ba, dm, mf_bi, 0.0, 1, OpenImpala::Direction::Z, true, ".", 0, false, 1.0e-9, 300,
            30, {}, OpenImpala::MLMGPrecision::Mixed,
            OpenImpala::ElectrodeSourceMode::InterfaceArea);

        requireTrue(std::abs(et_vol_lo.value() - 0.625) < 5.0e-3,
                    "Bilayer PoreVolume(lo) != 0.625 (got " + std::to_string(et_vol_lo.value()) +
                        ")");
        requireTrue(std::abs(et_surf_lo.value() - 1.875) < 2.0e-2,
                    "Bilayer InterfaceArea(lo) != 1.875 (got " +
                        std::to_string(et_surf_lo.value()) + ")");
        requireTrue(std::abs(et_surf_hi.value() - 0.750) < 1.5e-2,
                    "Bilayer InterfaceArea(hi) != 0.750 (got " +
                        std::to_string(et_surf_hi.value()) + ")");
        requireTrue(std::abs(et_surf_mix.value() - et_surf_lo.value()) < 1.0e-6,
                    "Bilayer InterfaceArea Mixed vs Float64 mismatch");
    }
}

void testOutOfBoxClippingZeroGradients() {
    const int n = 6;
    amrex::Box domain(amrex::IntVect(0, 0, 0), amrex::IntVect(n - 1, n - 1, n - 1));
    amrex::RealBox rb({AMREX_D_DECL(0.0, 0.0, 0.0)}, {AMREX_D_DECL(6.0, 6.0, 6.0)});
    amrex::Array<int, AMREX_SPACEDIM> is_per{AMREX_D_DECL(0, 0, 0)};
    amrex::Geometry geom(domain, &rb, amrex::CoordSys::cartesian, is_per.data());
    amrex::BoxArray ba(domain);
    ba.maxSize(4);
    amrex::DistributionMapping dm(ba);

    amrex::MultiFab mf_theta(ba, dm, 1, 0);
    amrex::MultiFab mf_clipped(ba, dm, 1, 0);
    amrex::MultiFab mf_out_ind(ba, dm, 1, 0);
    amrex::MultiFab mf_g_deff(ba, dm, 1, 0);
    amrex::MultiFab mf_g_tau(ba, dm, 1, 0);

    for (amrex::MFIter mfi(mf_theta, amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        const amrex::Box& bx = mfi.tilebox();
        const auto th = mf_theta.array(mfi);
        const auto cl = mf_clipped.array(mfi);
        const auto oi = mf_out_ind.array(mfi);
        amrex::ParallelFor(bx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
            amrex::Real v = 0.45 + 0.2 * std::sin(static_cast<amrex::Real>(i + j + k));
            if (i == 0) {
                v = 1.30; // strictly above 1
            } else if (i == 1) {
                v = -0.25; // strictly below 0
            }
            th(i, j, k, 0) = v;
            cl(i, j, k, 0) = std::min<amrex::Real>(1.0, std::max<amrex::Real>(0.0, v));
            oi(i, j, k, 0) = (v < 0.0 || v > 1.0) ? 1.0 : 0.0;
        });
    }

    OpenImpala::VariationalNetworkObjective net(geom, ba, dm, OpenImpala::Direction::Z, false,
                                                OpenImpala::SolverType::PCG, 1.0e-13, 300, 0);
    const OpenImpala::SensitivityInterpolation laws[3] = {
        OpenImpala::SensitivityInterpolation::Linear,
        OpenImpala::SensitivityInterpolation::Harmonic, OpenImpala::SensitivityInterpolation::SIMP};
    for (int idx = 0; idx < 3; ++idx) {
        const auto ev_raw =
            net.evalSensitivity(mf_theta, 1.0, 1.0e-6, laws[idx], 3.0, mf_g_deff, mf_g_tau);
        amrex::MultiFab mf_dummy1(ba, dm, 1, 0);
        amrex::MultiFab mf_dummy2(ba, dm, 1, 0);
        const auto ev_clip =
            net.evalSensitivity(mf_clipped, 1.0, 1.0e-6, laws[idx], 3.0, mf_dummy1, mf_dummy2);

        requireTrue(std::abs(ev_raw.effective_diffusivity - ev_clip.effective_diffusivity) <
                        1.0e-13,
                    "Out-of-box forward D_eff differs from clipped theta");
        requireTrue(std::abs(ev_raw.tortuosity - ev_clip.tortuosity) < 1.0e-12,
                    "Out-of-box forward tortuosity differs from clipped theta");

        // Dot product of |grad| with out-of-box indicator must be identically zero
        amrex::MultiFab mf_abs_deff(ba, dm, 1, 0);
        amrex::MultiFab mf_abs_tau(ba, dm, 1, 0);
        amrex::MultiFab::Copy(mf_abs_deff, mf_g_deff, 0, 0, 1, 0);
        amrex::MultiFab::Copy(mf_abs_tau, mf_g_tau, 0, 0, 1, 0);
        mf_abs_deff.abs(0, 1);
        mf_abs_tau.abs(0, 1);
        requireTrue(dotMultiFab(mf_abs_deff, mf_out_ind) == 0.0,
                    "Out-of-box d(D_eff)/d(theta) must be identically 0.0");
        requireTrue(dotMultiFab(mf_abs_tau, mf_out_ind) == 0.0,
                    "Out-of-box d(tau)/d(theta) must be identically 0.0");
    }
}

void testCertifiedBoundsDanskinAndVoxelwiseEps() {
    const int n = 4;
    amrex::Box domain(amrex::IntVect(0, 0, 0), amrex::IntVect(n - 1, n - 1, n - 1));
    amrex::RealBox rb({AMREX_D_DECL(0.0, 0.0, 0.0)}, {AMREX_D_DECL(4.0, 4.0, 4.0)});
    amrex::Array<int, AMREX_SPACEDIM> is_per{AMREX_D_DECL(0, 0, 0)};
    amrex::Geometry geom(domain, &rb, amrex::CoordSys::cartesian, is_per.data());
    amrex::BoxArray ba(domain);
    ba.maxSize(2);
    amrex::DistributionMapping dm(ba);

    amrex::MultiFab mf_u0(ba, dm, 1, 0);
    amrex::MultiFab mf_eps0(ba, dm, 1, 0);
    amrex::MultiFab mf_eta_u(ba, dm, 1, 0);
    amrex::MultiFab mf_eta_eps(ba, dm, 1, 0);
    amrex::MultiFab mf_u1(ba, dm, 1, 0);
    amrex::MultiFab mf_eps1(ba, dm, 1, 0);

    for (amrex::MFIter mfi(mf_u0, amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        const amrex::Box& bx = mfi.tilebox();
        const auto u0 = mf_u0.array(mfi);
        const auto e0 = mf_eps0.array(mfi);
        const auto eu = mf_eta_u.array(mfi);
        const auto ee = mf_eta_eps.array(mfi);
        const auto u1 = mf_u1.array(mfi);
        const auto e1 = mf_eps1.array(mfi);
        amrex::ParallelFor(bx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
            const amrex::Real x = (static_cast<amrex::Real>(i) + 0.5) / 4.0;
            const amrex::Real y = (static_cast<amrex::Real>(j) + 0.5) / 4.0;
            const amrex::Real z = (static_cast<amrex::Real>(k) + 0.5) / 4.0;
            const amrex::Real uval = 0.55 + 0.18 * std::sin(2.7 * x + 1.4 * y) * std::cos(2.1 * z);
            const amrex::Real eval = 0.04 + 0.025 * (0.5 + 0.5 * std::cos(1.9 * x - 2.3 * z));
            u0(i, j, k, 0) = uval;
            e0(i, j, k, 0) = eval;
            eu(i, j, k, 0) = std::sin(1.3 * x - 2.1 * y + 0.9 * z);
            ee(i, j, k, 0) = std::cos(2.2 * x + 0.8 * y - 1.5 * z);
            u1(i, j, k, 0) = std::min<amrex::Real>(
                0.92, std::max<amrex::Real>(0.08, uval + 0.04 * eu(i, j, k, 0)));
            e1(i, j, k, 0) = std::max<amrex::Real>(0.015, eval + 0.01 * ee(i, j, k, 0));
        });
    }

    OpenImpala::CertifiedBoundsConfig cfg;
    cfg.refinement = 1;
    cfg.psf_sigma_fine = 0.5;
    cfg.eps = 0.05;
    cfg.s1 = 1.0;
    cfg.sigma_ratio = 0.05;
    cfg.max_fista_iters = 350;
    cfg.rtol = 1.0e-8;
    cfg.check_every = 25;
    cfg.inner_tol = 1.0e-13;
    cfg.inner_maxiter = 300;
    cfg.use_hypre = false;

    amrex::MultiFab mf_d_lo_u(ba, dm, 1, 0);
    amrex::MultiFab mf_d_lo_eps(ba, dm, 1, 0);
    amrex::MultiFab mf_d_up_u(ba, dm, 1, 0);
    amrex::MultiFab mf_d_up_eps(ba, dm, 1, 0);

    const auto res0 = OpenImpala::CertifiedBoundsSolver::certify(
        geom, ba, dm, mf_u0, OpenImpala::Direction::Z, cfg, nullptr, nullptr, &mf_eps0, &mf_d_lo_u,
        &mf_d_lo_eps, &mf_d_up_u, &mf_d_up_eps);
    requireTrue(res0.feasible && res0.j_lower > 0.0 && res0.j_lower <= res0.j_upper,
                "Base voxelwise certified bounds failed");
    requireTrue(mf_d_lo_eps.max(0) <= 1.0e-15, "d(J_lower)/d(eps_I) must be <= 0 everywhere");
    requireTrue(mf_d_up_eps.min(0) >= -1.0e-15, "d(J_upper)/d(eps_I) must be >= 0 everywhere");

    // 1. Exact global convex lower-supporting hyperplane check at finite step (u1, eps1)
    const auto res1 = OpenImpala::CertifiedBoundsSolver::certify(
        geom, ba, dm, mf_u1, OpenImpala::Direction::Z, cfg, nullptr, nullptr, &mf_eps1);
    amrex::MultiFab mf_du(ba, dm, 1, 0);
    amrex::MultiFab mf_deps(ba, dm, 1, 0);
    amrex::MultiFab::Copy(mf_du, mf_u1, 0, 0, 1, 0);
    amrex::MultiFab::Subtract(mf_du, mf_u0, 0, 0, 1, 0);
    amrex::MultiFab::Copy(mf_deps, mf_eps1, 0, 0, 1, 0);
    amrex::MultiFab::Subtract(mf_deps, mf_eps0, 0, 0, 1, 0);
    const amrex::Real supp_lo =
        res0.j_lower + dotMultiFab(mf_d_lo_u, mf_du) + dotMultiFab(mf_d_lo_eps, mf_deps);
    requireTrue(res1.lower.primal_value >= supp_lo - 1.0e-7,
                "Convex lower supporting hyperplane violated: J1=" +
                    std::to_string(res1.lower.primal_value) + " < supp=" + std::to_string(supp_lo));

    // 2. Directional central finite-difference check
    const amrex::Real h = 1.0e-4;
    amrex::MultiFab mf_up(ba, dm, 1, 0);
    amrex::MultiFab mf_um(ba, dm, 1, 0);
    amrex::MultiFab mf_ep(ba, dm, 1, 0);
    amrex::MultiFab mf_em(ba, dm, 1, 0);
    for (amrex::MFIter mfi(mf_u0, amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        const amrex::Box& bx = mfi.tilebox();
        const auto u0 = mf_u0.const_array(mfi);
        const auto e0 = mf_eps0.const_array(mfi);
        const auto eu = mf_eta_u.const_array(mfi);
        const auto ee = mf_eta_eps.const_array(mfi);
        const auto up = mf_up.array(mfi);
        const auto um = mf_um.array(mfi);
        const auto ep = mf_ep.array(mfi);
        const auto em = mf_em.array(mfi);
        amrex::ParallelFor(bx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
            up(i, j, k, 0) = u0(i, j, k, 0) + h * eu(i, j, k, 0);
            um(i, j, k, 0) = u0(i, j, k, 0) - h * eu(i, j, k, 0);
            ep(i, j, k, 0) = e0(i, j, k, 0) + h * ee(i, j, k, 0);
            em(i, j, k, 0) = e0(i, j, k, 0) - h * ee(i, j, k, 0);
        });
    }
    const auto resp = OpenImpala::CertifiedBoundsSolver::certify(
        geom, ba, dm, mf_up, OpenImpala::Direction::Z, cfg, nullptr, nullptr, &mf_ep);
    const auto resm = OpenImpala::CertifiedBoundsSolver::certify(
        geom, ba, dm, mf_um, OpenImpala::Direction::Z, cfg, nullptr, nullptr, &mf_em);

    const amrex::Real fd_lo = (resp.j_lower - resm.j_lower) / (2.0 * h);
    const amrex::Real dk_lo =
        dotMultiFab(mf_d_lo_u, mf_eta_u) + dotMultiFab(mf_d_lo_eps, mf_eta_eps);
    const amrex::Real rel_lo =
        std::abs(fd_lo - dk_lo) / std::max<amrex::Real>(std::abs(fd_lo), 1.0e-8);
    requireTrue(rel_lo < 5.0e-3, "Danskin J_lower FD mismatch: rel=" + std::to_string(rel_lo) +
                                     " fd=" + std::to_string(fd_lo) +
                                     " dk=" + std::to_string(dk_lo));

    const amrex::Real fd_hi = (resp.j_upper - resm.j_upper) / (2.0 * h);
    const amrex::Real dk_hi =
        dotMultiFab(mf_d_up_u, mf_eta_u) + dotMultiFab(mf_d_up_eps, mf_eta_eps);
    const amrex::Real rel_hi =
        std::abs(fd_hi - dk_hi) / std::max<amrex::Real>(std::abs(fd_hi), 1.0e-8);
    requireTrue(rel_hi < 5.0e-3, "Danskin J_upper FD mismatch: rel=" + std::to_string(rel_hi) +
                                     " fd=" + std::to_string(fd_hi) +
                                     " dk=" + std::to_string(dk_hi));
}

} // namespace test_v54

int main(int argc, char* argv[]) {
    amrex::Initialize(argc, argv);
    HYPRE_Init();
    {
        test_v54::testSensitivityFiniteDifference();
        test_v54::testOutOfBoxClippingZeroGradients();
        test_v54::testElectrodeTortuosityAnalytical();
        test_v54::testCertifiedBoundsDanskinAndVoxelwiseEps();
    }
    HYPRE_Finalize();
    amrex::Finalize();
    return 0;
}
