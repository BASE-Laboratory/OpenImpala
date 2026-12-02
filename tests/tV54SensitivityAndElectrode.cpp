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
}

} // namespace test_v54

int main(int argc, char* argv[]) {
    amrex::Initialize(argc, argv);
    HYPRE_Init();
    {
        test_v54::testSensitivityFiniteDifference();
        test_v54::testElectrodeTortuosityAnalytical();
    }
    HYPRE_Finalize();
    amrex::Finalize();
    return 0;
}
