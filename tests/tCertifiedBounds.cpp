/** @file tCertifiedBounds.cpp
 *  @brief C++ and MPI integration tests for CertifiedBounds, SeparableBlurBinOperator, and
 *  readGreyscale.
 */

#include "CertifiedBounds.H"
#include "HDF5Reader.H"
#include "ImageLoader.H"
#include "RawReader.H"
#include "TortuosityMLMG.H"

#include <AMReX.H>
#include <AMReX_CoordSys.H>
#include <AMReX_Geometry.H>
#include <AMReX_GpuLaunch.H>
#include <AMReX_Loop.H>
#include <AMReX_MultiFab.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_ParmParse.H>
#include <AMReX_Print.H>
#include <AMReX_Reduce.H>
#include <HYPRE.h>
#include <tiffio.h>

#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <vector>

using namespace OpenImpala;

namespace {

amrex::Real dotMF(const amrex::MultiFab& a, const amrex::MultiFab& b) {
    amrex::ReduceOps<amrex::ReduceOpSum> rop;
    amrex::ReduceData<amrex::Real> rdata(rop);
    using Tuple1 = amrex::GpuTuple<amrex::Real>;
    for (amrex::MFIter mfi(a); mfi.isValid(); ++mfi) {
        const amrex::Box& bx = mfi.validbox();
        const auto aa = a.const_array(mfi);
        const auto ba = b.const_array(mfi);
        rop.eval(bx, rdata, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
            return Tuple1{aa(i, j, k, 0) * ba(i, j, k, 0)};
        });
    }
    amrex::Real s = amrex::get<0>(rdata.value());
    amrex::ParallelDescriptor::ReduceRealSum(s);
    return s;
}

void testSeparableAdjointIdentity() {
    amrex::Box dom_c(amrex::IntVect(0, 0, 0), amrex::IntVect(11, 11, 11));
    amrex::RealBox rb_c({0.0, 0.0, 0.0}, {12.0, 12.0, 12.0});
    amrex::Array<int, 3> is_per{0, 0, 0};
    amrex::Geometry geom_c(dom_c, &rb_c, amrex::CoordSys::cartesian, is_per.data());
    amrex::BoxArray ba_c(dom_c);
    ba_c.maxSize(6);
    amrex::DistributionMapping dm_c(ba_c);

    SeparableBlurBinOperator sop(geom_c, ba_c, dm_c, 2, 1.4, 4.0);

    amrex::MultiFab mf_theta(sop.fineBoxArray(), dm_c, 1, 0);
    amrex::MultiFab mf_Ax(ba_c, dm_c, 1, 0);
    amrex::MultiFab mf_y(ba_c, dm_c, 1, 0);
    amrex::MultiFab mf_Aty(sop.fineBoxArray(), dm_c, 1, 0);

    for (amrex::MFIter mfi(mf_theta); mfi.isValid(); ++mfi) {
        const amrex::Box& bx = mfi.validbox();
        const auto tha = mf_theta.array(mfi);
        amrex::ParallelFor(bx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
            tha(i, j, k, 0) =
                0.5 + 0.45 * std::sin(0.31 * i + 0.57 * j - 0.23 * k) * std::cos(0.19 * k);
        });
    }
    for (amrex::MFIter mfi(mf_y); mfi.isValid(); ++mfi) {
        const amrex::Box& bx = mfi.validbox();
        const auto ya = mf_y.array(mfi);
        amrex::ParallelFor(bx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
            ya(i, j, k, 0) = std::cos(0.41 * i - 0.29 * j + 0.63 * k);
        });
    }

    sop.fwd(mf_theta, mf_Ax);
    sop.adj(mf_y, mf_Aty);

    const amrex::Real lhs = dotMF(mf_y, mf_Ax);
    const amrex::Real rhs = dotMF(mf_Aty, mf_theta);
    const amrex::Real rel_err = std::abs(lhs - rhs) / std::max<amrex::Real>(1.0, std::abs(lhs));
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(rel_err < 1.0e-14,
                                     "SeparableBlurBinOperator adjoint identity failed");
}

void testVariationalGradientAndHypreParity() {
    amrex::Box dom(amrex::IntVect(0, 0, 0), amrex::IntVect(7, 7, 7));
    amrex::RealBox rb({0.0, 0.0, 0.0}, {8.0, 8.0, 8.0});
    amrex::Array<int, 3> is_per{0, 0, 0};
    amrex::Geometry geom(dom, &rb, amrex::CoordSys::cartesian, is_per.data());
    amrex::BoxArray ba(dom);
    ba.maxSize(4);
    amrex::DistributionMapping dm(ba);

    amrex::MultiFab mf_theta(ba, dm, 1, 0);
    for (amrex::MFIter mfi(mf_theta); mfi.isValid(); ++mfi) {
        const amrex::Box& bx = mfi.validbox();
        const auto tha = mf_theta.array(mfi);
        amrex::ParallelFor(bx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
            tha(i, j, k, 0) = 0.15 + 0.7 * (0.5 + 0.5 * std::sin(0.7 * i + 0.4 * j + 0.9 * k));
        });
    }

    VariationalNetworkObjective obj_mlmg(geom, ba, dm, Direction::Z, false, SolverType::PCG,
                                         1.0e-13, 300, 0);
    VariationalNetworkObjective obj_hypre(geom, ba, dm, Direction::Z, true, SolverType::PCG,
                                          1.0e-13, 300, 0);

    amrex::MultiFab g_lo_mlmg(ba, dm, 1, 0);
    amrex::MultiFab g_lo_hypre(ba, dm, 1, 0);
    const auto ev_lo_m = obj_mlmg.evalLower(mf_theta, 1.0, 0.05, g_lo_mlmg);
    const auto ev_lo_h = obj_hypre.evalLower(mf_theta, 1.0, 0.05, g_lo_hypre);
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        std::abs(ev_lo_m.objective - ev_lo_h.objective) / ev_lo_m.objective < 1.0e-10,
        "MLMG vs HYPRE lower objective mismatch");

    amrex::MultiFab g_diff(ba, dm, 1, 0);
    amrex::MultiFab::Copy(g_diff, g_lo_mlmg, 0, 0, 1, 0);
    amrex::MultiFab::Subtract(g_diff, g_lo_hypre, 0, 0, 1, 0);
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(g_diff.norm0() < 1.0e-9,
                                     "MLMG vs HYPRE lower gradient mismatch");

    amrex::MultiFab g_up_mlmg(ba, dm, 1, 0);
    amrex::MultiFab g_up_hypre(ba, dm, 1, 0);
    const auto ev_up_m = obj_mlmg.evalUpper(mf_theta, 1.0, 0.05, g_up_mlmg);
    const auto ev_up_h = obj_hypre.evalUpper(mf_theta, 1.0, 0.05, g_up_hypre);
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        std::abs(ev_up_m.objective - ev_up_h.objective) / ev_up_m.objective < 1.0e-10,
        "MLMG vs HYPRE upper objective mismatch");

    // Finite-difference directional derivative check
    amrex::MultiFab mf_dir(ba, dm, 1, 0);
    for (amrex::MFIter mfi(mf_dir); mfi.isValid(); ++mfi) {
        const amrex::Box& bx = mfi.validbox();
        const auto da = mf_dir.array(mfi);
        amrex::ParallelFor(bx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
            da(i, j, k, 0) = std::cos(0.3 * i - 0.5 * j + 0.2 * k);
        });
    }
    const amrex::Real h = 1.0e-6;
    amrex::MultiFab mf_plus(ba, dm, 1, 0);
    amrex::MultiFab mf_minus(ba, dm, 1, 0);
    amrex::MultiFab mf_g_dummy(ba, dm, 1, 0);
    amrex::MultiFab::Copy(mf_plus, mf_theta, 0, 0, 1, 0);
    amrex::MultiFab::Saxpy(mf_plus, h, mf_dir, 0, 0, 1, 0);
    amrex::MultiFab::Copy(mf_minus, mf_theta, 0, 0, 1, 0);
    amrex::MultiFab::Saxpy(mf_minus, -h, mf_dir, 0, 0, 1, 0);

    const amrex::Real fd_lo = (obj_mlmg.evalLower(mf_plus, 1.0, 0.05, mf_g_dummy).objective -
                               obj_mlmg.evalLower(mf_minus, 1.0, 0.05, mf_g_dummy).objective) /
                              (2.0 * h);
    const amrex::Real an_lo = dotMF(g_lo_mlmg, mf_dir);
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        std::abs(fd_lo - an_lo) / std::max(1.0, std::abs(an_lo)) < 1.0e-6,
        "evalLower analytical gradient failed finite-difference check");

    const amrex::Real fd_up = (obj_mlmg.evalUpper(mf_plus, 1.0, 0.05, mf_g_dummy).objective -
                               obj_mlmg.evalUpper(mf_minus, 1.0, 0.05, mf_g_dummy).objective) /
                              (2.0 * h);
    const amrex::Real an_up = dotMF(g_up_mlmg, mf_dir);
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        std::abs(fd_up - an_up) / std::max(1.0, std::abs(an_up)) < 1.0e-6,
        "evalUpper analytical gradient failed finite-difference check");
}

void testCertifiedTwinsEnclosure() {
    // Coarse 8^3, refinement=2 -> Fine 16^3
    amrex::Box dom_c(amrex::IntVect(0, 0, 0), amrex::IntVect(7, 7, 7));
    amrex::RealBox rb_c({0.0, 0.0, 0.0}, {8.0, 8.0, 8.0});
    amrex::Array<int, 3> is_per{0, 0, 0};
    amrex::Geometry geom_c(dom_c, &rb_c, amrex::CoordSys::cartesian, is_per.data());
    amrex::BoxArray ba_c(dom_c);
    ba_c.maxSize(4);
    amrex::DistributionMapping dm_c(ba_c);

    SeparableBlurBinOperator sop(geom_c, ba_c, dm_c, 2, 0.6, 4.0);
    const amrex::BoxArray& ba_f = sop.fineBoxArray();

    // Specimen A: wide resolved channel along Z (x, y in [4, 11]), s2 = 0 (strictly insulating)
    amrex::MultiFab mf_chi_a(ba_f, dm_c, 1, 0);
    amrex::iMultiFab mf_bin_a(ba_f, dm_c, 1, 1);
    mf_bin_a.setVal(0);
    for (amrex::MFIter mfi(mf_chi_a); mfi.isValid(); ++mfi) {
        const amrex::Box& bx = mfi.validbox();
        const auto ca = mf_chi_a.array(mfi);
        const auto ba_arr = mf_bin_a.array(mfi);
        amrex::ParallelFor(bx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
            const int v = (i >= 4 && i < 12 && j >= 4 && j < 12) ? 1 : 0;
            ca(i, j, k, 0) = static_cast<amrex::Real>(v);
            ba_arr(i, j, k, 0) = v;
        });
    }
    mf_bin_a.FillBoundary(sop.fineGeometry().periodicity());

    amrex::MultiFab mf_u_a(ba_c, dm_c, 1, 0);
    sop.fwd(mf_chi_a, mf_u_a);

    TortuosityMLMG true_a(sop.fineGeometry(), ba_f, dm_c, mf_bin_a, 0.25, 1, Direction::Z, ".", 0.0,
                          1.0, 0, false, 1.0e-12, 200);
    true_a.value();
    const amrex::Real j_true_a = true_a.getEffectiveDiffusivity();

    CertifiedBoundsConfig cfg_a;
    cfg_a.refinement = 2;
    cfg_a.psf_sigma_fine = 0.6;
    cfg_a.eps = 0.02;
    cfg_a.sigma_ratio = 0.0; // strictly insulating solid
    cfg_a.max_fista_iters = 50;
    cfg_a.check_every = 10;
    const auto res_a =
        CertifiedBoundsSolver::certify(geom_c, ba_c, dm_c, mf_u_a, Direction::Z, cfg_a);
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(res_a.j_lower > 0.0,
                                     "Specimen A resolved core must certify J^- > 0");
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(res_a.j_lower <= j_true_a + 1.0e-8 &&
                                         j_true_a <= res_a.j_upper + 1.0e-8,
                                     "Specimen A true conductance must lie in [J^-, J^+]");

    // Two-phase Specimen C (neck with s2 = 0.02)
    amrex::MultiFab mf_chi_c(ba_f, dm_c, 1, 0);
    for (amrex::MFIter mfi(mf_chi_c); mfi.isValid(); ++mfi) {
        const amrex::Box& bx = mfi.validbox();
        const auto cc = mf_chi_c.array(mfi);
        amrex::ParallelFor(bx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
            bool in_chan = (i >= 4 && i < 12 && j >= 4 && j < 12);
            if (k == 7 || k == 8) {
                in_chan = (i >= 7 && i < 9 && j >= 7 && j < 9);
            }
            cc(i, j, k, 0) = in_chan ? 1.0 : 0.0;
        });
    }
    amrex::MultiFab mf_u_c(ba_c, dm_c, 1, 0);
    sop.fwd(mf_chi_c, mf_u_c);

    VariationalNetworkObjective net_c(sop.fineGeometry(), ba_f, dm_c, Direction::Z, false,
                                      SolverType::PCG, 1.0e-12, 200, 0);
    amrex::MultiFab g_tmp(ba_f, dm_c, 1, 0);
    const amrex::Real j_true_c =
        net_c.evalLower(mf_chi_c, 1.0, 0.02, g_tmp).dirichlet_energy / net_c.uniformConductance();

    CertifiedBoundsConfig cfg_c;
    cfg_c.refinement = 2;
    cfg_c.psf_sigma_fine = 0.6;
    cfg_c.eps = 0.04;
    cfg_c.sigma_ratio = 0.02;
    cfg_c.max_fista_iters = 60;
    cfg_c.check_every = 20;
    const auto res_c =
        CertifiedBoundsSolver::certify(geom_c, ba_c, dm_c, mf_u_c, Direction::Z, cfg_c);
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(res_c.j_lower > 0.0 && res_c.j_lower <= j_true_c + 1.0e-7 &&
                                         j_true_c <= res_c.j_upper + 1.0e-7,
                                     "Two-phase Specimen C conductance must lie in [J^-, J^+]");
}

void testRawGreyscaleRead() {
    const std::string raw_path = "./test_cert_greyscale_tmp.raw";
    if (amrex::ParallelDescriptor::IOProcessor()) {
        std::vector<std::uint8_t> bytes(8UL * 8UL * 8UL);
        for (std::size_t idx = 0; idx < bytes.size(); ++idx) {
            bytes[idx] = static_cast<std::uint8_t>(idx % 256);
        }
        std::ofstream ofs(raw_path, std::ios::binary);
        ofs.write(reinterpret_cast<const char*>(bytes.data()),
                  static_cast<std::streamsize>(bytes.size()));
    }
    amrex::ParallelDescriptor::Barrier();

    amrex::Box dom(amrex::IntVect(0, 0, 0), amrex::IntVect(7, 7, 7));
    amrex::BoxArray ba(dom);
    ba.maxSize(4);
    amrex::DistributionMapping dm(ba);
    amrex::MultiFab mf_u(ba, dm, 1, 0);

    RawReader reader(raw_path, 8, 8, 8, RawDataType::UINT8);
    reader.readGreyscale(mf_u, 0.0, 0.0);

    for (amrex::MFIter mfi(mf_u); mfi.isValid(); ++mfi) {
        const amrex::Box& bx = mfi.validbox();
        const auto ua = mf_u.const_array(mfi);
        amrex::LoopOnCpu(bx, [&](int i, int j, int k) {
            const std::size_t idx = static_cast<std::size_t>(k) * 64 +
                                    static_cast<std::size_t>(j) * 8 + static_cast<std::size_t>(i);
            const amrex::Real expected = static_cast<amrex::Real>(idx % 256) / 255.0;
            AMREX_ALWAYS_ASSERT(std::abs(ua(i, j, k, 0) - expected) < 1.0e-12);
        });
    }

    amrex::ParallelDescriptor::Barrier();
    if (amrex::ParallelDescriptor::IOProcessor()) {
        std::filesystem::remove(raw_path);
    }
}

void testHardeningEdgeCases() {
    // 1. Infeasible error budget (sharp 0/1 checkerboard under psf_sigma_fine=1.5 with tiny eps)
    {
        amrex::Box dom(amrex::IntVect(0, 0, 0), amrex::IntVect(7, 7, 7));
        amrex::RealBox rb({AMREX_D_DECL(0.0, 0.0, 0.0)}, {AMREX_D_DECL(8.0, 8.0, 8.0)});
        amrex::Array<int, AMREX_SPACEDIM> is_per{AMREX_D_DECL(0, 0, 0)};
        amrex::Geometry geom(dom, &rb, amrex::CoordSys::cartesian, is_per.data());
        amrex::BoxArray ba(dom);
        ba.maxSize(4);
        amrex::DistributionMapping dm(ba);
        amrex::MultiFab mf_u(ba, dm, 1, 0);
        for (amrex::MFIter mfi(mf_u); mfi.isValid(); ++mfi) {
            const amrex::Box& bx = mfi.validbox();
            const auto ua = mf_u.array(mfi);
            amrex::ParallelFor(bx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
                ua(i, j, k, 0) = ((i + j + k) % 2 == 0) ? 1.0 : 0.0;
            });
        }

        CertifiedBoundsConfig cfg;
        cfg.refinement = 1;
        cfg.psf_sigma_fine = 1.5;
        cfg.eps = 0.002;
        cfg.sigma_ratio = 0.01;
        cfg.max_fista_iters = 20;
        const auto res = CertifiedBoundsSolver::certify(geom, ba, dm, mf_u, Direction::Z, cfg);
        AMREX_ALWAYS_ASSERT(!res.feasible);
        AMREX_ALWAYS_ASSERT(res.feasibility_violation > 0.05);
        AMREX_ALWAYS_ASSERT(std::isnan(res.j_lower));
        AMREX_ALWAYS_ASSERT(std::isnan(res.j_upper));
    }

    // 2. sigma_ratio == 0 immunity to global ParmParse("mlmg") and ParmParse("tortuosity")
    {
        amrex::ParmParse pp_mlmg("mlmg");
        pp_mlmg.add("eps", 0.5);
        pp_mlmg.add("precision", std::string("float32"));
        amrex::ParmParse pp_tort("tortuosity");
        pp_tort.add("remspot_passes", 4);

        amrex::Box dom(amrex::IntVect(0, 0, 0), amrex::IntVect(7, 7, 7));
        amrex::RealBox rb({AMREX_D_DECL(0.0, 0.0, 0.0)}, {AMREX_D_DECL(8.0, 8.0, 8.0)});
        amrex::Array<int, AMREX_SPACEDIM> is_per{AMREX_D_DECL(0, 0, 0)};
        amrex::Geometry geom(dom, &rb, amrex::CoordSys::cartesian, is_per.data());
        amrex::BoxArray ba(dom);
        ba.maxSize(4);
        amrex::DistributionMapping dm(ba);
        amrex::MultiFab mf_u(ba, dm, 1, 0);
        for (amrex::MFIter mfi(mf_u); mfi.isValid(); ++mfi) {
            const amrex::Box& bx = mfi.validbox();
            const auto ua = mf_u.array(mfi);
            amrex::ParallelFor(bx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
                // Single-voxel percolating column along Z (would be wiped out by remspot_passes=4!)
                ua(i, j, k, 0) = (i == 3 && j == 3) ? 1.0 : 0.0;
            });
        }

        CertifiedBoundsConfig cfg;
        cfg.refinement = 1;
        cfg.psf_sigma_fine = 0.0;
        cfg.eps = 0.05;
        cfg.sigma_ratio = 0.0;
        cfg.inner_tol = 1.0e-12;
        cfg.max_fista_iters = 20;
        cfg.check_every = 10;
        const auto res = CertifiedBoundsSolver::certify(geom, ba, dm, mf_u, Direction::Z, cfg);
        AMREX_ALWAYS_ASSERT(res.feasible);
        AMREX_ALWAYS_ASSERT(res.lower.solver_rel_residual < 1.0e-10);
        AMREX_ALWAYS_ASSERT(std::abs(res.j_lower - (1.0 / 64.0)) < 1.0e-9);

        (void)pp_mlmg.remove("eps");
        (void)pp_mlmg.remove("precision");
        (void)pp_tort.remove("remspot_passes");
    }

    // 3. Anisotropic voxel spacing (dx=2.0, dy=0.5, dz=1.0): MLMG == HYPRE & finite-diff gradient
    {
        amrex::Box dom(amrex::IntVect(0, 0, 0), amrex::IntVect(5, 5, 5));
        amrex::RealBox rb({AMREX_D_DECL(0.0, 0.0, 0.0)}, {AMREX_D_DECL(12.0, 3.0, 6.0)});
        amrex::Array<int, AMREX_SPACEDIM> is_per{AMREX_D_DECL(0, 0, 0)};
        amrex::Geometry geom(dom, &rb, amrex::CoordSys::cartesian, is_per.data());
        amrex::BoxArray ba(dom);
        ba.maxSize(4);
        amrex::DistributionMapping dm(ba);
        amrex::MultiFab mf_th(ba, dm, 1, 0);
        amrex::MultiFab mf_d(ba, dm, 1, 0);
        amrex::MultiFab mf_g_mlmg(ba, dm, 1, 0);
        amrex::MultiFab mf_g_hypre(ba, dm, 1, 0);
        for (amrex::MFIter mfi(mf_th); mfi.isValid(); ++mfi) {
            const amrex::Box& bx = mfi.validbox();
            const auto ta = mf_th.array(mfi);
            const auto da = mf_d.array(mfi);
            amrex::ParallelFor(bx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
                ta(i, j, k, 0) = 0.2 + 0.6 * std::sin(0.7 * (i + 1) + 0.5 * (j + 1) + 0.3 * k) *
                                           std::sin(0.7 * (i + 1) + 0.5 * (j + 1) + 0.3 * k);
                da(i, j, k, 0) = std::cos(0.4 * i - 0.6 * j + 0.5 * k);
            });
        }

        VariationalNetworkObjective net_m(geom, ba, dm, Direction::Z, false, SolverType::PCG,
                                          1.0e-13, 300, 0);
        VariationalNetworkObjective net_h(geom, ba, dm, Direction::Z, true, SolverType::PCG,
                                          1.0e-13, 300, 0);
        const auto ev_m = net_m.evalLower(mf_th, 1.0, 0.05, mf_g_mlmg);
        const auto ev_h = net_h.evalLower(mf_th, 1.0, 0.05, mf_g_hypre);
        AMREX_ALWAYS_ASSERT(std::abs(ev_m.objective - ev_h.objective) / ev_m.objective < 1.0e-9);

        const amrex::Real h_fd = 1.0e-6;
        amrex::MultiFab mf_p(ba, dm, 1, 0);
        amrex::MultiFab mf_m(ba, dm, 1, 0);
        amrex::MultiFab mf_gtmp(ba, dm, 1, 0);
        amrex::MultiFab::LinComb(mf_p, 1.0, mf_th, 0, h_fd, mf_d, 0, 0, 1, 0);
        amrex::MultiFab::LinComb(mf_m, 1.0, mf_th, 0, -h_fd, mf_d, 0, 0, 1, 0);
        const auto fp = net_m.evalLower(mf_p, 1.0, 0.05, mf_gtmp).objective;
        const auto fm = net_m.evalLower(mf_m, 1.0, 0.05, mf_gtmp).objective;
        const amrex::Real fd = (fp - fm) / (2.0 * h_fd);
        const amrex::Real an = dotMF(mf_g_mlmg, mf_d);
        AMREX_ALWAYS_ASSERT(std::abs(fd - an) / std::max<amrex::Real>(1.0, std::abs(an)) < 1.0e-6);
    }

    // 4. Multi-page UINT8 TIFF stack readGreyscale + loadGreyscaleImage raw scale metadata
    const std::string tif_path =
        (std::filesystem::temp_directory_path() / "oi_tcert_multipage_u8.tif").string();
    if (amrex::ParallelDescriptor::IOProcessor()) {
        TIFF* tif = TIFFOpen(tif_path.c_str(), "w");
        AMREX_ALWAYS_ASSERT(tif != nullptr);
        std::vector<std::uint8_t> row(8);
        for (int k = 0; k < 8; ++k) {
            TIFFSetField(tif, TIFFTAG_IMAGEWIDTH, 8);
            TIFFSetField(tif, TIFFTAG_IMAGELENGTH, 8);
            TIFFSetField(tif, TIFFTAG_BITSPERSAMPLE, 8);
            TIFFSetField(tif, TIFFTAG_SAMPLESPERPIXEL, 1);
            TIFFSetField(tif, TIFFTAG_SAMPLEFORMAT, SAMPLEFORMAT_UINT);
            TIFFSetField(tif, TIFFTAG_PLANARCONFIG, PLANARCONFIG_CONTIG);
            TIFFSetField(tif, TIFFTAG_PHOTOMETRIC, PHOTOMETRIC_MINISBLACK);
            TIFFSetField(tif, TIFFTAG_ROWSPERSTRIP, 8);
            for (int j = 0; j < 8; ++j) {
                for (int i = 0; i < 8; ++i) {
                    row[static_cast<std::size_t>(i)] =
                        static_cast<std::uint8_t>((k * 25 + j * 3 + i) % 256);
                }
                AMREX_ALWAYS_ASSERT(
                    TIFFWriteScanline(tif, row.data(), static_cast<uint32_t>(j), 0) == 1);
            }
            AMREX_ALWAYS_ASSERT(TIFFWriteDirectory(tif) == 1);
        }
        TIFFClose(tif);
    }
    amrex::ParallelDescriptor::Barrier();

    const GreyscaleImageData gimg = loadGreyscaleImage(tif_path, "image", 4, 0.0, 0.0, 0);
    AMREX_ALWAYS_ASSERT(std::abs(gimg.raw_base - 0.0) < 1.0e-15);
    AMREX_ALWAYS_ASSERT(std::abs(gimg.raw_inv_span - (1.0 / 255.0)) < 1.0e-15);
    for (amrex::MFIter mfi(gimg.mf_u); mfi.isValid(); ++mfi) {
        const amrex::Box& bx = mfi.validbox();
        const auto ua = gimg.mf_u.const_array(mfi);
        amrex::LoopOnCpu(bx, [&](int i, int j, int k) {
            const amrex::Real expected =
                static_cast<amrex::Real>((k * 25 + j * 3 + i) % 256) / 255.0;
            AMREX_ALWAYS_ASSERT(std::abs(ua(i, j, k, 0) - expected) < 1.0e-12);
        });
    }
    const ImageData timg = loadImage(tif_path, "image", 90.0, 4, 0);
    AMREX_ALWAYS_ASSERT(timg.domain_box.numPts() == 512);

    // 5. HDF5 (.h5 UINT8 & UINT16) and RAW (.raw UINT8) loadGreyscaleImage + loadImage coverage
    const std::string h5_path =
        (std::filesystem::temp_directory_path() / "oi_tcert_grey_u8_u16.h5").string();
    const std::string raw2_path =
        (std::filesystem::temp_directory_path() / "oi_tcert_grey_loader.raw").string();
    if (amrex::ParallelDescriptor::IOProcessor()) {
        std::vector<std::uint8_t> buf8(8UL * 8UL * 8UL);
        std::vector<std::uint16_t> buf16(8UL * 8UL * 8UL);
        for (std::size_t idx = 0; idx < buf8.size(); ++idx) {
            buf8[idx] = static_cast<std::uint8_t>(idx % 256);
            buf16[idx] = static_cast<std::uint16_t>(100U + (idx % 200U) * 10U);
        }
        {
            H5::H5File h5f(h5_path, H5F_ACC_TRUNC);
            hsize_t dims[3] = {8, 8, 8};
            H5::DataSpace dspace(3, dims);
            H5::DataSet ds8 = h5f.createDataSet("u8", H5::PredType::NATIVE_UINT8, dspace);
            ds8.write(buf8.data(), H5::PredType::NATIVE_UINT8);
            H5::DataSet ds16 = h5f.createDataSet("u16", H5::PredType::NATIVE_UINT16, dspace);
            ds16.write(buf16.data(), H5::PredType::NATIVE_UINT16);
        }
        {
            std::ofstream ofs(raw2_path, std::ios::binary);
            ofs.write(reinterpret_cast<const char*>(buf8.data()),
                      static_cast<std::streamsize>(buf8.size()));
        }
    }
    amrex::ParallelDescriptor::Barrier();

    const GreyscaleImageData gh5_u8 = loadGreyscaleImage(h5_path, "u8", 4, 0.0, 0.0, 0);
    AMREX_ALWAYS_ASSERT(std::abs(gh5_u8.raw_inv_span - (1.0 / 255.0)) < 1.0e-15);
    const GreyscaleImageData gh5_u16 = loadGreyscaleImage(h5_path, "u16", 4, 100.0, 2100.0, 0);
    AMREX_ALWAYS_ASSERT(std::abs(gh5_u16.raw_base - 100.0) < 1.0e-15);
    AMREX_ALWAYS_ASSERT(std::abs(gh5_u16.raw_inv_span - (1.0 / 2000.0)) < 1.0e-15);
    const ImageData ih5 = loadImage(h5_path, "u8", 100.0, 4, 0);
    AMREX_ALWAYS_ASSERT(ih5.domain_box.numPts() == 512);

    {
        amrex::ParmParse pp_raw("raw");
        pp_raw.add("width", 8);
        pp_raw.add("height", 8);
        pp_raw.add("depth", 8);
        pp_raw.add("datatype", std::string("UINT8"));
        const GreyscaleImageData graw = loadGreyscaleImage(raw2_path, "image", 4, 0.0, 0.0, 0);
        AMREX_ALWAYS_ASSERT(std::abs(graw.raw_inv_span - (1.0 / 255.0)) < 1.0e-15);
        const ImageData iraw = loadImage(raw2_path, "image", 100.0, 4, 0);
        AMREX_ALWAYS_ASSERT(iraw.domain_box.numPts() == 512);
        (void)pp_raw.remove("width");
        (void)pp_raw.remove("height");
        (void)pp_raw.remove("depth");
        (void)pp_raw.remove("datatype");
    }

    amrex::ParallelDescriptor::Barrier();
    if (amrex::ParallelDescriptor::IOProcessor()) {
        std::filesystem::remove(tif_path);
        std::filesystem::remove(h5_path);
        std::filesystem::remove(raw2_path);
    }
}

} // namespace

int main(int argc, char* argv[]) {
    amrex::Initialize(argc, argv);
    HYPRE_Init();
    {
        testSeparableAdjointIdentity();
        testVariationalGradientAndHypreParity();
        testCertifiedTwinsEnclosure();
        testRawGreyscaleRead();
        testHardeningEdgeCases();
        if (amrex::ParallelDescriptor::IOProcessor()) {
            amrex::Print() << "tCertifiedBounds: ALL CHECKS PASSED\n";
        }
    }
    HYPRE_Finalize();
    amrex::Finalize();
    return 0;
}
