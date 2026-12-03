/** @file CertifiedBounds.cpp
 *  @brief Distributed variational greyscale transport bounds [J^-, J^+] implementation.
 */

#include "CertifiedBounds.H"
#include "PercolationCheck.H"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <deque>
#include <functional>
#include <iomanip>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include <AMReX_Array.H>
#include <AMReX_BLassert.H>
#include <AMReX_CoordSys.H>
#include <AMReX_FArrayBox.H>
#include <AMReX_Gpu.H>
#include <AMReX_GpuLaunch.H>
#include <AMReX_GpuQualifiers.H>
#include <AMReX_IntVect.H>
#include <AMReX_Loop.H>
#include <AMReX_MFIter.H>
#include <AMReX_MultiFabUtil.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_Print.H>
#include <AMReX_RealBox.H>
#include <AMReX_Reduce.H>
#include <AMReX_Utility.H>

namespace OpenImpala {

namespace detail {

constexpr amrex::Real kPi = 3.14159265358979323846;

int reflectIndex(int idx, int n) noexcept {
    if (n <= 1) {
        return 0;
    }
    while (idx < 0 || idx >= n) {
        if (idx < 0) {
            idx = -idx - 1;
        } else {
            idx = 2 * n - 1 - idx;
        }
    }
    return idx;
}

amrex::Geometry makeRefinedNonPeriodicGeometry(const amrex::Geometry& geom_base, int refinement) {
    const amrex::Box dom =
        (refinement > 1) ? amrex::refine(geom_base.Domain(), refinement) : geom_base.Domain();
    const amrex::RealBox& rb_in = geom_base.ProbDomain();
    amrex::Real hi_x = rb_in.hi(0) - rb_in.lo(0);
    amrex::Real hi_y = rb_in.hi(1) - rb_in.lo(1);
    amrex::Real hi_z = rb_in.hi(2) - rb_in.lo(2);
    if (!(hi_x > 0.0 && hi_y > 0.0 && hi_z > 0.0)) {
        hi_x = static_cast<amrex::Real>(dom.length(0));
        hi_y = static_cast<amrex::Real>(dom.length(1));
        hi_z = static_cast<amrex::Real>(dom.length(2));
    }
    amrex::RealBox rb({AMREX_D_DECL(0.0, 0.0, 0.0)}, {AMREX_D_DECL(hi_x, hi_y, hi_z)});
    amrex::Array<int, AMREX_SPACEDIM> is_per{AMREX_D_DECL(0, 0, 0)};
    return amrex::Geometry(dom, &rb, amrex::CoordSys::cartesian, is_per.data());
}

amrex::Geometry makeNormalizedNonPeriodicGeometry(const amrex::Geometry& geom_fine, Direction dir) {
    const amrex::Box& domain = geom_fine.Domain();
    const int idir = static_cast<int>(dir);
    amrex::Real h[AMREX_SPACEDIM] = {
        AMREX_D_DECL(geom_fine.CellSize(0), geom_fine.CellSize(1), geom_fine.CellSize(2))};
    if (!(h[0] > 0.0 && h[1] > 0.0 && h[2] > 0.0)) {
        h[0] = 1.0;
        h[1] = 1.0;
        h[2] = 1.0;
    }
    const amrex::Real h_dir = h[idir];
    amrex::RealBox rb({AMREX_D_DECL(0.0, 0.0, 0.0)},
                      {AMREX_D_DECL(static_cast<amrex::Real>(domain.length(0)) * (h[0] / h_dir),
                                    static_cast<amrex::Real>(domain.length(1)) * (h[1] / h_dir),
                                    static_cast<amrex::Real>(domain.length(2)) * (h[2] / h_dir))});
    amrex::Array<int, AMREX_SPACEDIM> is_per{AMREX_D_DECL(0, 0, 0)};
    return amrex::Geometry(domain, &rb, amrex::CoordSys::cartesian, is_per.data());
}

amrex::Real evalFarkasNormalizedDual(const SeparableBlurBinOperator& sop,
                                     const amrex::MultiFab& mf_y, const amrex::MultiFab& mf_lo,
                                     const amrex::MultiFab& mf_hi) {
    const amrex::Real y_inf = mf_y.norm0(0, 0, false);
    if (!(y_inf > 0.0) || !std::isfinite(y_inf)) {
        return 0.0;
    }
    const amrex::Real scale = 1.0 / std::max<amrex::Real>(y_inf, 1.0);
    amrex::MultiFab mf_aty(sop.fineBoxArray(), sop.DistributionMap(), 1, 0);
    sop.adj(mf_y, mf_aty);

    amrex::Real best_d0 = 0.0;
    using Tuple1 = amrex::GpuTuple<amrex::Real>;
    for (const amrex::Real sign : {scale, -scale}) {
        amrex::ReduceOps<amrex::ReduceOpSum> f_op;
        amrex::ReduceData<amrex::Real> f_data(f_op);
        for (amrex::MFIter mfi(mf_aty, amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi) {
            const amrex::Box& bx = mfi.tilebox();
            const auto atya = mf_aty.const_array(mfi);
            f_op.eval(bx, f_data, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
                return Tuple1{std::min<amrex::Real>(-sign * atya(i, j, k, 0), 0.0)};
            });
        }
        const amrex::Real fine_term = amrex::get<0>(f_data.value());

        amrex::ReduceOps<amrex::ReduceOpSum> c_op;
        amrex::ReduceData<amrex::Real> c_data(c_op);
        for (amrex::MFIter mfi(mf_y, amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi) {
            const amrex::Box& bx = mfi.tilebox();
            const auto ya = mf_y.const_array(mfi);
            const auto loa = mf_lo.const_array(mfi);
            const auto hia = mf_hi.const_array(mfi);
            c_op.eval(bx, c_data, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
                const amrex::Real sy = sign * ya(i, j, k, 0);
                return Tuple1{std::max<amrex::Real>(sy, 0.0) * loa(i, j, k, 0) +
                              std::min<amrex::Real>(sy, 0.0) * hia(i, j, k, 0)};
            });
        }
        const amrex::Real coarse_term = amrex::get<0>(c_data.value());

        amrex::Real parts[2] = {fine_term, coarse_term};
        amrex::ParallelDescriptor::ReduceRealSum(parts, 2);
        best_d0 = std::max(best_d0, parts[0] + parts[1]);
    }
    return best_d0;
}

void buildSparseTableFromDense(const std::vector<amrex::Real>& dense, int n_rows, int n_cols,
                               bool transpose, SparseAxisTable& out) {
    out.n_rows = transpose ? n_cols : n_rows;
    out.n_cols = transpose ? n_rows : n_cols;
    out.h_row_ptr.assign(static_cast<std::size_t>(out.n_rows) + 1, 0);
    out.h_col_idx.clear();
    out.h_val.clear();

    for (int r = 0; r < out.n_rows; ++r) {
        out.h_row_ptr[static_cast<std::size_t>(r)] = static_cast<int>(out.h_col_idx.size());
        for (int c = 0; c < out.n_cols; ++c) {
            const amrex::Real v =
                transpose ? dense[static_cast<std::size_t>(c) * static_cast<std::size_t>(n_cols) +
                                  static_cast<std::size_t>(r)]
                          : dense[static_cast<std::size_t>(r) * static_cast<std::size_t>(n_cols) +
                                  static_cast<std::size_t>(c)];
            if (std::abs(v) > 0.0) {
                out.h_col_idx.push_back(c);
                out.h_val.push_back(v);
            }
        }
    }
    out.h_row_ptr[static_cast<std::size_t>(out.n_rows)] = static_cast<int>(out.h_col_idx.size());

    out.d_row_ptr.resize(out.h_row_ptr.size());
    out.d_col_idx.resize(out.h_col_idx.size());
    out.d_val.resize(out.h_val.size());
    amrex::Gpu::copy(amrex::Gpu::hostToDevice, out.h_row_ptr.begin(), out.h_row_ptr.end(),
                     out.d_row_ptr.begin());
    if (!out.h_col_idx.empty()) {
        amrex::Gpu::copy(amrex::Gpu::hostToDevice, out.h_col_idx.begin(), out.h_col_idx.end(),
                         out.d_col_idx.begin());
        amrex::Gpu::copy(amrex::Gpu::hostToDevice, out.h_val.begin(), out.h_val.end(),
                         out.d_val.begin());
    }
    amrex::Gpu::streamSynchronize();
}

void applySeparable3DSweep(const SparseAxisTable& ax, const SparseAxisTable& ay,
                           const SparseAxisTable& az, const amrex::Array4<const amrex::Real>& src,
                           const amrex::Box& src_box, const amrex::Array4<amrex::Real>& dst,
                           const amrex::Box& dst_box) {
    amrex::Box bx1(
        amrex::IntVect(AMREX_D_DECL(dst_box.smallEnd(0), src_box.smallEnd(1), src_box.smallEnd(2))),
        amrex::IntVect(AMREX_D_DECL(dst_box.bigEnd(0), src_box.bigEnd(1), src_box.bigEnd(2))));
    amrex::Box bx2(
        amrex::IntVect(AMREX_D_DECL(dst_box.smallEnd(0), dst_box.smallEnd(1), src_box.smallEnd(2))),
        amrex::IntVect(AMREX_D_DECL(dst_box.bigEnd(0), dst_box.bigEnd(1), src_box.bigEnd(2))));

    amrex::FArrayBox fab1(bx1, 1, amrex::The_Async_Arena());
    amrex::FArrayBox fab2(bx2, 1, amrex::The_Async_Arena());
    const auto a1 = fab1.array();
    const auto a2 = fab2.array();

    const int* rx_ptr = ax.d_row_ptr.data();
    const int* cx_idx = ax.d_col_idx.data();
    const amrex::Real* vx_val = ax.d_val.data();
    amrex::ParallelFor(bx1, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
        amrex::Real acc = 0.0;
        for (int p = rx_ptr[i]; p < rx_ptr[i + 1]; ++p) {
            acc += vx_val[p] * src(cx_idx[p], j, k, 0);
        }
        a1(i, j, k, 0) = acc;
    });

    const int* ry_ptr = ay.d_row_ptr.data();
    const int* cy_idx = ay.d_col_idx.data();
    const amrex::Real* vy_val = ay.d_val.data();
    amrex::ParallelFor(bx2, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
        amrex::Real acc = 0.0;
        for (int p = ry_ptr[j]; p < ry_ptr[j + 1]; ++p) {
            acc += vy_val[p] * a1(i, cy_idx[p], k, 0);
        }
        a2(i, j, k, 0) = acc;
    });

    const int* rz_ptr = az.d_row_ptr.data();
    const int* cz_idx = az.d_col_idx.data();
    const amrex::Real* vz_val = az.d_val.data();
    amrex::ParallelFor(dst_box, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
        amrex::Real acc = 0.0;
        for (int p = rz_ptr[k]; p < rz_ptr[k + 1]; ++p) {
            acc += vz_val[p] * a2(i, j, cz_idx[p], 0);
        }
        dst(i, j, k, 0) = acc;
    });
}

amrex::Real dotMultiFab1Comp(const amrex::MultiFab& a, const amrex::MultiFab& b) {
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
    amrex::Real s = amrex::get<0>(rdata.value());
    amrex::ParallelDescriptor::ReduceRealSum(s);
    return s;
}

struct LBFGSBPair {
    std::unique_ptr<amrex::MultiFab> s;
    std::unique_ptr<amrex::MultiFab> y;
};

using LbfgsEvalFn = std::function<amrex::Real(const amrex::MultiFab&, amrex::MultiFab&)>;

amrex::Real maskedDotMultiFab(const amrex::iMultiFab& mf_free, const amrex::MultiFab& a,
                              const amrex::MultiFab& b, int ncomp) {
    amrex::ReduceOps<amrex::ReduceOpSum> dot_op;
    amrex::ReduceData<amrex::Real> dot_data(dot_op);
    using Tuple1 = amrex::GpuTuple<amrex::Real>;
    for (amrex::MFIter mfi(mf_free, amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        const amrex::Box& bx = mfi.tilebox();
        const auto fa = mf_free.const_array(mfi);
        const auto aa = a.const_array(mfi);
        const auto ba_arr = b.const_array(mfi);
        dot_op.eval(bx, dot_data, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
            amrex::Real acc = 0.0;
            for (int c = 0; c < ncomp; ++c) {
                if (fa(i, j, k, c) != 0) {
                    acc += aa(i, j, k, c) * ba_arr(i, j, k, c);
                }
            }
            return Tuple1{acc};
        });
    }
    amrex::Real val = amrex::get<0>(dot_data.value());
    amrex::ParallelDescriptor::ReduceRealSum(val);
    return val;
}

/** @brief Self-contained distributed reduced-subspace L-BFGS-B minimiser on u >= 0 (2 components).
 */
void runNonNegativeLBFGSB(amrex::MultiFab& mf_u, const LbfgsEvalFn& eval_fg, int maxiter,
                          amrex::Real ftol = 1.0e-14, amrex::Real gtol = 1.0e-10,
                          int history_m = 10, amrex::Real init_bb_step = 1.0,
                          amrex::Real gamma_min = 1.0e-8) {
    const amrex::BoxArray& ba = mf_u.boxArray();
    const amrex::DistributionMapping& dm = mf_u.DistributionMap();
    const int ncomp = mf_u.nComp();

    amrex::MultiFab mf_g(ba, dm, ncomp, 0);
    amrex::MultiFab mf_u_try(ba, dm, ncomp, 0);
    amrex::MultiFab mf_g_try(ba, dm, ncomp, 0);
    amrex::MultiFab mf_d(ba, dm, ncomp, 0);
    amrex::MultiFab mf_q(ba, dm, ncomp, 0);
    amrex::iMultiFab mf_free(ba, dm, ncomp, 0);

    // Clamp initial point to u >= 0
    for (amrex::MFIter mfi(mf_u, amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        const amrex::Box& bx = mfi.tilebox();
        const auto u_arr = mf_u.array(mfi);
        amrex::ParallelFor(bx, ncomp, [=] AMREX_GPU_DEVICE(int i, int j, int k, int n) noexcept {
            if (u_arr(i, j, k, n) < 0.0) {
                u_arr(i, j, k, n) = 0.0;
            }
        });
    }

    amrex::Real f_val = eval_fg(mf_u, mf_g);
    std::deque<LBFGSBPair> hist;
    amrex::Real bb_step = init_bb_step;

    for (int it = 0; it < maxiter; ++it) {
        // 1. Identify free set F = {!(u <= 1e-13 && g > 0)} and projected gradient norms
        amrex::ReduceOps<amrex::ReduceOpMax, amrex::ReduceOpSum> pg_op;
        amrex::ReduceData<amrex::Real, amrex::Real> pg_data(pg_op);
        using Tuple2 = amrex::GpuTuple<amrex::Real, amrex::Real>;

        for (amrex::MFIter mfi(mf_u, amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi) {
            const amrex::Box& bx = mfi.tilebox();
            const auto u_arr = mf_u.const_array(mfi);
            const auto g_arr = mf_g.const_array(mfi);
            const auto f_arr = mf_free.array(mfi);
            const auto q_arr = mf_q.array(mfi);
            pg_op.eval(bx, pg_data, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
                amrex::Real loc_max = 0.0;
                amrex::Real loc_sq = 0.0;
                for (int c = 0; c < ncomp; ++c) {
                    const amrex::Real ui = u_arr(i, j, k, c);
                    const amrex::Real gi = g_arr(i, j, k, c);
                    const amrex::Real pgi = std::max(ui - gi, 0.0) - ui;
                    loc_max = std::max(loc_max, std::abs(pgi));
                    loc_sq += pgi * pgi;
                    const bool binding = (ui <= 1.0e-13 && gi > 0.0);
                    f_arr(i, j, k, c) = binding ? 0 : 1;
                    q_arr(i, j, k, c) = binding ? 0.0 : gi;
                }
                return Tuple2{loc_max, loc_sq};
            });
        }
        auto pg_tup = pg_data.value();
        amrex::Real pg_inf = amrex::get<0>(pg_tup);
        amrex::Real pg_sq = amrex::get<1>(pg_tup);
        amrex::ParallelDescriptor::ReduceRealMax(pg_inf);
        amrex::ParallelDescriptor::ReduceRealSum(pg_sq);
        if (pg_inf <= gtol || pg_sq <= 0.0) {
            break;
        }
        const amrex::Real pg_norm = std::sqrt(pg_sq);

        // 2. Reduced-subspace two-loop L-BFGS on free set F
        const int m_cur = static_cast<int>(hist.size());
        std::vector<amrex::Real> sy_vec(static_cast<std::size_t>(m_cur), 0.0);
        std::vector<amrex::Real> ss_vec(static_cast<std::size_t>(m_cur), 0.0);
        std::vector<amrex::Real> yy_vec(static_cast<std::size_t>(m_cur), 0.0);
        std::vector<bool> pair_ok(static_cast<std::size_t>(m_cur), false);

        if (m_cur > 0) {
            const auto m_sz = static_cast<std::size_t>(m_cur);
            std::vector<amrex::Real> flat_stats(3 * m_sz, 0.0);
            for (int h = 0; h < m_cur; ++h) {
                const auto h_sz = static_cast<std::size_t>(h);
                amrex::ReduceOps<amrex::ReduceOpSum, amrex::ReduceOpSum, amrex::ReduceOpSum> sop3;
                amrex::ReduceData<amrex::Real, amrex::Real, amrex::Real> sdata3(sop3);
                using Tuple3 = amrex::GpuTuple<amrex::Real, amrex::Real, amrex::Real>;
                for (amrex::MFIter mfi(mf_free, amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi) {
                    const amrex::Box& bx = mfi.tilebox();
                    const auto fa = mf_free.const_array(mfi);
                    const auto sa = hist[h_sz].s->const_array(mfi);
                    const auto ya = hist[h_sz].y->const_array(mfi);
                    sop3.eval(bx, sdata3, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
                        amrex::Real l_sy = 0.0, l_ss = 0.0, l_yy = 0.0;
                        for (int c = 0; c < ncomp; ++c) {
                            if (fa(i, j, k, c) != 0) {
                                const amrex::Real sv = sa(i, j, k, c);
                                const amrex::Real yv = ya(i, j, k, c);
                                l_sy += sv * yv;
                                l_ss += sv * sv;
                                l_yy += yv * yv;
                            }
                        }
                        return Tuple3{l_sy, l_ss, l_yy};
                    });
                }
                auto tv = sdata3.value();
                flat_stats[3 * h_sz + 0] = amrex::get<0>(tv);
                flat_stats[3 * h_sz + 1] = amrex::get<1>(tv);
                flat_stats[3 * h_sz + 2] = amrex::get<2>(tv);
            }
            amrex::ParallelDescriptor::ReduceRealSum(flat_stats.data(), 3 * m_cur);
            for (int h = 0; h < m_cur; ++h) {
                const auto h_sz = static_cast<std::size_t>(h);
                sy_vec[h_sz] = flat_stats[3 * h_sz + 0];
                ss_vec[h_sz] = flat_stats[3 * h_sz + 1];
                yy_vec[h_sz] = flat_stats[3 * h_sz + 2];
                const amrex::Real denom = std::sqrt(ss_vec[h_sz] * yy_vec[h_sz]);
                pair_ok[h_sz] = (denom > 0.0 && sy_vec[h_sz] > 1.0e-12 * denom);
            }
        }

        std::vector<amrex::Real> alpha(static_cast<std::size_t>(m_cur), 0.0);
        int last_valid = -1;
        for (int h = m_cur - 1; h >= 0; --h) {
            if (!pair_ok[static_cast<std::size_t>(h)]) {
                continue;
            }
            if (last_valid < 0) {
                last_valid = h;
            }
            const amrex::Real ah =
                maskedDotMultiFab(mf_free, *hist[static_cast<std::size_t>(h)].s, mf_q, ncomp) /
                sy_vec[static_cast<std::size_t>(h)];
            alpha[static_cast<std::size_t>(h)] = ah;
            for (amrex::MFIter mfi(mf_q, amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi) {
                const amrex::Box& bx = mfi.tilebox();
                const auto fa = mf_free.const_array(mfi);
                const auto qa = mf_q.array(mfi);
                const auto ya = hist[static_cast<std::size_t>(h)].y->const_array(mfi);
                amrex::ParallelFor(bx, ncomp,
                                   [=] AMREX_GPU_DEVICE(int i, int j, int k, int c) noexcept {
                                       if (fa(i, j, k, c) != 0) {
                                           qa(i, j, k, c) -= ah * ya(i, j, k, c);
                                       }
                                   });
            }
        }

        amrex::Real gamma = bb_step;
        if (last_valid >= 0 && yy_vec[static_cast<std::size_t>(last_valid)] > 0.0) {
            gamma = sy_vec[static_cast<std::size_t>(last_valid)] /
                    yy_vec[static_cast<std::size_t>(last_valid)];
        } else if (it == 0) {
            gamma = std::min<amrex::Real>(init_bb_step,
                                          init_bb_step / std::max<amrex::Real>(pg_inf, 1.0));
        }
        gamma = std::clamp<amrex::Real>(gamma, gamma_min, 1.0e8);

        mf_q.mult(gamma, 0, ncomp, 0);

        for (int h = 0; h < m_cur; ++h) {
            if (!pair_ok[static_cast<std::size_t>(h)]) {
                continue;
            }
            const amrex::Real bh =
                maskedDotMultiFab(mf_free, *hist[static_cast<std::size_t>(h)].y, mf_q, ncomp) /
                sy_vec[static_cast<std::size_t>(h)];
            const amrex::Real diff = alpha[static_cast<std::size_t>(h)] - bh;
            for (amrex::MFIter mfi(mf_q, amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi) {
                const amrex::Box& bx = mfi.tilebox();
                const auto fa = mf_free.const_array(mfi);
                const auto qa = mf_q.array(mfi);
                const auto sa = hist[static_cast<std::size_t>(h)].s->const_array(mfi);
                amrex::ParallelFor(bx, ncomp,
                                   [=] AMREX_GPU_DEVICE(int i, int j, int k, int c) noexcept {
                                       if (fa(i, j, k, c) != 0) {
                                           qa(i, j, k, c) += diff * sa(i, j, k, c);
                                       }
                                   });
            }
        }

        // Set d = -q on free set, check right-hand directional derivative along P_+(u + alpha d)
        amrex::ReduceOps<amrex::ReduceOpSum, amrex::ReduceOpSum> slope_op;
        amrex::ReduceData<amrex::Real, amrex::Real> slope_data(slope_op);
        for (amrex::MFIter mfi(mf_d, amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi) {
            const amrex::Box& bx = mfi.tilebox();
            const auto fa = mf_free.const_array(mfi);
            const auto ua = mf_u.const_array(mfi);
            const auto ga = mf_g.const_array(mfi);
            const auto qa = mf_q.const_array(mfi);
            const auto da = mf_d.array(mfi);
            slope_op.eval(bx, slope_data, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
                amrex::Real l_slope = 0.0;
                amrex::Real l_dn2 = 0.0;
                for (int c = 0; c < ncomp; ++c) {
                    const amrex::Real di = (fa(i, j, k, c) != 0) ? -qa(i, j, k, c) : 0.0;
                    da(i, j, k, c) = di;
                    const amrex::Real d_tan = (ua(i, j, k, c) <= 1.0e-13 && di < 0.0) ? 0.0 : di;
                    l_slope += ga(i, j, k, c) * d_tan;
                    l_dn2 += d_tan * d_tan;
                }
                return Tuple2{l_slope, l_dn2};
            });
        }
        auto sl_tup = slope_data.value();
        amrex::Real slope = amrex::get<0>(sl_tup);
        amrex::Real d_tan_sq = amrex::get<1>(sl_tup);
        amrex::ParallelDescriptor::ReduceRealSum(slope);
        amrex::ParallelDescriptor::ReduceRealSum(d_tan_sq);

        if (d_tan_sq <= 0.0 || slope >= -1.0e-10 * pg_norm * std::sqrt(d_tan_sq)) {
            // Fallback to Barzilai-Borwein steepest feasible direction
            hist.clear();
            const amrex::Real step_fb =
                std::clamp<amrex::Real>(bb_step, std::min<amrex::Real>(1.0e-6, gamma_min), 1.0e4);
            for (amrex::MFIter mfi(mf_d, amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi) {
                const amrex::Box& bx = mfi.tilebox();
                const auto fa = mf_free.const_array(mfi);
                const auto ga = mf_g.const_array(mfi);
                const auto da = mf_d.array(mfi);
                amrex::ParallelFor(
                    bx, ncomp, [=] AMREX_GPU_DEVICE(int i, int j, int k, int c) noexcept {
                        da(i, j, k, c) = (fa(i, j, k, c) != 0) ? (-step_fb * ga(i, j, k, c)) : 0.0;
                    });
            }
        }

        // 3. Projected Armijo line search with safeguarded quadratic interpolation
        amrex::Real step_len = 1.0;
        amrex::Real f_try = f_val;
        bool accepted = false;
        for (int ls = 0; ls < 35; ++ls) {
            amrex::ReduceOps<amrex::ReduceOpSum> dg_op;
            amrex::ReduceData<amrex::Real> dg_data(dg_op);
            using Tuple1 = amrex::GpuTuple<amrex::Real>;
            for (amrex::MFIter mfi(mf_u_try, amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi) {
                const amrex::Box& bx = mfi.tilebox();
                const auto ua = mf_u.const_array(mfi);
                const auto da = mf_d.const_array(mfi);
                const auto ga = mf_g.const_array(mfi);
                const auto ut = mf_u_try.array(mfi);
                dg_op.eval(bx, dg_data, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
                    amrex::Real acc = 0.0;
                    for (int c = 0; c < ncomp; ++c) {
                        const amrex::Real unew =
                            std::max(ua(i, j, k, c) + step_len * da(i, j, k, c), 0.0);
                        ut(i, j, k, c) = unew;
                        acc += ga(i, j, k, c) * (unew - ua(i, j, k, c));
                    }
                    return Tuple1{acc};
                });
            }
            amrex::Real g_dot_du = amrex::get<0>(dg_data.value());
            amrex::ParallelDescriptor::ReduceRealSum(g_dot_du);

            f_try = eval_fg(mf_u_try, mf_g_try);
            if (f_try <= f_val + 1.0e-4 * g_dot_du + 1.0e-15 * std::max(1.0, std::abs(f_val))) {
                accepted = true;
                break;
            }
            step_len *= 0.5;
        }

        if (!accepted) {
            break;
        }

        // 4. Record L-BFGS pair (s = u_try - u, y = g_try - g)
        auto s_mf = std::make_unique<amrex::MultiFab>(ba, dm, ncomp, 0);
        auto y_mf = std::make_unique<amrex::MultiFab>(ba, dm, ncomp, 0);
        amrex::ReduceOps<amrex::ReduceOpSum, amrex::ReduceOpSum, amrex::ReduceOpSum> cur_op;
        amrex::ReduceData<amrex::Real, amrex::Real, amrex::Real> cur_data(cur_op);
        using Tuple3 = amrex::GpuTuple<amrex::Real, amrex::Real, amrex::Real>;
        for (amrex::MFIter mfi(mf_u, amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi) {
            const amrex::Box& bx = mfi.tilebox();
            const auto ua = mf_u.array(mfi);
            const auto ga = mf_g.array(mfi);
            const auto ut = mf_u_try.const_array(mfi);
            const auto gt = mf_g_try.const_array(mfi);
            const auto sa = s_mf->array(mfi);
            const auto ya = y_mf->array(mfi);
            cur_op.eval(bx, cur_data, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
                amrex::Real l_sy = 0.0, l_ss = 0.0, l_yy = 0.0;
                for (int c = 0; c < ncomp; ++c) {
                    const amrex::Real sv = ut(i, j, k, c) - ua(i, j, k, c);
                    const amrex::Real yv = gt(i, j, k, c) - ga(i, j, k, c);
                    sa(i, j, k, c) = sv;
                    ya(i, j, k, c) = yv;
                    ua(i, j, k, c) = ut(i, j, k, c);
                    ga(i, j, k, c) = gt(i, j, k, c);
                    l_sy += sv * yv;
                    l_ss += sv * sv;
                    l_yy += yv * yv;
                }
                return Tuple3{l_sy, l_ss, l_yy};
            });
        }
        auto ct = cur_data.value();
        amrex::Real full_stats[3] = {amrex::get<0>(ct), amrex::get<1>(ct), amrex::get<2>(ct)};
        amrex::ParallelDescriptor::ReduceRealSum(full_stats, 3);

        if (full_stats[0] > 0.0 && full_stats[1] > 0.0) {
            bb_step = full_stats[1] / full_stats[0];
        }
        const amrex::Real sy_denom = std::sqrt(full_stats[1] * full_stats[2]);
        if (sy_denom > 0.0 && full_stats[0] > 1.0e-12 * sy_denom) {
            if (static_cast<int>(hist.size()) >= history_m) {
                hist.pop_front();
            }
            hist.push_back(LBFGSBPair{std::move(s_mf), std::move(y_mf)});
        }

        const amrex::Real rel_df = std::abs(f_val - f_try) /
                                   std::max<amrex::Real>({std::abs(f_val), std::abs(f_try), 1.0});
        f_val = f_try;
        if (rel_df <= ftol) {
            break;
        }
    }
}

using FistaObjFn = std::function<VariationalEval(const amrex::MultiFab&, amrex::MultiFab&)>;

struct ProjDualEval {
    const SeparableBlurBinOperator& sop;
    const amrex::MultiFab& mf_x0;
    const amrex::MultiFab& mf_lo;
    const amrex::MultiFab& mf_hi;
    amrex::MultiFab& mf_y_cur;
    amrex::MultiFab& mf_As;
    amrex::MultiFab& mf_aty;
    amrex::MultiFab& mf_s;

    amrex::Real operator()(const amrex::MultiFab& u_in, amrex::MultiFab& g_out) const {
        for (amrex::MFIter mfi(mf_y_cur, amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi) {
            const amrex::Box& bx = mfi.tilebox();
            const auto yc = mf_y_cur.array(mfi);
            const auto ua = u_in.const_array(mfi);
            amrex::ParallelFor(bx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
                yc(i, j, k, 0) = ua(i, j, k, 0) - ua(i, j, k, 1);
            });
        }

        sop.adj(mf_y_cur, mf_aty);

        amrex::ReduceOps<amrex::ReduceOpSum> f_op;
        amrex::ReduceData<amrex::Real> f_data(f_op);
        using Tuple1 = amrex::GpuTuple<amrex::Real>;
        for (amrex::MFIter mfi(mf_s, amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi) {
            const amrex::Box& bx = mfi.tilebox();
            const auto sa = mf_s.array(mfi);
            const auto x0a = mf_x0.const_array(mfi);
            const auto atya = mf_aty.const_array(mfi);
            f_op.eval(bx, f_data, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
                const amrex::Real x0v = x0a(i, j, k, 0);
                const amrex::Real a_v = atya(i, j, k, 0);
                const amrex::Real sv = std::clamp<amrex::Real>(x0v + a_v, 0.0, 1.0);
                sa(i, j, k, 0) = sv;
                const amrex::Real diff = sv - x0v;
                return Tuple1{0.5 * diff * diff - a_v * sv};
            });
        }
        const amrex::Real fine_part = amrex::get<0>(f_data.value());

        sop.fwd(mf_s, mf_As);

        amrex::ReduceOps<amrex::ReduceOpSum> c_op;
        amrex::ReduceData<amrex::Real> c_data(c_op);
        for (amrex::MFIter mfi(g_out, amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi) {
            const amrex::Box& bx = mfi.tilebox();
            const auto ga = g_out.array(mfi);
            const auto ua = u_in.const_array(mfi);
            const auto asa = mf_As.const_array(mfi);
            const auto loa = mf_lo.const_array(mfi);
            const auto hia = mf_hi.const_array(mfi);
            c_op.eval(bx, c_data, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
                const amrex::Real asv = asa(i, j, k, 0);
                const amrex::Real lov = loa(i, j, k, 0);
                const amrex::Real hiv = hia(i, j, k, 0);
                ga(i, j, k, 0) = asv - lov;
                ga(i, j, k, 1) = hiv - asv;
                return Tuple1{ua(i, j, k, 0) * lov - ua(i, j, k, 1) * hiv};
            });
        }
        const amrex::Real coarse_part = amrex::get<0>(c_data.value());

        amrex::Real parts[2] = {fine_part, coarse_part};
        amrex::ParallelDescriptor::ReduceRealSum(parts, 2);
        return -(parts[0] + parts[1]);
    }
};

struct HomotopyDualEval {
    const SeparableBlurBinOperator& sop;
    const amrex::MultiFab& mf_c;
    const amrex::MultiFab& mf_theta_ref;
    const amrex::MultiFab& mf_lo;
    const amrex::MultiFab& mf_hi;
    amrex::MultiFab& mf_y_cur;
    amrex::MultiFab& mf_As;
    amrex::MultiFab& mf_aty;
    amrex::MultiFab& mf_s;
    amrex::Real tau;
    amrex::Real inv_tau;

    amrex::Real operator()(const amrex::MultiFab& u_in, amrex::MultiFab& g_out) const {
        const amrex::Real tau_v = tau;
        const amrex::Real inv_tau_v = inv_tau;
        for (amrex::MFIter mfi(mf_y_cur, amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi) {
            const amrex::Box& bx = mfi.tilebox();
            const auto yc = mf_y_cur.array(mfi);
            const auto ua = u_in.const_array(mfi);
            amrex::ParallelFor(bx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
                yc(i, j, k, 0) = ua(i, j, k, 0) - ua(i, j, k, 1);
            });
        }

        sop.adj(mf_y_cur, mf_aty);

        amrex::ReduceOps<amrex::ReduceOpSum> f_op;
        amrex::ReduceData<amrex::Real> f_data(f_op);
        using Tuple1 = amrex::GpuTuple<amrex::Real>;
        for (amrex::MFIter mfi(mf_s, amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi) {
            const amrex::Box& bx = mfi.tilebox();
            const auto sa = mf_s.array(mfi);
            const auto ca = mf_c.const_array(mfi);
            const auto tha = mf_theta_ref.const_array(mfi);
            const auto atya = mf_aty.const_array(mfi);
            f_op.eval(bx, f_data, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
                const amrex::Real rc = ca(i, j, k, 0) - atya(i, j, k, 0);
                const amrex::Real thv = tha(i, j, k, 0);
                const amrex::Real sv = std::clamp<amrex::Real>(thv - rc * inv_tau_v, 0.0, 1.0);
                sa(i, j, k, 0) = sv;
                const amrex::Real d = sv - thv;
                return Tuple1{rc * sv + 0.5 * tau_v * d * d};
            });
        }
        const amrex::Real fine_part = amrex::get<0>(f_data.value());

        sop.fwd(mf_s, mf_As);

        amrex::ReduceOps<amrex::ReduceOpSum> c_op;
        amrex::ReduceData<amrex::Real> c_data(c_op);
        for (amrex::MFIter mfi(g_out, amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi) {
            const amrex::Box& bx = mfi.tilebox();
            const auto ga = g_out.array(mfi);
            const auto ua = u_in.const_array(mfi);
            const auto asa = mf_As.const_array(mfi);
            const auto loa = mf_lo.const_array(mfi);
            const auto hia = mf_hi.const_array(mfi);
            c_op.eval(bx, c_data, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
                const amrex::Real asv = asa(i, j, k, 0);
                const amrex::Real lov = loa(i, j, k, 0);
                const amrex::Real hiv = hia(i, j, k, 0);
                ga(i, j, k, 0) = asv - lov;
                ga(i, j, k, 1) = hiv - asv;
                return Tuple1{ua(i, j, k, 0) * lov - ua(i, j, k, 1) * hiv};
            });
        }
        const amrex::Real coarse_part = amrex::get<0>(c_data.value());

        amrex::Real parts[2] = {fine_part, coarse_part};
        amrex::ParallelDescriptor::ReduceRealSum(parts, 2);
        return -(parts[0] + parts[1]);
    }
};

EndpointBoundSummary runFistaSeparable(const FistaObjFn& obj_fn,
                                       const SeparableBlurBinOperator& sop,
                                       const amrex::MultiFab& mf_lo, const amrex::MultiFab& mf_hi,
                                       const amrex::MultiFab& mf_th0, int max_iters,
                                       amrex::Real rtol, int check_every, amrex::Real time_limit,
                                       int verbose, amrex::MultiFab* mf_best_theta_out,
                                       amrex::MultiFab* mf_best_y_out = nullptr) {
    const amrex::Real t0 = amrex::second();
    const amrex::BoxArray& ba_f = sop.fineBoxArray();
    const amrex::BoxArray& ba_c = sop.coarseBoxArray();
    const amrex::DistributionMapping& dm = sop.DistributionMap();
    const amrex::Real n_fine_real = static_cast<amrex::Real>(sop.numFineCells());

    amrex::MultiFab mf_th(ba_f, dm, 1, 0);
    amrex::MultiFab mf_z(ba_f, dm, 1, 0);
    amrex::MultiFab mf_th_new(ba_f, dm, 1, 0);
    amrex::MultiFab mf_grad_z(ba_f, dm, 1, 0);
    amrex::MultiFab mf_g_new(ba_f, dm, 1, 0);
    amrex::MultiFab mf_best_th(ba_f, dm, 1, 0);
    amrex::MultiFab mf_best_g(ba_f, dm, 1, 0);
    amrex::MultiFab mf_trial_x(ba_f, dm, 1, 0);
    amrex::MultiFab mf_As(ba_c, dm, 1, 0);
    amrex::MultiFab mf_y_proj(ba_c, dm, 1, 0);
    amrex::MultiFab mf_y_lb(ba_c, dm, 1, 0);
    amrex::MultiFab mf_best_y(ba_c, dm, 1, 0);
    mf_y_proj.setVal(0.0);
    mf_y_lb.setVal(0.0);
    mf_best_y.setVal(0.0);
    bool has_y_lb = false;

    CertifiedBoundsSolver::projectSeparablePolytope(sop, mf_th0, mf_lo, mf_hi, mf_th, mf_y_proj,
                                                    false, 70);
    amrex::Copy(mf_z, mf_th, 0, 0, 1, 0);

    amrex::Real t_fista = 1.0;
    VariationalEval res_z = obj_fn(mf_z, mf_grad_z);
    amrex::Real f_z = res_z.objective;
    amrex::Real f_th = f_z;

    amrex::Real best_f = f_z;
    VariationalEval best_res = res_z;
    amrex::Copy(mf_best_th, mf_th, 0, 0, 1, 0);
    amrex::Copy(mf_best_g, mf_grad_z, 0, 0, 1, 0);

    const amrex::Real grad_z_norm = std::sqrt(dotMultiFab1Comp(mf_grad_z, mf_grad_z));
    amrex::Real L = std::max<amrex::Real>(
        grad_z_norm / std::sqrt(std::max<amrex::Real>(n_fine_real, 1.0)) * 4.0, 1.0e-5);

    amrex::Real best_lb = -std::numeric_limits<amrex::Real>::infinity();
    amrex::Real best_uncorr = -std::numeric_limits<amrex::Real>::infinity();
    amrex::Real best_cert_err = 0.0;
    amrex::Real best_rel_res = best_res.rel_residual;

    EndpointBoundSummary summary;
    int iters_done = 0;

    if (max_iters <= 0) {
        const amrex::Real lp_lb = CertifiedBoundsSolver::separableExactDualLB(
            sop, mf_best_g, mf_best_th, mf_lo, mf_hi, mf_y_lb, false);
        const amrex::Real g_dot_th = dotMultiFab1Comp(mf_best_g, mf_best_th);
        best_uncorr = best_f + (lp_lb - g_dot_th);
        best_lb = best_uncorr - best_res.cert_err;
        best_cert_err = best_res.cert_err;
        best_rel_res = best_res.rel_residual;
        amrex::Copy(mf_best_y, mf_y_lb, 0, 0, 1, 0);
    }

    for (int k = 0; k < max_iters; ++k) {
        iters_done = k + 1;
        amrex::Real f_new = f_z;
        VariationalEval r_new = res_z;

        for (int bt = 0; bt < 15; ++bt) {
            const amrex::Real inv_L = 1.0 / L;
            for (amrex::MFIter mfi(mf_trial_x, amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi) {
                const amrex::Box& bx = mfi.tilebox();
                const auto tx = mf_trial_x.array(mfi);
                const auto za = mf_z.const_array(mfi);
                const auto gza = mf_grad_z.const_array(mfi);
                amrex::ParallelFor(bx, [=] AMREX_GPU_DEVICE(int i, int j, int kk) noexcept {
                    tx(i, j, kk, 0) = za(i, j, kk, 0) - inv_L * gza(i, j, kk, 0);
                });
            }

            CertifiedBoundsSolver::projectSeparablePolytope(sop, mf_trial_x, mf_lo, mf_hi,
                                                            mf_th_new, mf_y_proj, true, 60);
            r_new = obj_fn(mf_th_new, mf_g_new);
            f_new = r_new.objective;

            amrex::ReduceOps<amrex::ReduceOpSum, amrex::ReduceOpSum> q_op;
            amrex::ReduceData<amrex::Real, amrex::Real> q_data(q_op);
            using Tuple2 = amrex::GpuTuple<amrex::Real, amrex::Real>;
            for (amrex::MFIter mfi(mf_th_new, amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi) {
                const amrex::Box& bx = mfi.tilebox();
                const auto tna = mf_th_new.const_array(mfi);
                const auto za = mf_z.const_array(mfi);
                const auto gza = mf_grad_z.const_array(mfi);
                q_op.eval(bx, q_data, [=] AMREX_GPU_DEVICE(int i, int j, int kk) noexcept {
                    const amrex::Real dz = tna(i, j, kk, 0) - za(i, j, kk, 0);
                    return Tuple2{gza(i, j, kk, 0) * dz, dz * dz};
                });
            }
            auto qt = q_data.value();
            amrex::Real q_sums[2] = {amrex::get<0>(qt), amrex::get<1>(qt)};
            amrex::ParallelDescriptor::ReduceRealSum(q_sums, 2);

            if (f_new <= f_z + q_sums[0] + 0.5 * L * q_sums[1] + 1.0e-12) {
                break;
            }
            L *= 2.0;
        }

        // Feasibility safeguard
        sop.fwd(mf_th_new, mf_As);
        amrex::ReduceOps<amrex::ReduceOpMax> feas_op;
        amrex::ReduceData<amrex::Real> feas_data(feas_op);
        using Tuple1 = amrex::GpuTuple<amrex::Real>;
        for (amrex::MFIter mfi(mf_As, amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi) {
            const amrex::Box& bx = mfi.tilebox();
            const auto asa = mf_As.const_array(mfi);
            const auto loa = mf_lo.const_array(mfi);
            const auto hia = mf_hi.const_array(mfi);
            feas_op.eval(bx, feas_data, [=] AMREX_GPU_DEVICE(int i, int j, int kk) noexcept {
                const amrex::Real v_lo = loa(i, j, kk, 0) - asa(i, j, kk, 0);
                const amrex::Real v_hi = asa(i, j, kk, 0) - hia(i, j, kk, 0);
                return Tuple1{std::max<amrex::Real>({0.0, v_lo, v_hi})};
            });
        }
        amrex::Real feas_viol = amrex::get<0>(feas_data.value());
        amrex::ParallelDescriptor::ReduceRealMax(feas_viol);
        if (feas_viol > 1.0e-5) {
            amrex::Copy(mf_trial_x, mf_th_new, 0, 0, 1, 0);
            CertifiedBoundsSolver::projectSeparablePolytope(sop, mf_trial_x, mf_lo, mf_hi,
                                                            mf_th_new, mf_y_proj, true, 150);
            r_new = obj_fn(mf_th_new, mf_g_new);
            f_new = r_new.objective;
        }

        if (f_new < best_f) {
            best_f = f_new;
            best_res = r_new;
            amrex::Copy(mf_best_th, mf_th_new, 0, 0, 1, 0);
            amrex::Copy(mf_best_g, mf_g_new, 0, 0, 1, 0);
        }

        amrex::Real t_next = 1.0;
        if (f_new > f_th) {
            t_next = 1.0;
            amrex::Copy(mf_z, mf_th_new, 0, 0, 1, 0);
            f_z = f_new;
            amrex::Copy(mf_grad_z, mf_g_new, 0, 0, 1, 0);
        } else {
            t_next = 0.5 * (1.0 + std::sqrt(1.0 + 4.0 * t_fista * t_fista));
            const amrex::Real beta = (t_fista - 1.0) / t_next;
            for (amrex::MFIter mfi(mf_z, amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi) {
                const amrex::Box& bx = mfi.tilebox();
                const auto za = mf_z.array(mfi);
                const auto tna = mf_th_new.const_array(mfi);
                const auto ta = mf_th.const_array(mfi);
                amrex::ParallelFor(bx, [=] AMREX_GPU_DEVICE(int i, int j, int kk) noexcept {
                    const amrex::Real val =
                        tna(i, j, kk, 0) + beta * (tna(i, j, kk, 0) - ta(i, j, kk, 0));
                    za(i, j, kk, 0) = std::clamp<amrex::Real>(val, 0.0, 1.0);
                });
            }
            res_z = obj_fn(mf_z, mf_grad_z);
            f_z = res_z.objective;
        }

        amrex::Copy(mf_th, mf_th_new, 0, 0, 1, 0);
        f_th = f_new;
        t_fista = t_next;
        L *= 0.9;

        amrex::Real elapsed = amrex::second() - t0;
        amrex::ParallelDescriptor::Bcast(&elapsed, 1,
                                         amrex::ParallelDescriptor::IOProcessorNumber());
        const bool is_check = ((k + 1) % std::max(1, check_every) == 0) || (k == max_iters - 1) ||
                              (elapsed > time_limit);

        if (is_check) {
            const amrex::Real lp_lb = CertifiedBoundsSolver::separableExactDualLB(
                sop, mf_best_g, mf_best_th, mf_lo, mf_hi, mf_y_lb, has_y_lb);
            has_y_lb = true;
            const amrex::Real g_dot_th = dotMultiFab1Comp(mf_best_g, mf_best_th);
            const amrex::Real uncorr = best_f + (lp_lb - g_dot_th);
            const amrex::Real cert = uncorr - best_res.cert_err;
            if (cert >= best_lb) {
                best_lb = cert;
                best_uncorr = uncorr;
                best_cert_err = best_res.cert_err;
                best_rel_res = best_res.rel_residual;
                amrex::Copy(mf_best_y, mf_y_lb, 0, 0, 1, 0);
            }
            const amrex::Real gap =
                (best_f - best_lb) / std::max<amrex::Real>(std::abs(best_f), 1.0e-12);
            elapsed = amrex::second() - t0;
            amrex::ParallelDescriptor::Bcast(&elapsed, 1,
                                             amrex::ParallelDescriptor::IOProcessorNumber());
            summary.history.push_back(
                FistaHistoryEntry{k + 1, best_f, best_lb, gap, best_res.rel_residual, elapsed});

            if (verbose > 0 && amrex::ParallelDescriptor::IOProcessor()) {
                amrex::Print() << "  [FISTA it " << std::setw(4) << (k + 1)
                               << "] f=" << std::scientific << std::setprecision(6) << best_f
                               << " lb=" << best_lb << " rel_gap=" << std::setprecision(3) << gap
                               << " t=" << std::fixed << std::setprecision(2) << elapsed << "s\n";
            }
            if (gap <= rtol || elapsed > time_limit) {
                break;
            }
        }
    }

    if (mf_best_theta_out != nullptr) {
        amrex::Copy(*mf_best_theta_out, mf_best_th, 0, 0, 1, 0);
    }
    if (mf_best_y_out != nullptr) {
        amrex::Copy(*mf_best_y_out, mf_best_y, 0, 0, 1, 0);
    }

    summary.extensive_primal = best_f;
    summary.extensive_certified = best_lb;
    summary.dual_lb_uncorrected = best_uncorr;
    summary.solver_cert_err = best_cert_err;
    summary.solver_rel_residual = best_rel_res;
    summary.fista_iters = iters_done;
    summary.elapsed_s = amrex::second() - t0;
    return summary;
}

inline void fillDanskinSensitivity(const amrex::MultiFab& mf_y, amrex::Real u_scale,
                                   amrex::Real eps_scale, amrex::MultiFab* mf_du_out,
                                   amrex::MultiFab* mf_deps_out) {
    if (mf_du_out == nullptr && mf_deps_out == nullptr) {
        return;
    }
    if (mf_du_out != nullptr) {
        for (amrex::MFIter mfi(*mf_du_out, amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi) {
            const amrex::Box& bx = mfi.tilebox();
            const auto dua = mf_du_out->array(mfi);
            const auto ya = mf_y.const_array(mfi);
            amrex::ParallelFor(bx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
                dua(i, j, k, 0) = u_scale * ya(i, j, k, 0);
            });
        }
    }
    if (mf_deps_out != nullptr) {
        for (amrex::MFIter mfi(*mf_deps_out, amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi) {
            const amrex::Box& bx = mfi.tilebox();
            const auto dea = mf_deps_out->array(mfi);
            const auto ya = mf_y.const_array(mfi);
            amrex::ParallelFor(bx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
                dea(i, j, k, 0) = eps_scale * std::abs(ya(i, j, k, 0));
            });
        }
    }
}

} // namespace detail

using namespace detail;

// ===========================================================================
// VariationalNetworkObjective
// ===========================================================================

VariationalNetworkObjective::VariationalNetworkObjective(
    const amrex::Geometry& geom_fine, const amrex::BoxArray& ba_fine,
    const amrex::DistributionMapping& dm_fine, Direction dir, bool use_hypre,
    SolverType hypre_solver, amrex::Real inner_tol, int inner_maxiter, int verbose)
    : m_geom_unit(makeNormalizedNonPeriodicGeometry(geom_fine, dir)), m_ba(ba_fine), m_dm(dm_fine),
      m_dir(dir), m_use_hypre(use_hypre), m_hypre_solver(hypre_solver), m_inner_tol(inner_tol),
      m_inner_maxiter(inner_maxiter), m_verbose(verbose), m_mf_dc(ba_fine, dm_fine, 1, 1) {
    const amrex::Box& dom = m_geom_unit.Domain();
    const int idir = static_cast<int>(m_dir);
    const amrex::Real n_dir = static_cast<amrex::Real>(dom.length(idir));
    const amrex::Real n_cross = static_cast<amrex::Real>(dom.numPts()) / n_dir;
    m_j_uniform = n_cross / n_dir;
    for (int d = 0; d < AMREX_SPACEDIM; ++d) {
        const amrex::Real hd = m_geom_unit.CellSize(d);
        m_axis_weight[d] = 1.0 / (hd * hd);
    }
    m_mf_dc.setVal(1.0);
}

const amrex::MultiFab& VariationalNetworkObjective::solveWithConductivity(bool first_eval) {
    if (m_use_hypre) {
        if (first_eval || !m_hypre) {
            m_hypre = std::make_unique<TortuosityHypre>(
                m_geom_unit, m_ba, m_dm, m_mf_dc, m_dir, m_hypre_solver, ".", 1.0, 0.0, m_verbose,
                false, PrecondType::PFMG, BCType::DirichletHalfCellFace, true);
            m_hypre->setSolverTolerance(m_inner_tol);
            m_hypre->setMaxIterations(m_inner_maxiter);
        } else {
            m_hypre->setDiffCoeffField(m_mf_dc, true, true);
        }
        m_hypre->solve();
        m_has_solved = true;
        return m_hypre->getSolutionField();
    }

    if (first_eval || !m_mlmg) {
        m_mlmg = std::make_unique<TortuosityMLMG>(
            m_geom_unit, m_ba, m_dm, m_mf_dc, m_dir, ".", 1.0, 0.0, m_verbose, false, m_inner_tol,
            m_inner_maxiter, 30, MLMGPrecision::Float64, true);
    } else {
        m_mlmg->setDiffCoeffField(m_mf_dc, true, true);
    }
    m_mlmg->solve();
    m_has_solved = true;
    return m_mlmg->getSolutionField();
}

VariationalEval VariationalNetworkObjective::evalLower(const amrex::MultiFab& mf_theta,
                                                       amrex::Real s1, amrex::Real s2,
                                                       amrex::MultiFab& mf_grad) {
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(s1 > 0.0 && s2 > 0.0,
                                     "VariationalNetworkObjective::evalLower requires s1, s2 > 0");
    for (amrex::MFIter mfi(m_mf_dc, amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        const amrex::Box& bx = mfi.tilebox();
        const auto dca = m_mf_dc.array(mfi);
        const auto tha = mf_theta.const_array(mfi);
        amrex::ParallelFor(bx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
            const amrex::Real th = std::clamp<amrex::Real>(tha(i, j, k, 0), 0.0, 1.0);
            const amrex::Real rho = th / s1 + (1.0 - th) / s2;
            dca(i, j, k, 0) = 1.0 / rho;
        });
    }
    m_mf_dc.FillBoundary(m_geom_unit.periodicity());

    const amrex::MultiFab& mf_v = solveWithConductivity(!m_has_solved);

    const amrex::Box dom = m_geom_unit.Domain();
    const int idir = static_cast<int>(m_dir);
    const int dom_lo_dir = dom.smallEnd(idir);
    const int dom_hi_dir = dom.bigEnd(idir);
    const amrex::Real drho = (1.0 / s1) - (1.0 / s2);
    const auto w_ax = m_axis_weight;

    amrex::ReduceOps<amrex::ReduceOpSum, amrex::ReduceOpSum, amrex::ReduceOpSum, amrex::ReduceOpSum>
        rop;
    amrex::ReduceData<amrex::Real, amrex::Real, amrex::Real, amrex::Real> rdata(rop);
    using Tuple4 = amrex::GpuTuple<amrex::Real, amrex::Real, amrex::Real, amrex::Real>;

    for (amrex::MFIter mfi(m_mf_dc, amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        const amrex::Box& bx = mfi.tilebox();
        const auto dca = m_mf_dc.const_array(mfi);
        const auto va = mf_v.const_array(mfi);
        const auto ga = mf_grad.array(mfi);

        rop.eval(bx, rdata, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
            const amrex::IntVect iv(i, j, k);
            const amrex::Real dp = dca(i, j, k, 0);
            const amrex::Real vp = va(i, j, k, 0);
            amrex::Real j_loc = 0.0;
            amrex::Real rv = 0.0;
            amrex::Real rhs_p = 0.0;
            amrex::Real q2 = 0.0;

            const int offsets[6][3] = {{-1, 0, 0}, {1, 0, 0},  {0, -1, 0},
                                       {0, 1, 0},  {0, 0, -1}, {0, 0, 1}};
            for (int nb = 0; nb < 6; ++nb) {
                const int ni = i + offsets[nb][0];
                const int nj = j + offsets[nb][1];
                const int nk = k + offsets[nb][2];
                if (dom.contains(amrex::IntVect(ni, nj, nk))) {
                    const amrex::Real dq = dca(ni, nj, nk, 0);
                    const amrex::Real g0 = (dp + dq > 0.0) ? (2.0 * dp * dq / (dp + dq)) : 0.0;
                    const amrex::Real w_nb = w_ax[nb / 2];
                    const amrex::Real g = w_nb * g0;
                    const amrex::Real dv = vp - va(ni, nj, nk, 0);
                    const amrex::Real flux = g * dv;
                    const amrex::Real g0_dv = g0 * dv;
                    j_loc += 0.5 * flux * dv;
                    rv += flux;
                    q2 += w_nb * g0_dv * g0_dv;
                }
            }

            if (iv[idir] == dom_lo_dir) {
                const amrex::Real gT = 2.0 * dp;
                const amrex::Real dvT = 1.0 - vp;
                const amrex::Real qT = gT * dvT;
                j_loc += gT * dvT * dvT;
                rv += gT * (vp - 1.0);
                rhs_p += gT;
                q2 += qT * qT;
            }
            if (iv[idir] == dom_hi_dir) {
                const amrex::Real gB = 2.0 * dp;
                const amrex::Real qB = gB * vp;
                j_loc += gB * vp * vp;
                rv += qB;
                q2 += qB * qB;
            }

            ga(i, j, k, 0) = -0.5 * drho * q2;
            const amrex::Real v_opt = (rv < 0.0) ? 1.0 : 0.0;
            return Tuple4{j_loc, rv * rv, rhs_p * rhs_p, rv * (v_opt - vp)};
        });
    }

    auto tup = rdata.value();
    amrex::Real sums[4] = {amrex::get<0>(tup), amrex::get<1>(tup), amrex::get<2>(tup),
                           amrex::get<3>(tup)};
    amrex::ParallelDescriptor::ReduceRealSum(sums, 4);

    VariationalEval out;
    out.dirichlet_energy = sums[0];
    out.objective = sums[0];
    out.rel_residual = (sums[2] > 0.0) ? std::sqrt(sums[1] / sums[2]) : 0.0;
    out.cert_err = std::max<amrex::Real>(0.0, -2.0 * sums[3]);
    out.solver_iterations =
        m_use_hypre ? m_hypre->getSolverIterations() : m_mlmg->getSolverIterations();
    out.solver_converged =
        m_use_hypre ? m_hypre->getSolverConverged() : m_mlmg->getSolverConverged();
    return out;
}

VariationalEval VariationalNetworkObjective::evalUpper(const amrex::MultiFab& mf_theta,
                                                       amrex::Real s1, amrex::Real s2,
                                                       amrex::MultiFab& mf_grad) {
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(s1 > 0.0 && s2 > 0.0,
                                     "VariationalNetworkObjective::evalUpper requires s1, s2 > 0");
    for (amrex::MFIter mfi(m_mf_dc, amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        const amrex::Box& bx = mfi.tilebox();
        const auto dca = m_mf_dc.array(mfi);
        const auto tha = mf_theta.const_array(mfi);
        amrex::ParallelFor(bx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
            const amrex::Real th = std::clamp<amrex::Real>(tha(i, j, k, 0), 0.0, 1.0);
            dca(i, j, k, 0) = s2 + (s1 - s2) * th;
        });
    }
    m_mf_dc.FillBoundary(m_geom_unit.periodicity());

    const amrex::MultiFab& mf_v = solveWithConductivity(!m_has_solved);

    const amrex::Box dom = m_geom_unit.Domain();
    const int idir = static_cast<int>(m_dir);
    const int dom_lo_dir = dom.smallEnd(idir);
    const int dom_hi_dir = dom.bigEnd(idir);
    const amrex::Real n_dir = static_cast<amrex::Real>(dom.length(idir));
    const amrex::Real ds = s1 - s2;
    const auto w_ax = m_axis_weight;

    amrex::ReduceOps<amrex::ReduceOpSum, amrex::ReduceOpSum, amrex::ReduceOpSum, amrex::ReduceOpSum,
                     amrex::ReduceOpMin>
        rop;
    amrex::ReduceData<amrex::Real, amrex::Real, amrex::Real, amrex::Real, amrex::Real> rdata(rop);
    using Tuple5 = amrex::GpuTuple<amrex::Real, amrex::Real, amrex::Real, amrex::Real, amrex::Real>;

    for (amrex::MFIter mfi(m_mf_dc, amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        const amrex::Box& bx = mfi.tilebox();
        const auto dca = m_mf_dc.const_array(mfi);
        const auto va = mf_v.const_array(mfi);
        const auto ga = mf_grad.array(mfi);

        rop.eval(bx, rdata, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
            const amrex::IntVect iv(i, j, k);
            const amrex::Real ap = dca(i, j, k, 0);
            const amrex::Real vp = va(i, j, k, 0);
            amrex::Real j_loc = 0.0;
            amrex::Real rv = 0.0;
            amrex::Real rhs_p = 0.0;
            amrex::Real q2 = 0.0;

            const int offsets[6][3] = {{-1, 0, 0}, {1, 0, 0},  {0, -1, 0},
                                       {0, 1, 0},  {0, 0, -1}, {0, 0, 1}};
            for (int nb = 0; nb < 6; ++nb) {
                const int ni = i + offsets[nb][0];
                const int nj = j + offsets[nb][1];
                const int nk = k + offsets[nb][2];
                if (dom.contains(amrex::IntVect(ni, nj, nk))) {
                    const amrex::Real aq = dca(ni, nj, nk, 0);
                    const amrex::Real g0 = (ap + aq > 0.0) ? (2.0 * ap * aq / (ap + aq)) : 0.0;
                    const amrex::Real w_nb = w_ax[nb / 2];
                    const amrex::Real g = w_nb * g0;
                    const amrex::Real dv = vp - va(ni, nj, nk, 0);
                    const amrex::Real flux = g * dv;
                    const amrex::Real g0_dv = g0 * dv;
                    j_loc += 0.5 * flux * dv;
                    rv += flux;
                    q2 += w_nb * g0_dv * g0_dv;
                }
            }

            if (iv[idir] == dom_lo_dir) {
                const amrex::Real gT = 2.0 * ap;
                const amrex::Real dvT = 1.0 - vp;
                const amrex::Real qT = gT * dvT;
                j_loc += gT * dvT * dvT;
                rv += gT * (vp - 1.0);
                rhs_p += gT;
                q2 += qT * qT;
            }
            if (iv[idir] == dom_hi_dir) {
                const amrex::Real gB = 2.0 * ap;
                const amrex::Real qB = gB * vp;
                j_loc += gB * vp * vp;
                rv += qB;
                q2 += qB * qB;
            }

            const amrex::Real dR = -0.5 * ds / (ap * ap);
            const amrex::Real g_unscaled = dR * q2;
            ga(i, j, k, 0) = g_unscaled;
            return Tuple5{j_loc, rv * rv, rhs_p * rhs_p, std::abs(g_unscaled), ap};
        });
    }

    auto tup = rdata.value();
    amrex::Real sums[4] = {amrex::get<0>(tup), amrex::get<1>(tup), amrex::get<2>(tup),
                           amrex::get<3>(tup)};
    amrex::Real a_min = amrex::get<4>(tup);
    amrex::ParallelDescriptor::ReduceRealSum(sums, 4);
    amrex::ParallelDescriptor::ReduceRealMin(a_min);

    const amrex::Real J = sums[0];
    const amrex::Real inv_J2 = (J > 0.0) ? (1.0 / (J * J)) : 0.0;
    mf_grad.mult(inv_J2, 0, 1, 0);
    const amrex::Real grad_l1 = sums[3] * inv_J2;

    const amrex::Real sin_term = std::sin(kPi / (2.0 * n_dir));
    const amrex::Real lam_min = 4.0 * a_min * sin_term * sin_term;
    const amrex::Real eta_E = sums[1] / std::max<amrex::Real>(lam_min, 1.0e-300);

    VariationalEval out;
    out.dirichlet_energy = J;
    out.objective = (J > 0.0) ? (1.0 / J) : std::numeric_limits<amrex::Real>::infinity();
    out.rel_residual = (sums[2] > 0.0) ? std::sqrt(sums[1] / sums[2]) : 0.0;
    if (a_min <= 0.0 || eta_E >= 0.5 * J) {
        out.cert_err = std::numeric_limits<amrex::Real>::infinity();
    } else {
        const amrex::Real J_lo = J - eta_E;
        const amrex::Real dg_J = 2.0 * std::abs(ds) / a_min * std::sqrt(J * eta_E);
        const amrex::Real ratio = J / J_lo;
        out.cert_err = dg_J / (J_lo * J_lo) + grad_l1 * (ratio * ratio - 1.0);
    }
    out.solver_iterations =
        m_use_hypre ? m_hypre->getSolverIterations() : m_mlmg->getSolverIterations();
    out.solver_converged =
        m_use_hypre ? m_hypre->getSolverConverged() : m_mlmg->getSolverConverged();
    return out;
}

SensitivityEval VariationalNetworkObjective::evalSensitivity(
    const amrex::MultiFab& mf_theta, amrex::Real d_high, amrex::Real d_low,
    SensitivityInterpolation interp, amrex::Real simp_power, amrex::MultiFab& mf_d_deff,
    amrex::MultiFab& mf_d_tau, amrex::MultiFab* mf_potential_out) {
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        d_high > 0.0 && d_low > 0.0,
        "VariationalNetworkObjective::evalSensitivity requires d_high, d_low > 0");
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        simp_power >= 1.0,
        "VariationalNetworkObjective::evalSensitivity requires simp_power >= 1.0");

    // Non-dimensionalise conductivities by max(d_high, d_low) so both MLMG and HYPRE
    // operate on O(1) stencil entries even for physical SI diffusivities (~1e-10 m^2/s).
    const amrex::Real d_scale = std::max(d_high, d_low);
    const amrex::Real s1 = d_high / d_scale;
    const amrex::Real s0 = d_low / d_scale;
    const int interp_code = static_cast<int>(interp);

    amrex::MultiFab mf_dc_deriv(m_ba, m_dm, 1, 0);
    amrex::ReduceOps<amrex::ReduceOpSum> th_op;
    amrex::ReduceData<amrex::Real> th_data(th_op);
    using Tuple1 = amrex::GpuTuple<amrex::Real>;

    for (amrex::MFIter mfi(m_mf_dc, amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        const amrex::Box& bx = mfi.tilebox();
        const auto dca = m_mf_dc.array(mfi);
        const auto dda = mf_dc_deriv.array(mfi);
        const auto tha = mf_theta.const_array(mfi);
        th_op.eval(bx, th_data, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
            const amrex::Real raw_th = tha(i, j, k, 0);
            const bool in_box = (raw_th >= 0.0 && raw_th <= 1.0);
            const amrex::Real th = std::clamp<amrex::Real>(raw_th, 0.0, 1.0);
            amrex::Real dc_val = s0 + (s1 - s0) * th;
            amrex::Real ddc_val = s1 - s0;
            if (interp_code == static_cast<int>(SensitivityInterpolation::Harmonic)) {
                const amrex::Real rho = th / s1 + (1.0 - th) / s0;
                dc_val = 1.0 / rho;
                ddc_val = -dc_val * dc_val * ((1.0 / s1) - (1.0 / s0));
            } else if (interp_code == static_cast<int>(SensitivityInterpolation::SIMP)) {
                if (simp_power == 1.0) {
                    dc_val = s0 + (s1 - s0) * th;
                    ddc_val = s1 - s0;
                } else if (th <= 0.0) {
                    dc_val = s0;
                    ddc_val = 0.0;
                } else {
                    const amrex::Real th_pm1 = std::pow(th, simp_power - 1.0);
                    dc_val = s0 + (s1 - s0) * (th_pm1 * th);
                    ddc_val = simp_power * (s1 - s0) * th_pm1;
                }
            }
            dca(i, j, k, 0) = dc_val;
            dda(i, j, k, 0) = in_box ? ddc_val : 0.0;
            return Tuple1{th};
        });
    }
    amrex::Real sum_theta = amrex::get<0>(th_data.value());
    amrex::ParallelDescriptor::ReduceRealSum(sum_theta);
    m_mf_dc.FillBoundary(m_geom_unit.periodicity());

    const amrex::MultiFab& mf_v = solveWithConductivity(!m_has_solved);
    if (mf_potential_out != nullptr) {
        amrex::Copy(*mf_potential_out, mf_v, 0, 0, 1, 0);
    }

    const amrex::Box dom = m_geom_unit.Domain();
    const amrex::Real n_vox = static_cast<amrex::Real>(dom.numPts());
    const amrex::Real mean_theta = (n_vox > 0.0) ? (sum_theta / n_vox) : 0.0;
    const int idir = static_cast<int>(m_dir);
    const int dom_lo_dir = dom.smallEnd(idir);
    const int dom_hi_dir = dom.bigEnd(idir);
    const amrex::Real deff_scale = d_scale / m_j_uniform;
    const auto w_ax = m_axis_weight;

    amrex::ReduceOps<amrex::ReduceOpSum, amrex::ReduceOpSum, amrex::ReduceOpSum> rop;
    amrex::ReduceData<amrex::Real, amrex::Real, amrex::Real> rdata(rop);
    using Tuple3 = amrex::GpuTuple<amrex::Real, amrex::Real, amrex::Real>;

    for (amrex::MFIter mfi(m_mf_dc, amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        const amrex::Box& bx = mfi.tilebox();
        const auto dca = m_mf_dc.const_array(mfi);
        const auto dda = mf_dc_deriv.const_array(mfi);
        const auto va = mf_v.const_array(mfi);
        const auto g_deff = mf_d_deff.array(mfi);

        rop.eval(bx, rdata, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
            const amrex::IntVect iv(i, j, k);
            const amrex::Real dp = dca(i, j, k, 0);
            const amrex::Real vp = va(i, j, k, 0);
            amrex::Real j_loc = 0.0;
            amrex::Real rv = 0.0;
            amrex::Real rhs_p = 0.0;
            amrex::Real q2 = 0.0;

            const int offsets[6][3] = {{-1, 0, 0}, {1, 0, 0},  {0, -1, 0},
                                       {0, 1, 0},  {0, 0, -1}, {0, 0, 1}};
            for (int nb = 0; nb < 6; ++nb) {
                const int ni = i + offsets[nb][0];
                const int nj = j + offsets[nb][1];
                const int nk = k + offsets[nb][2];
                if (dom.contains(amrex::IntVect(ni, nj, nk))) {
                    const amrex::Real dq = dca(ni, nj, nk, 0);
                    const amrex::Real g0 = (dp + dq > 0.0) ? (2.0 * dp * dq / (dp + dq)) : 0.0;
                    const amrex::Real w_nb = w_ax[nb / 2];
                    const amrex::Real g = w_nb * g0;
                    const amrex::Real dv = vp - va(ni, nj, nk, 0);
                    const amrex::Real flux = g * dv;
                    const amrex::Real g0_dv = g0 * dv;
                    j_loc += 0.5 * flux * dv;
                    rv += flux;
                    q2 += w_nb * g0_dv * g0_dv;
                }
            }

            if (iv[idir] == dom_lo_dir) {
                const amrex::Real gT = 2.0 * dp;
                const amrex::Real dvT = 1.0 - vp;
                const amrex::Real qT = gT * dvT;
                j_loc += gT * dvT * dvT;
                rv += gT * (vp - 1.0);
                rhs_p += gT;
                q2 += qT * qT;
            }
            if (iv[idir] == dom_hi_dir) {
                const amrex::Real gB = 2.0 * dp;
                const amrex::Real qB = gB * vp;
                j_loc += gB * vp * vp;
                rv += qB;
                q2 += qB * qB;
            }

            g_deff(i, j, k, 0) = deff_scale * (0.5 * q2 / (dp * dp)) * dda(i, j, k, 0);
            return Tuple3{j_loc, rv * rv, rhs_p * rhs_p};
        });
    }

    auto tup = rdata.value();
    amrex::Real sums[3] = {amrex::get<0>(tup), amrex::get<1>(tup), amrex::get<2>(tup)};
    amrex::ParallelDescriptor::ReduceRealSum(sums, 3);

    const amrex::Real j_tilde = sums[0];
    const amrex::Real deff = d_scale * (j_tilde / m_j_uniform);
    const amrex::Real tau =
        (deff > 0.0) ? (d_high * mean_theta / deff) : std::numeric_limits<amrex::Real>::infinity();

    const amrex::Real inv_nvox = (n_vox > 0.0) ? (1.0 / n_vox) : 0.0;
    const amrex::Real tau_pref = (deff > 0.0) ? (d_high / deff) : 0.0;
    const amrex::Real ratio_th_deff = (deff > 0.0) ? (mean_theta / deff) : 0.0;

    for (amrex::MFIter mfi(mf_d_tau, amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        const amrex::Box& bx = mfi.tilebox();
        const auto tha = mf_theta.const_array(mfi);
        const auto g_deff = mf_d_deff.const_array(mfi);
        const auto g_tau = mf_d_tau.array(mfi);
        amrex::ParallelFor(bx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
            const amrex::Real raw_th = tha(i, j, k, 0);
            const bool in_box = (raw_th >= 0.0 && raw_th <= 1.0);
            g_tau(i, j, k, 0) =
                in_box ? (tau_pref * (inv_nvox - ratio_th_deff * g_deff(i, j, k, 0))) : 0.0;
        });
    }

    SensitivityEval out;
    out.effective_diffusivity = deff;
    out.tortuosity = tau;
    out.mean_theta = mean_theta;
    out.dirichlet_energy = d_scale * j_tilde;
    out.rel_residual = (sums[2] > 0.0) ? std::sqrt(sums[1] / sums[2]) : 0.0;
    out.solver_iterations =
        m_use_hypre ? m_hypre->getSolverIterations() : m_mlmg->getSolverIterations();
    out.solver_converged =
        m_use_hypre ? m_hypre->getSolverConverged() : m_mlmg->getSolverConverged();
    return out;
}

// ===========================================================================
// SeparableBlurBinOperator
// ===========================================================================

std::vector<amrex::Real> SeparableBlurBinOperator::buildGaussianBinMatrix1D(
    int n_coarse, int refinement, amrex::Real psf_sigma_fine, amrex::Real truncate) {
    if (n_coarse <= 0 || refinement <= 0) {
        throw std::invalid_argument(
            "buildGaussianBinMatrix1D: n_coarse and refinement must be > 0");
    }
    const int n_fine = n_coarse * refinement;
    int lw = 0;
    std::vector<amrex::Real> weights;
    if (psf_sigma_fine > 0.0) {
        lw = static_cast<int>(std::floor(truncate * psf_sigma_fine + 0.5));
        const auto lw_sz = static_cast<std::size_t>(lw);
        weights.resize(2 * lw_sz + 1, 0.0);
        amrex::Real wsum = 0.0;
        for (int r = -lw; r <= lw; ++r) {
            const amrex::Real z = static_cast<amrex::Real>(r) / psf_sigma_fine;
            const amrex::Real w = std::exp(-0.5 * z * z);
            const int r_off = r + lw;
            weights[static_cast<std::size_t>(r_off)] = w;
            wsum += w;
        }
        for (auto& w : weights) {
            w /= wsum;
        }
    } else {
        weights.assign(1, 1.0);
    }

    std::vector<amrex::Real> mat(
        static_cast<std::size_t>(n_coarse) * static_cast<std::size_t>(n_fine), 0.0);
    const amrex::Real inv_k = 1.0 / static_cast<amrex::Real>(refinement);
    for (int ic = 0; ic < n_coarse; ++ic) {
        for (int sub = 0; sub < refinement; ++sub) {
            const int ifine = ic * refinement + sub;
            for (int r = -lw; r <= lw; ++r) {
                const int j = reflectIndex(ifine + r, n_fine);
                const int w_off = r + lw;
                mat[static_cast<std::size_t>(ic) * static_cast<std::size_t>(n_fine) +
                    static_cast<std::size_t>(j)] +=
                    weights[static_cast<std::size_t>(w_off)] * inv_k;
            }
        }
    }
    return mat;
}

SeparableBlurBinOperator::SeparableBlurBinOperator(const amrex::Geometry& geom_coarse,
                                                   const amrex::BoxArray& ba_coarse,
                                                   const amrex::DistributionMapping& dm_coarse,
                                                   int refinement, amrex::Real psf_sigma_fine,
                                                   amrex::Real truncate)
    : m_geom_coarse(makeRefinedNonPeriodicGeometry(geom_coarse, 1)),
      m_geom_fine(makeRefinedNonPeriodicGeometry(geom_coarse, refinement)), m_ba_coarse(ba_coarse),
      m_ba_fine(amrex::refine(ba_coarse, refinement)), m_dm(dm_coarse), m_refinement(refinement) {
    const amrex::Box dom_c = m_geom_coarse.Domain();
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(dom_c.smallEnd() == amrex::IntVect::TheZeroVector(),
                                     "SeparableBlurBinOperator requires 0-based domain indexing");
    const auto mx = buildGaussianBinMatrix1D(dom_c.length(0), refinement, psf_sigma_fine, truncate);
    const auto my = buildGaussianBinMatrix1D(dom_c.length(1), refinement, psf_sigma_fine, truncate);
    const auto mz = buildGaussianBinMatrix1D(dom_c.length(2), refinement, psf_sigma_fine, truncate);
    initTables(mx, my, mz, -1);
}

SeparableBlurBinOperator::SeparableBlurBinOperator(
    const amrex::Geometry& geom_coarse, const amrex::BoxArray& ba_coarse,
    const amrex::DistributionMapping& dm_coarse, int refinement,
    const std::vector<amrex::Real>& mat_x, const std::vector<amrex::Real>& mat_y,
    const std::vector<amrex::Real>& mat_z, int ghost_radius_fine)
    : m_geom_coarse(makeRefinedNonPeriodicGeometry(geom_coarse, 1)),
      m_geom_fine(makeRefinedNonPeriodicGeometry(geom_coarse, refinement)), m_ba_coarse(ba_coarse),
      m_ba_fine(amrex::refine(ba_coarse, refinement)), m_dm(dm_coarse), m_refinement(refinement) {
    const amrex::Box dom_c = m_geom_coarse.Domain();
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(dom_c.smallEnd() == amrex::IntVect::TheZeroVector(),
                                     "SeparableBlurBinOperator requires 0-based domain indexing");
    initTables(mat_x, mat_y, mat_z, ghost_radius_fine);
}

void SeparableBlurBinOperator::initTables(const std::vector<amrex::Real>& mat_x,
                                          const std::vector<amrex::Real>& mat_y,
                                          const std::vector<amrex::Real>& mat_z,
                                          int ghost_radius_fine) {
    const amrex::Box dom_c = m_geom_coarse.Domain();
    const amrex::Box dom_f = m_geom_fine.Domain();
    const std::vector<amrex::Real>* mats[3] = {&mat_x, &mat_y, &mat_z};

    int req_ng_fine = std::max(0, ghost_radius_fine);
    int req_ng_coarse = 0;

    for (int d = 0; d < AMREX_SPACEDIM; ++d) {
        const int nc = dom_c.length(d);
        const int nf = dom_f.length(d);
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
            mats[d]->size() == static_cast<std::size_t>(nc) * static_cast<std::size_t>(nf),
            "1D operator matrix size mismatch in SeparableBlurBinOperator");
        buildSparseTableFromDense(*mats[d], nc, nf, false, m_fwd_axis[d]);
        buildSparseTableFromDense(*mats[d], nc, nf, true, m_adj_axis[d]);

        for (int ic = 0; ic < nc; ++ic) {
            const auto ic_sz = static_cast<std::size_t>(ic);
            const int f_lo = ic * m_refinement;
            const int f_hi = (ic + 1) * m_refinement - 1;
            for (int p = m_fwd_axis[d].h_row_ptr[ic_sz]; p < m_fwd_axis[d].h_row_ptr[ic_sz + 1];
                 ++p) {
                const int jf = m_fwd_axis[d].h_col_idx[static_cast<std::size_t>(p)];
                req_ng_fine = std::max({req_ng_fine, f_lo - jf, jf - f_hi});
            }
        }
        for (int jf = 0; jf < nf; ++jf) {
            const auto jf_sz = static_cast<std::size_t>(jf);
            const int ic_owner = jf / m_refinement;
            for (int p = m_adj_axis[d].h_row_ptr[jf_sz]; p < m_adj_axis[d].h_row_ptr[jf_sz + 1];
                 ++p) {
                const int ic = m_adj_axis[d].h_col_idx[static_cast<std::size_t>(p)];
                req_ng_coarse = std::max(req_ng_coarse, std::abs(ic - ic_owner));
            }
        }
    }

    m_ng_fine = req_ng_fine;
    m_ng_coarse = req_ng_coarse;
    m_work_fine.define(m_ba_fine, m_dm, 1, m_ng_fine);
    m_work_coarse.define(m_ba_coarse, m_dm, 1, m_ng_coarse);
    m_work_fine.setVal(0.0);
    m_work_coarse.setVal(0.0);
}

void SeparableBlurBinOperator::fwd(const amrex::MultiFab& mf_theta, amrex::MultiFab& mf_out) const {
    amrex::Copy(m_work_fine, mf_theta, 0, 0, 1, 0);
    if (m_ng_fine > 0) {
        m_work_fine.FillBoundary(m_geom_fine.periodicity());
    }

    const amrex::Box dom_f = m_geom_fine.Domain();
    for (amrex::MFIter mfi(mf_out, false); mfi.isValid(); ++mfi) {
        const amrex::Box cbx = mfi.validbox();
        const amrex::Box fbx = amrex::refine(cbx, m_refinement);
        const amrex::Box src_box = amrex::grow(fbx, m_ng_fine) & dom_f;
        applySeparable3DSweep(m_fwd_axis[0], m_fwd_axis[1], m_fwd_axis[2],
                              m_work_fine.const_array(mfi), src_box, mf_out.array(mfi), cbx);
    }
    amrex::Gpu::streamSynchronize();
}

void SeparableBlurBinOperator::adj(const amrex::MultiFab& mf_y, amrex::MultiFab& mf_out) const {
    amrex::Copy(m_work_coarse, mf_y, 0, 0, 1, 0);
    if (m_ng_coarse > 0) {
        m_work_coarse.FillBoundary(m_geom_coarse.periodicity());
    }

    const amrex::Box dom_c = m_geom_coarse.Domain();
    for (amrex::MFIter mfi(mf_out, false); mfi.isValid(); ++mfi) {
        const amrex::Box fbx = mfi.validbox();
        const amrex::Box cbx = amrex::coarsen(fbx, m_refinement);
        const amrex::Box src_box = amrex::grow(cbx, m_ng_coarse) & dom_c;
        applySeparable3DSweep(m_adj_axis[0], m_adj_axis[1], m_adj_axis[2],
                              m_work_coarse.const_array(mfi), src_box, mf_out.array(mfi), fbx);
    }
    amrex::Gpu::streamSynchronize();
}

void SeparableBlurBinOperator::buildForcedConductingMask(const amrex::MultiFab& mf_lo,
                                                         amrex::iMultiFab& mf_forced) const {
    amrex::Copy(m_work_coarse, mf_lo, 0, 0, 1, 0);
    if (m_ng_coarse > 0) {
        m_work_coarse.FillBoundary(m_geom_coarse.periodicity());
    }
    mf_forced.setVal(0);

    const int* rx = m_adj_axis[0].d_row_ptr.data();
    const int* cx = m_adj_axis[0].d_col_idx.data();
    const amrex::Real* vx = m_adj_axis[0].d_val.data();

    const int* ry = m_adj_axis[1].d_row_ptr.data();
    const int* cy = m_adj_axis[1].d_col_idx.data();
    const amrex::Real* vy = m_adj_axis[1].d_val.data();

    const int* rz = m_adj_axis[2].d_row_ptr.data();
    const int* cz = m_adj_axis[2].d_col_idx.data();
    const amrex::Real* vz = m_adj_axis[2].d_val.data();

    for (amrex::MFIter mfi(mf_forced, false); mfi.isValid(); ++mfi) {
        const amrex::Box fbx = mfi.validbox();
        const auto loa = m_work_coarse.const_array(mfi);
        const auto fa = mf_forced.array(mfi);
        amrex::ParallelFor(fbx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
            int forced = 0;
            for (int px = rx[i]; px < rx[i + 1] && !forced; ++px) {
                const int ic = cx[px];
                const amrex::Real wx = vx[px];
                for (int py = ry[j]; py < ry[j + 1] && !forced; ++py) {
                    const int jc = cy[py];
                    const amrex::Real wxy = wx * vy[py];
                    for (int pz = rz[k]; pz < rz[k + 1]; ++pz) {
                        const int kc = cz[pz];
                        const amrex::Real a_ij = wxy * vz[pz];
                        const amrex::Real req = 1.0 - loa(ic, jc, kc, 0) + 1.0e-14;
                        if (a_ij > req) {
                            forced = 1;
                            break;
                        }
                    }
                }
            }
            fa(i, j, k, 0) = forced;
        });
    }
    mf_forced.FillBoundary(m_geom_fine.periodicity());
}

// ===========================================================================
// CertifiedBoundsSolver
// ===========================================================================

void CertifiedBoundsSolver::projectSeparablePolytope(
    const SeparableBlurBinOperator& sop, const amrex::MultiFab& mf_x0, const amrex::MultiFab& mf_lo,
    const amrex::MultiFab& mf_hi, amrex::MultiFab& mf_theta, amrex::MultiFab& mf_y, bool use_y_init,
    int maxiter) {
    const amrex::BoxArray& ba_c = sop.coarseBoxArray();
    const amrex::BoxArray& ba_f = sop.fineBoxArray();
    const amrex::DistributionMapping& dm = sop.DistributionMap();

    amrex::MultiFab mf_u(ba_c, dm, 2, 0);
    amrex::MultiFab mf_y_cur(ba_c, dm, 1, 0);
    amrex::MultiFab mf_As(ba_c, dm, 1, 0);
    amrex::MultiFab mf_aty(ba_f, dm, 1, 0);
    amrex::MultiFab mf_s(ba_f, dm, 1, 0);

    if (use_y_init) {
        for (amrex::MFIter mfi(mf_u, amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi) {
            const amrex::Box& bx = mfi.tilebox();
            const auto ua = mf_u.array(mfi);
            const auto ya = mf_y.const_array(mfi);
            amrex::ParallelFor(bx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
                const amrex::Real yv = ya(i, j, k, 0);
                ua(i, j, k, 0) = std::max<amrex::Real>(yv, 0.0);
                ua(i, j, k, 1) = std::max<amrex::Real>(-yv, 0.0);
            });
        }
    } else {
        mf_u.setVal(0.0);
    }

    ProjDualEval eval_fg{sop, mf_x0, mf_lo, mf_hi, mf_y_cur, mf_As, mf_aty, mf_s};
    runNonNegativeLBFGSB(mf_u, eval_fg, maxiter, 1.0e-14, 1.0e-10, 10);

    for (amrex::MFIter mfi(mf_y, amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        const amrex::Box& bx = mfi.tilebox();
        const auto ya = mf_y.array(mfi);
        const auto ua = mf_u.const_array(mfi);
        amrex::ParallelFor(bx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
            ya(i, j, k, 0) = ua(i, j, k, 0) - ua(i, j, k, 1);
        });
    }
    sop.adj(mf_y, mf_aty);
    for (amrex::MFIter mfi(mf_theta, amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        const amrex::Box& bx = mfi.tilebox();
        const auto tha = mf_theta.array(mfi);
        const auto x0a = mf_x0.const_array(mfi);
        const auto atya = mf_aty.const_array(mfi);
        amrex::ParallelFor(bx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
            tha(i, j, k, 0) = std::clamp<amrex::Real>(x0a(i, j, k, 0) + atya(i, j, k, 0), 0.0, 1.0);
        });
    }
}

amrex::Real CertifiedBoundsSolver::separableExactDualLB(
    const SeparableBlurBinOperator& sop, const amrex::MultiFab& mf_c,
    const amrex::MultiFab& mf_theta_ref, const amrex::MultiFab& mf_lo, const amrex::MultiFab& mf_hi,
    amrex::MultiFab& mf_y, bool use_y_init, int maxiter_per_stage) {
    const amrex::BoxArray& ba_c = sop.coarseBoxArray();
    const amrex::BoxArray& ba_f = sop.fineBoxArray();
    const amrex::DistributionMapping& dm = sop.DistributionMap();

    const amrex::Real c_norm0 = mf_c.norm0(0, 0, false);
    const amrex::Real c_scale =
        (c_norm0 > 0.0)
            ? c_norm0
            : (1.0 / static_cast<amrex::Real>(std::max<long long>(1LL, sop.numFineCells())));
    const amrex::Real kappa = std::max<amrex::Real>(
        1.0, static_cast<amrex::Real>(sop.numFineCells()) /
                 static_cast<amrex::Real>(std::max<long long>(1LL, sop.numCoarseCells())));

    amrex::MultiFab mf_y_work(ba_c, dm, 1, 0);
    if (use_y_init) {
        amrex::Copy(mf_y_work, mf_y, 0, 0, 1, 0);
    } else {
        mf_y_work.setVal(0.0);
    }

    amrex::MultiFab mf_u(ba_c, dm, 2, 0);
    amrex::MultiFab mf_y_cur(ba_c, dm, 1, 0);
    amrex::MultiFab mf_As(ba_c, dm, 1, 0);
    amrex::MultiFab mf_aty(ba_f, dm, 1, 0);
    amrex::MultiFab mf_s(ba_f, dm, 1, 0);

    amrex::Real best_lb = -std::numeric_limits<amrex::Real>::infinity();
    amrex::MultiFab mf_best_y(ba_c, dm, 1, 0);
    amrex::Copy(mf_best_y, mf_y_work, 0, 0, 1, 0);

    const std::array<amrex::Real, 4> taus = {3.0e-3 * c_scale, 3.0e-4 * c_scale, 3.0e-5 * c_scale,
                                             3.0e-6 * c_scale};

    for (const amrex::Real tau : taus) {
        for (amrex::MFIter mfi(mf_u, amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi) {
            const amrex::Box& bx = mfi.tilebox();
            const auto ua = mf_u.array(mfi);
            const auto ya = mf_y_work.const_array(mfi);
            amrex::ParallelFor(bx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
                const amrex::Real yv = ya(i, j, k, 0);
                ua(i, j, k, 0) = std::max<amrex::Real>(yv, 0.0);
                ua(i, j, k, 1) = std::max<amrex::Real>(-yv, 0.0);
            });
        }

        const amrex::Real inv_tau = 1.0 / tau;
        HomotopyDualEval eval_fg{sop,   mf_c,   mf_theta_ref, mf_lo, mf_hi,  mf_y_cur,
                                 mf_As, mf_aty, mf_s,         tau,   inv_tau};

        const amrex::Real curv_step = std::min<amrex::Real>(1.0, kappa * tau * 10.0);
        const amrex::Real g_min = std::min<amrex::Real>(1.0e-8, 0.01 * kappa * tau);
        runNonNegativeLBFGSB(mf_u, eval_fg, maxiter_per_stage, 1.0e-14, 1.0e-10, 10, curv_step,
                             g_min);

        for (amrex::MFIter mfi(mf_y_work, amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi) {
            const amrex::Box& bx = mfi.tilebox();
            const auto ya = mf_y_work.array(mfi);
            const auto ua = mf_u.const_array(mfi);
            amrex::ParallelFor(bx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
                ya(i, j, k, 0) = ua(i, j, k, 0) - ua(i, j, k, 1);
            });
        }

        // Exact closed-form dual evaluation for both +y and -y (linearity of adj(sign * y))
        sop.adj(mf_y_work, mf_aty);
        for (const amrex::Real sign : {1.0, -1.0}) {
            amrex::ReduceOps<amrex::ReduceOpSum> f_op;
            amrex::ReduceData<amrex::Real> f_data(f_op);
            using Tuple1 = amrex::GpuTuple<amrex::Real>;
            for (amrex::MFIter mfi(mf_c, amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi) {
                const amrex::Box& bx = mfi.tilebox();
                const auto ca = mf_c.const_array(mfi);
                const auto atya = mf_aty.const_array(mfi);
                f_op.eval(bx, f_data, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
                    const amrex::Real rc = ca(i, j, k, 0) - sign * atya(i, j, k, 0);
                    return Tuple1{std::min<amrex::Real>(rc, 0.0)};
                });
            }
            const amrex::Real rc_neg_sum = amrex::get<0>(f_data.value());

            amrex::ReduceOps<amrex::ReduceOpSum> c_op;
            amrex::ReduceData<amrex::Real> c_data(c_op);
            for (amrex::MFIter mfi(mf_y_work, amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi) {
                const amrex::Box& bx = mfi.tilebox();
                const auto ya = mf_y_work.const_array(mfi);
                const auto loa = mf_lo.const_array(mfi);
                const auto hia = mf_hi.const_array(mfi);
                c_op.eval(bx, c_data, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
                    const amrex::Real sy = sign * ya(i, j, k, 0);
                    return Tuple1{std::max<amrex::Real>(sy, 0.0) * loa(i, j, k, 0) +
                                  std::min<amrex::Real>(sy, 0.0) * hia(i, j, k, 0)};
                });
            }
            const amrex::Real bnd_sum = amrex::get<0>(c_data.value());

            amrex::Real parts[2] = {rc_neg_sum, bnd_sum};
            amrex::ParallelDescriptor::ReduceRealSum(parts, 2);
            const amrex::Real exact_lb = parts[0] + parts[1];
            if (exact_lb > best_lb) {
                best_lb = exact_lb;
                amrex::Copy(mf_best_y, mf_y_work, 0, 0, 1, 0);
                if (sign < 0.0) {
                    mf_best_y.mult(-1.0, 0, 1, 0);
                }
            }
        }
    }

    amrex::Copy(mf_y, mf_best_y, 0, 0, 1, 0);
    return best_lb;
}

CertifiedBoundsResult CertifiedBoundsSolver::certify(
    const amrex::Geometry& geom_coarse, const amrex::BoxArray& ba_coarse,
    const amrex::DistributionMapping& dm_coarse, const amrex::MultiFab& mf_u, Direction dir,
    const CertifiedBoundsConfig& cfg, amrex::MultiFab* mf_theta_lower_out,
    amrex::MultiFab* mf_theta_upper_out, const amrex::MultiFab* mf_eps_map,
    amrex::MultiFab* mf_d_j_lower_d_u_out, amrex::MultiFab* mf_d_j_lower_d_eps_out,
    amrex::MultiFab* mf_d_j_upper_d_u_out, amrex::MultiFab* mf_d_j_upper_d_eps_out) {
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(cfg.refinement >= 1, "cert.refinement must be >= 1");
    if (mf_eps_map == nullptr) {
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(cfg.eps >= 0.0, "cert.eps must be >= 0");
    }
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(cfg.s1 > 0.0, "cert.s1 must be > 0");
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(cfg.sigma_ratio >= 0.0, "cert.sigma_ratio must be >= 0");

    const bool want_lo_sens =
        (mf_d_j_lower_d_u_out != nullptr) || (mf_d_j_lower_d_eps_out != nullptr);
    const bool want_up_sens =
        (mf_d_j_upper_d_u_out != nullptr) || (mf_d_j_upper_d_eps_out != nullptr);
    const bool want_any_sens = want_lo_sens || want_up_sens;

    amrex::Geometry geom_c_eff = geom_coarse;
    if (cfg.voxel_size[0] > 0.0 && cfg.voxel_size[1] > 0.0 && cfg.voxel_size[2] > 0.0) {
        const amrex::Box& dom_c = geom_coarse.Domain();
        amrex::RealBox rb_c(
            {AMREX_D_DECL(0.0, 0.0, 0.0)},
            {AMREX_D_DECL(static_cast<amrex::Real>(dom_c.length(0)) * cfg.voxel_size[0],
                          static_cast<amrex::Real>(dom_c.length(1)) * cfg.voxel_size[1],
                          static_cast<amrex::Real>(dom_c.length(2)) * cfg.voxel_size[2])});
        amrex::Array<int, AMREX_SPACEDIM> is_per_c{AMREX_D_DECL(0, 0, 0)};
        geom_c_eff.define(dom_c, &rb_c, amrex::CoordSys::cartesian, is_per_c.data());
    }

    SeparableBlurBinOperator sop(geom_c_eff, ba_coarse, dm_coarse, cfg.refinement,
                                 cfg.psf_sigma_fine, cfg.psf_truncate);
    const amrex::BoxArray& ba_f = sop.fineBoxArray();
    const amrex::BoxArray& ba_c = sop.coarseBoxArray();
    const amrex::DistributionMapping& dm = sop.DistributionMap();
    const amrex::Real n_coarse_real =
        static_cast<amrex::Real>(std::max<long long>(1LL, sop.numCoarseCells()));

    VariationalNetworkObjective net_obj(sop.fineGeometry(), ba_f, dm, dir, cfg.use_hypre,
                                        cfg.hypre_solver, cfg.inner_tol, cfg.inner_maxiter, 0);
    const amrex::Real j_uniform = net_obj.uniformConductance();
    const amrex::Real norm_scale = j_uniform * cfg.s1;

    amrex::MultiFab mf_lo(ba_c, dm, 1, 0);
    amrex::MultiFab mf_hi(ba_c, dm, 1, 0);
    using Tuple1 = amrex::GpuTuple<amrex::Real>;
    amrex::Real u_sum = 0.0;
    amrex::Real eps_effective = cfg.eps;
    amrex::Real eps_max = cfg.eps;

    if (mf_eps_map != nullptr) {
        amrex::ReduceOps<amrex::ReduceOpSum, amrex::ReduceOpSum, amrex::ReduceOpMin,
                         amrex::ReduceOpMax>
            ue_op;
        amrex::ReduceData<amrex::Real, amrex::Real, amrex::Real, amrex::Real> ue_data(ue_op);
        using TupleUE = amrex::GpuTuple<amrex::Real, amrex::Real, amrex::Real, amrex::Real>;
        for (amrex::MFIter mfi(mf_u, amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi) {
            const amrex::Box& bx = mfi.tilebox();
            const auto ua = mf_u.const_array(mfi);
            const auto ea = mf_eps_map->const_array(mfi);
            const auto loa = mf_lo.array(mfi);
            const auto hia = mf_hi.array(mfi);
            ue_op.eval(bx, ue_data, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
                const amrex::Real uv = ua(i, j, k, 0);
                const amrex::Real ev = ea(i, j, k, 0);
                loa(i, j, k, 0) = uv - ev;
                hia(i, j, k, 0) = uv + ev;
                return TupleUE{uv, ev, ev, ev};
            });
        }
        auto uet = ue_data.value();
        amrex::Real sums_ue[2] = {amrex::get<0>(uet), amrex::get<1>(uet)};
        amrex::Real emin = amrex::get<2>(uet);
        amrex::Real emax = amrex::get<3>(uet);
        amrex::ParallelDescriptor::ReduceRealSum(sums_ue, 2);
        amrex::ParallelDescriptor::ReduceRealMin(emin);
        amrex::ParallelDescriptor::ReduceRealMax(emax);
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(emin >= 0.0, "cert.eps_map entries must be >= 0");
        u_sum = sums_ue[0];
        eps_effective = sums_ue[1] / n_coarse_real;
        eps_max = emax;
    } else {
        amrex::ReduceOps<amrex::ReduceOpSum> u_sum_op;
        amrex::ReduceData<amrex::Real> u_sum_data(u_sum_op);
        for (amrex::MFIter mfi(mf_u, amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi) {
            const amrex::Box& bx = mfi.tilebox();
            const auto ua = mf_u.const_array(mfi);
            const auto loa = mf_lo.array(mfi);
            const auto hia = mf_hi.array(mfi);
            const amrex::Real eps_val = cfg.eps;
            u_sum_op.eval(bx, u_sum_data, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
                const amrex::Real uv = ua(i, j, k, 0);
                loa(i, j, k, 0) = uv - eps_val;
                hia(i, j, k, 0) = uv + eps_val;
                return Tuple1{uv};
            });
        }
        u_sum = amrex::get<0>(u_sum_data.value());
        amrex::ParallelDescriptor::ReduceRealSum(u_sum);
    }

    const amrex::Real u_mean = u_sum / n_coarse_real;
    const amrex::Real th_mid_val = std::clamp<amrex::Real>(u_mean, 0.05, 0.95);

    amrex::MultiFab mf_th_mid(ba_f, dm, 1, 0);
    mf_th_mid.setVal(th_mid_val);

    // Feasibility check on Theta_eps(u) = {0 <= theta <= 1 : |A theta - u| <= eps}
    amrex::MultiFab mf_th_feas(ba_f, dm, 1, 0);
    amrex::MultiFab mf_y_feas(ba_c, dm, 1, 0);
    amrex::MultiFab mf_As_feas(ba_c, dm, 1, 0);
    projectSeparablePolytope(sop, mf_th_mid, mf_lo, mf_hi, mf_th_feas, mf_y_feas, false, 150);
    sop.fwd(mf_th_feas, mf_As_feas);

    amrex::ReduceOps<amrex::ReduceOpMax> fv_op;
    amrex::ReduceData<amrex::Real> fv_data(fv_op);
    for (amrex::MFIter mfi(mf_As_feas, amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        const amrex::Box& bx = mfi.tilebox();
        const auto asa = mf_As_feas.const_array(mfi);
        const auto loa = mf_lo.const_array(mfi);
        const auto hia = mf_hi.const_array(mfi);
        fv_op.eval(bx, fv_data, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
            const amrex::Real v_lo = loa(i, j, k, 0) - asa(i, j, k, 0);
            const amrex::Real v_hi = asa(i, j, k, 0) - hia(i, j, k, 0);
            return Tuple1{std::max<amrex::Real>({0.0, v_lo, v_hi})};
        });
    }
    amrex::Real feas_viol = amrex::get<0>(fv_data.value());
    amrex::ParallelDescriptor::ReduceRealMax(feas_viol);

    amrex::Real farkas_d0 = evalFarkasNormalizedDual(sop, mf_y_feas, mf_lo, mf_hi);
    if (feas_viol > 1.0e-6 && farkas_d0 <= 1.0e-10) {
        amrex::MultiFab mf_c_zero(ba_f, dm, 1, 0);
        mf_c_zero.setVal(0.0);
        separableExactDualLB(sop, mf_c_zero, mf_th_feas, mf_lo, mf_hi, mf_y_feas, true, 60);
        farkas_d0 = std::max(farkas_d0, evalFarkasNormalizedDual(sop, mf_y_feas, mf_lo, mf_hi));
    }

    // Certified global volume fraction bounds [phi_min, phi_max]
    const amrex::Real inv_nf =
        1.0 / static_cast<amrex::Real>(std::max<long long>(1LL, sop.numFineCells()));
    const int phi_stage_iters = want_any_sens ? 60 : 25;
    amrex::MultiFab mf_c_uni(ba_f, dm, 1, 0);
    amrex::MultiFab mf_y_phi_pos(ba_c, dm, 1, 0);
    amrex::MultiFab mf_y_phi_neg(ba_c, dm, 1, 0);
    mf_c_uni.setVal(inv_nf);
    const amrex::Real lb_pos = separableExactDualLB(sop, mf_c_uni, mf_th_mid, mf_lo, mf_hi,
                                                    mf_y_phi_pos, false, phi_stage_iters);
    mf_c_uni.setVal(-inv_nf);
    const amrex::Real lb_neg = separableExactDualLB(sop, mf_c_uni, mf_th_mid, mf_lo, mf_hi,
                                                    mf_y_phi_neg, false, phi_stage_iters);

    const amrex::Real s1 = cfg.s1;
    const amrex::Real s2_phys = cfg.sigma_ratio * s1;
    const amrex::Real s2_upper =
        (s2_phys > 0.0) ? s2_phys : std::max<amrex::Real>(cfg.upper_reg_ratio, 1.0e-6) * s1;

    CertifiedBoundsResult result;
    result.direction = dir;
    result.feasible = true;
    result.feasibility_violation = feas_viol;
    result.eps = eps_effective;
    result.refinement = cfg.refinement;
    result.psf_sigma_fine = cfg.psf_sigma_fine;
    result.s1 = s1;
    result.s2 = s2_phys;
    result.delta_truncation = 0.0;
    result.j_uniform = j_uniform;

    auto mark_infeasible = [&](CertifiedBoundsResult& r) {
        const amrex::Real nan_v = std::numeric_limits<amrex::Real>::quiet_NaN();
        r.feasible = false;
        r.phi_min = nan_v;
        r.phi_max = nan_v;
        r.j_lower = nan_v;
        r.j_upper = nan_v;
        r.tau_lower = nan_v;
        r.tau_upper_finite = false;
        r.tau_upper = nan_v;
        r.lower.primal_value = nan_v;
        r.lower.certified = nan_v;
        r.lower.extensive_primal = nan_v;
        r.lower.extensive_certified = nan_v;
        r.upper.primal_value = nan_v;
        r.upper.certified = nan_v;
        r.upper.extensive_primal = nan_v;
        r.upper.extensive_certified = nan_v;
        for (amrex::MultiFab* mf_s : {mf_d_j_lower_d_u_out, mf_d_j_lower_d_eps_out,
                                      mf_d_j_upper_d_u_out, mf_d_j_upper_d_eps_out}) {
            if (mf_s != nullptr) {
                mf_s->setVal(nan_v);
            }
        }
    };

    const bool dual_infeasible = (farkas_d0 > 1.0e-10) || (lb_pos > -lb_neg + 1.0e-7) ||
                                 (lb_pos > 1.0 + 1.0e-7) || (-lb_neg < -1.0e-7);
    const bool primal_infeasible =
        (feas_viol > std::max<amrex::Real>(1.0e-3, 0.25 * eps_max + 1.0e-5));
    if (dual_infeasible || primal_infeasible) {
        mark_infeasible(result);
        return result;
    }

    const amrex::Real phi_min = std::clamp<amrex::Real>(lb_pos, 0.0, 1.0);
    const amrex::Real phi_max = std::clamp<amrex::Real>(-lb_neg, 0.0, 1.0);
    result.phi_min = phi_min;
    result.phi_max = phi_max;

    // Zero-initialise requested Danskin sensitivity outputs
    for (amrex::MultiFab* mf_s : {mf_d_j_lower_d_u_out, mf_d_j_lower_d_eps_out,
                                  mf_d_j_upper_d_u_out, mf_d_j_upper_d_eps_out}) {
        if (mf_s != nullptr) {
            mf_s->setVal(0.0);
        }
    }

    // 1. Lower bound J^-
    if (cfg.compute_lower) {
        if (s2_phys > 0.0) {
            const amrex::Real rho_at_min = phi_min / s1 + (1.0 - phi_min) / s2_phys;
            const amrex::Real rho_at_max = phi_max / s1 + (1.0 - phi_max) / s2_phys;
            const amrex::Real rho_max = std::max(rho_at_min, rho_at_max);
            const amrex::Real reuss_lb = j_uniform / rho_max;

            amrex::MultiFab mf_y_lo_best;
            if (want_lo_sens) {
                mf_y_lo_best.define(ba_c, dm, 1, 0);
                mf_y_lo_best.setVal(0.0);
            }

            EndpointBoundSummary lo_sum = runFistaSeparable(
                [&](const amrex::MultiFab& th, amrex::MultiFab& g) {
                    return net_obj.evalLower(th, s1, s2_phys, g);
                },
                sop, mf_lo, mf_hi, mf_th_mid, cfg.max_fista_iters, cfg.rtol, cfg.check_every,
                cfg.time_limit, cfg.verbose, mf_theta_lower_out,
                want_lo_sens ? &mf_y_lo_best : nullptr);

            const amrex::Real fista_ext_lo = lo_sum.extensive_certified;
            lo_sum.extensive_certified = std::max(fista_ext_lo, reuss_lb);
            lo_sum.primal_value = lo_sum.extensive_primal / norm_scale;
            const amrex::Real raw_j_lo = lo_sum.extensive_certified / norm_scale;
            lo_sum.certified = std::clamp<amrex::Real>(raw_j_lo, 0.0, 1.0);

            if (want_lo_sens && raw_j_lo > 0.0 && raw_j_lo < 1.0) {
                if (fista_ext_lo >= reuss_lb) {
                    const amrex::Real inv_ns = 1.0 / norm_scale;
                    fillDanskinSensitivity(mf_y_lo_best, inv_ns, -inv_ns, mf_d_j_lower_d_u_out,
                                           mf_d_j_lower_d_eps_out);
                } else {
                    const amrex::Real dj_dphi =
                        -((1.0 / s1) - (1.0 / s2_phys)) / (s1 * rho_max * rho_max);
                    if (rho_at_min >= rho_at_max) {
                        if (lb_pos > 0.0 && lb_pos < 1.0) {
                            fillDanskinSensitivity(mf_y_phi_pos, dj_dphi, -dj_dphi,
                                                   mf_d_j_lower_d_u_out, mf_d_j_lower_d_eps_out);
                        }
                    } else {
                        if (-lb_neg > 0.0 && -lb_neg < 1.0) {
                            fillDanskinSensitivity(mf_y_phi_neg, -dj_dphi, dj_dphi,
                                                   mf_d_j_lower_d_u_out, mf_d_j_lower_d_eps_out);
                        }
                    }
                }
            }

            result.lower = std::move(lo_sum);
            result.j_lower = result.lower.certified;
        } else {
            // Strictly insulating solid (s2 = 0 on binary {0, 1}^n):
            // Solve exact half-cell forward network on cells forced to chi_j = 1, using
            // phase-free Float64 solver (immune to global ParmParse overrides) + DMP residual
            // slack.
            const amrex::Real t_lo0 = amrex::second();
            amrex::iMultiFab mf_forced(ba_f, dm, 1, 1);
            sop.buildForcedConductingMask(mf_lo, mf_forced);
            if (mf_theta_lower_out != nullptr) {
                for (amrex::MFIter mfi(*mf_theta_lower_out, amrex::TilingIfNotGPU()); mfi.isValid();
                     ++mfi) {
                    const amrex::Box& bx = mfi.tilebox();
                    const auto dst = mf_theta_lower_out->array(mfi);
                    const auto src = mf_forced.const_array(mfi);
                    amrex::ParallelFor(bx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
                        dst(i, j, k, 0) = static_cast<amrex::Real>(src(i, j, k, 0));
                    });
                }
            }

            PercolationCheck pc(net_obj.unitGeometry(), ba_f, dm, mf_forced, 1, dir, 0);
            EndpointBoundSummary lo_sum;
            if (pc.percolates() && pc.activeVolumeFraction() > 0.0) {
                const amrex::iMultiFab& mf_act = pc.activeMask();
                amrex::MultiFab mf_dc_forced(ba_f, dm, 1, 1);
                mf_dc_forced.setVal(0.0);
                for (amrex::MFIter mfi(mf_dc_forced, amrex::TilingIfNotGPU()); mfi.isValid();
                     ++mfi) {
                    const amrex::Box& bx = mfi.tilebox();
                    const auto dca = mf_dc_forced.array(mfi);
                    const auto ma = mf_act.const_array(mfi);
                    amrex::ParallelFor(bx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
                        dca(i, j, k, 0) = (ma(i, j, k, 0) != 0) ? s1 : 0.0;
                    });
                }
                mf_dc_forced.FillBoundary(net_obj.unitGeometry().periodicity());

                bool bin_converged = false;
                const amrex::MultiFab* mf_v_ptr = nullptr;
                std::unique_ptr<TortuosityMLMG> bin_mlmg;
                std::unique_ptr<TortuosityHypre> bin_hypre;
                if (cfg.use_hypre) {
                    bin_hypre = std::make_unique<TortuosityHypre>(
                        net_obj.unitGeometry(), ba_f, dm, mf_dc_forced, dir, cfg.hypre_solver, ".",
                        1.0, 0.0, 0, false, PrecondType::PFMG, BCType::DirichletHalfCellFace,
                        false);
                    bin_hypre->setSolverTolerance(cfg.inner_tol);
                    bin_hypre->setMaxIterations(cfg.inner_maxiter);
                    bin_hypre->solve();
                    bin_converged = bin_hypre->getSolverConverged();
                    mf_v_ptr = &bin_hypre->getSolutionField();
                } else {
                    bin_mlmg = std::make_unique<TortuosityMLMG>(
                        net_obj.unitGeometry(), ba_f, dm, mf_dc_forced, dir, ".", 1.0, 0.0, 0,
                        false, cfg.inner_tol, cfg.inner_maxiter, 30, MLMGPrecision::Float64, false);
                    bin_mlmg->setSolverTolerance(cfg.inner_tol);
                    bin_mlmg->setMaxIterations(cfg.inner_maxiter);
                    bin_mlmg->solve();
                    bin_converged = bin_mlmg->getSolverConverged();
                    mf_v_ptr = &bin_mlmg->getSolutionField();
                }

                const amrex::Box dom = net_obj.unitGeometry().Domain();
                const int idir = static_cast<int>(dir);
                const int dom_lo_dir = dom.smallEnd(idir);
                const int dom_hi_dir = dom.bigEnd(idir);
                const auto w_ax = net_obj.axisWeights();

                amrex::ReduceOps<amrex::ReduceOpSum, amrex::ReduceOpSum, amrex::ReduceOpSum,
                                 amrex::ReduceOpSum>
                    b_rop;
                amrex::ReduceData<amrex::Real, amrex::Real, amrex::Real, amrex::Real> b_rdata(
                    b_rop);
                using Tuple4 = amrex::GpuTuple<amrex::Real, amrex::Real, amrex::Real, amrex::Real>;

                for (amrex::MFIter mfi(mf_dc_forced, amrex::TilingIfNotGPU()); mfi.isValid();
                     ++mfi) {
                    const amrex::Box& bx = mfi.tilebox();
                    const auto ma = mf_act.const_array(mfi);
                    const auto va = mf_v_ptr->const_array(mfi);
                    b_rop.eval(bx, b_rdata, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
                        if (ma(i, j, k, 0) == 0) {
                            return Tuple4{0.0, 0.0, 0.0, 0.0};
                        }
                        const amrex::IntVect iv(i, j, k);
                        const amrex::Real vp = va(i, j, k, 0);
                        amrex::Real j_loc = 0.0;
                        amrex::Real rv = 0.0;
                        amrex::Real rhs_p = 0.0;
                        const int offsets[6][3] = {{-1, 0, 0}, {1, 0, 0},  {0, -1, 0},
                                                   {0, 1, 0},  {0, 0, -1}, {0, 0, 1}};
                        for (int nb = 0; nb < 6; ++nb) {
                            const int ni = i + offsets[nb][0];
                            const int nj = j + offsets[nb][1];
                            const int nk = k + offsets[nb][2];
                            if (dom.contains(amrex::IntVect(ni, nj, nk)) &&
                                ma(ni, nj, nk, 0) != 0) {
                                const amrex::Real g = w_ax[nb / 2] * s1;
                                const amrex::Real dv = vp - va(ni, nj, nk, 0);
                                j_loc += 0.5 * g * dv * dv;
                                rv += g * dv;
                            }
                        }
                        if (iv[idir] == dom_lo_dir) {
                            const amrex::Real gT = 2.0 * s1;
                            const amrex::Real dvT = 1.0 - vp;
                            j_loc += gT * dvT * dvT;
                            rv += gT * (vp - 1.0);
                            rhs_p += gT;
                        }
                        if (iv[idir] == dom_hi_dir) {
                            const amrex::Real gB = 2.0 * s1;
                            j_loc += gB * vp * vp;
                            rv += gB * vp;
                        }
                        const amrex::Real v_opt = (rv < 0.0) ? 1.0 : 0.0;
                        return Tuple4{j_loc, rv * rv, rhs_p * rhs_p, rv * (v_opt - vp)};
                    });
                }

                auto bt = b_rdata.value();
                amrex::Real b_sums[4] = {amrex::get<0>(bt), amrex::get<1>(bt), amrex::get<2>(bt),
                                         amrex::get<3>(bt)};
                amrex::ParallelDescriptor::ReduceRealSum(b_sums, 4);

                const amrex::Real E_act = b_sums[0];
                const amrex::Real rel_res =
                    (b_sums[2] > 0.0) ? std::sqrt(b_sums[1] / b_sums[2]) : 0.0;
                const amrex::Real cert_err = std::max<amrex::Real>(0.0, -2.0 * b_sums[3]);

                lo_sum.solver_rel_residual = rel_res;
                lo_sum.solver_cert_err = cert_err;
                lo_sum.fista_iters = 1;
                if (bin_converged) {
                    const amrex::Real ext_cert = std::max<amrex::Real>(0.0, E_act - cert_err);
                    lo_sum.extensive_primal = E_act;
                    lo_sum.dual_lb_uncorrected = E_act;
                    lo_sum.extensive_certified = ext_cert;
                    lo_sum.primal_value = E_act / norm_scale;
                    lo_sum.certified = std::clamp<amrex::Real>(ext_cert / norm_scale, 0.0, 1.0);
                }
            }
            lo_sum.elapsed_s = amrex::second() - t_lo0;
            result.lower = std::move(lo_sum);
            result.j_lower = result.lower.certified;
        }
    }

    // 2. Upper bound J^+
    if (cfg.compute_upper) {
        const amrex::Real a_at_min = s2_upper + (s1 - s2_upper) * phi_min;
        const amrex::Real a_at_max = s2_upper + (s1 - s2_upper) * phi_max;
        const amrex::Real a_max = std::max(a_at_min, a_at_max);
        const amrex::Real voigt_inv_lb = 1.0 / (j_uniform * std::max<amrex::Real>(a_max, 1.0e-30));

        // Reset warm-start before switching from Reuss to Voigt objective
        VariationalNetworkObjective net_up(sop.fineGeometry(), ba_f, dm, dir, cfg.use_hypre,
                                           cfg.hypre_solver, cfg.inner_tol, cfg.inner_maxiter, 0);

        amrex::MultiFab mf_y_up_best;
        if (want_up_sens) {
            mf_y_up_best.define(ba_c, dm, 1, 0);
            mf_y_up_best.setVal(0.0);
        }

        EndpointBoundSummary up_sum = runFistaSeparable(
            [&](const amrex::MultiFab& th, amrex::MultiFab& g) {
                return net_up.evalUpper(th, s1, s2_upper, g);
            },
            sop, mf_lo, mf_hi, mf_th_mid, cfg.max_fista_iters, cfg.rtol, cfg.check_every,
            cfg.time_limit, cfg.verbose, mf_theta_upper_out,
            want_up_sens ? &mf_y_up_best : nullptr);

        const amrex::Real fista_ext_inv = up_sum.extensive_certified;
        const amrex::Real cert_inv = std::max(fista_ext_inv, voigt_inv_lb);
        const amrex::Real ext_primal_J =
            (up_sum.extensive_primal > 0.0) ? (1.0 / up_sum.extensive_primal) : 0.0;
        const amrex::Real ext_cert_J =
            (cert_inv > 0.0) ? (1.0 / cert_inv) : std::numeric_limits<amrex::Real>::infinity();

        up_sum.extensive_primal = ext_primal_J;
        up_sum.extensive_certified = ext_cert_J;
        up_sum.primal_value = ext_primal_J / norm_scale;
        const amrex::Real raw_j_up = ext_cert_J / norm_scale;
        up_sum.certified = std::clamp<amrex::Real>(raw_j_up, 0.0, 1.0);
        if (cfg.compute_lower && result.j_lower > up_sum.certified + 1.0e-6) {
            result.upper = std::move(up_sum);
            mark_infeasible(result);
            return result;
        }
        const bool clamped_to_lower = (cfg.compute_lower && result.j_lower > up_sum.certified);
        if (clamped_to_lower) {
            up_sum.certified = result.j_lower;
        }

        if (want_up_sens && cert_inv > 0.0 && raw_j_up > 0.0 && raw_j_up < 1.0 &&
            !clamped_to_lower) {
            if (fista_ext_inv >= voigt_inv_lb) {
                const amrex::Real pos_scale = norm_scale * raw_j_up * raw_j_up;
                fillDanskinSensitivity(mf_y_up_best, -pos_scale, pos_scale, mf_d_j_upper_d_u_out,
                                       mf_d_j_upper_d_eps_out);
            } else {
                const amrex::Real dj_dphi = (s1 - s2_upper) / s1;
                if (a_at_max >= a_at_min) {
                    if (-lb_neg > 0.0 && -lb_neg < 1.0) {
                        fillDanskinSensitivity(mf_y_phi_neg, -dj_dphi, dj_dphi,
                                               mf_d_j_upper_d_u_out, mf_d_j_upper_d_eps_out);
                    }
                } else {
                    if (lb_pos > 0.0 && lb_pos < 1.0) {
                        fillDanskinSensitivity(mf_y_phi_pos, dj_dphi, -dj_dphi,
                                               mf_d_j_upper_d_u_out, mf_d_j_upper_d_eps_out);
                    }
                }
            }
        }

        result.upper = std::move(up_sum);
        result.j_upper = result.upper.certified;
    }

    if (result.j_upper > 0.0) {
        result.tau_lower = std::max<amrex::Real>(1.0, result.phi_min / result.j_upper);
    } else {
        result.tau_lower = std::numeric_limits<amrex::Real>::infinity();
    }
    if (result.j_lower > 0.0) {
        result.tau_upper_finite = true;
        result.tau_upper = std::max<amrex::Real>(result.tau_lower, result.phi_max / result.j_lower);
    } else {
        result.tau_upper_finite = false;
        result.tau_upper = std::numeric_limits<amrex::Real>::infinity();
    }

    return result;
}

} // namespace OpenImpala
