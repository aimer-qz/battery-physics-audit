// Standalone C++17 computational kernel for battery-physics-audit v2:
//  - Kernel A: Non-negative mechanistic degradation inversion & Bacon-Watts knee CI
//  - Kernel B: Group-aware nested Ridge + Exact Bayes Importance-Weighted Asymmetric
//              Conformal Prediction (IW-APCS) + strong Fixed-Discount & Flat-q90 baselines
// Compile manually if needed:
//   g++ -O3 -std=c++17 -shared -fPIC battery_core_v2.cpp -o battery_core_v2.so

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <random>
#include <utility>
#include <vector>

namespace {

inline double clamp_d(double v, double lo, double hi) {
    return std::max(lo, std::min(hi, v));
}

double percentile_sorted(const std::vector<double>& sv, double q_pct) {
    int n = static_cast<int>(sv.size());
    if (n == 0) return 0.0;
    if (n == 1) return sv[0];
    double pos = (n - 1) * (q_pct / 100.0);
    int lo = static_cast<int>(std::floor(pos));
    int hi = static_cast<int>(std::ceil(pos));
    if (lo == hi) return sv[lo];
    double frac = pos - lo;
    return sv[lo] * (1.0 - frac) + sv[hi] * frac;
}

double weighted_quantile_pairs(std::vector<std::pair<double, double>>& vw, double tau_prob) {
    if (vw.empty()) return 0.0;
    std::sort(vw.begin(), vw.end(), [](const auto& a, const auto& b) {
        return a.first < b.first;
    });
    double tot_w = 0.0;
    for (const auto& p : vw) tot_w += std::max(0.0, p.second);
    if (tot_w <= 1e-12) return vw.back().first;
    double target = clamp_d(tau_prob, 0.0, 1.0) * tot_w;
    double acc = 0.0;
    for (const auto& p : vw) {
        acc += std::max(0.0, p.second);
        if (acc >= target) return p.first;
    }
    return vw.back().first;
}

struct Fit1Res {
    double s0;
    double a;
    double sse;
};

Fit1Res fit_1basis_nonneg(const std::vector<double>& y, const std::vector<double>& basis) {
    int n = static_cast<int>(y.size());
    double my = 0.0, mb = 0.0;
    for (int i = 0; i < n; ++i) {
        my += y[i];
        mb += basis[i];
    }
    my /= n;
    mb /= n;
    double num = 0.0, den = 0.0;
    for (int i = 0; i < n; ++i) {
        double db = basis[i] - mb;
        num += db * (my - y[i]);
        den += db * db;
    }
    double a = (den > 1e-14) ? (num / den) : 1e-6;
    if (a < 1e-7) a = 1e-7;
    double s0 = clamp_d(my + a * mb, 0.85, 1.15);
    double num2 = 0.0, den2 = 0.0;
    for (int i = 0; i < n; ++i) {
        num2 += basis[i] * (s0 - y[i]);
        den2 += basis[i] * basis[i];
    }
    if (den2 > 1e-14) a = std::max(1e-7, num2 / den2);
    double sse = 0.0;
    for (int i = 0; i < n; ++i) {
        double err = y[i] - (s0 - a * basis[i]);
        sse += err * err;
    }
    return {s0, a, sse};
}

bool solve_3x3(double A[3][3], double b[3], double x[3]) {
    double M[3][4];
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) M[r][c] = A[r][c];
        M[r][3] = b[r];
    }
    for (int col = 0; col < 3; ++col) {
        int piv = col;
        for (int r = col + 1; r < 3; ++r) {
            if (std::fabs(M[r][col]) > std::fabs(M[piv][col])) piv = r;
        }
        if (std::fabs(M[piv][col]) < 1e-13) return false;
        if (piv != col) {
            for (int c = col; c < 4; ++c) std::swap(M[col][c], M[piv][c]);
        }
        double inv = 1.0 / M[col][col];
        for (int c = col; c < 4; ++c) M[col][c] *= inv;
        for (int r = 0; r < 3; ++r) {
            if (r == col) continue;
            double f = M[r][col];
            for (int c = col; c < 4; ++c) M[r][c] -= f * M[col][c];
        }
    }
    for (int r = 0; r < 3; ++r) x[r] = M[r][3];
    return true;
}

struct FitDualRes {
    double s0;
    double a;
    double c;
    double d;
    double sse;
};

FitDualRes fit_dual_for_d(const std::vector<double>& y, const std::vector<double>& b1, double d) {
    int n = static_cast<int>(y.size());
    std::vector<double> b2(n);
    for (int i = 0; i < n; ++i) {
        double n_k = (i + 1) / 1000.0;
        b2[i] = std::exp(clamp_d(d * n_k, 0.0, 12.0)) - 1.0;
    }

    double G[3][3] = {{0.0}};
    double rhs[3] = {0.0};
    for (int i = 0; i < n; ++i) {
        double f0 = 1.0, f1 = -b1[i], f2 = -b2[i];
        double f[3] = {f0, f1, f2};
        for (int r = 0; r < 3; ++r) {
            rhs[r] += f[r] * y[i];
            for (int c = 0; c < 3; ++c) G[r][c] += f[r] * f[c];
        }
    }
    G[1][1] += 1e-11;
    G[2][2] += 1e-11;

    FitDualRes best{1.0, 0.0, 0.0, d, 1e30};
    double sol[3] = {0.0};
    if (solve_3x3(G, rhs, sol)) {
        double s0 = sol[0], a = sol[1], c = sol[2];
        if (a >= 0.0 && c >= 0.0 && s0 >= 0.85 && s0 <= 1.15 && (a + c) > 1e-8) {
            double sse = 0.0;
            for (int i = 0; i < n; ++i) {
                double err = y[i] - (s0 - a * b1[i] - c * b2[i]);
                sse += err * err;
            }
            return {s0, a, c, d, sse};
        }
    }
    Fit1Res r1 = fit_1basis_nonneg(y, b1);
    if (r1.sse < best.sse) best = {r1.s0, r1.a, 0.0, d, r1.sse};
    Fit1Res r2 = fit_1basis_nonneg(y, b2);
    if (r2.sse < best.sse) best = {r2.s0, 0.0, r2.a, d, r2.sse};
    return best;
}

double predict_eol_dual(double s0, double a, double c, double d) {
    if (s0 <= 0.80) return 1.0;
    auto val_at = [&](double cyc) -> double {
        double n_k = cyc / 1000.0;
        double e_term = std::exp(clamp_d(d * n_k, 0.0, 15.0)) - 1.0;
        return s0 - a * std::sqrt(cyc) - c * e_term;
    };
    double lo = 1.0, hi = 20000.0;
    if (val_at(hi) > 0.80) return 20000.0;
    for (int it = 0; it < 42; ++it) {
        double mid = 0.5 * (lo + hi);
        if (val_at(mid) > 0.80) lo = mid;
        else hi = mid;
    }
    return 0.5 * (lo + hi);
}

bool check_unconstrained_poly2_violation(const std::vector<double>& y) {
    int n = static_cast<int>(y.size());
    int horizon_max = std::min(3000, std::max(n + 200, 3 * n));
    double G[3][3] = {{0.0}};
    double rhs[3] = {0.0};
    for (int i = 0; i < n; ++i) {
        double x = static_cast<double>(i + 1) / 100.0;
        double f[3] = {1.0, x, x * x};
        for (int r = 0; r < 3; ++r) {
            rhs[r] += f[r] * y[i];
            for (int c = 0; c < 3; ++c) G[r][c] += f[r] * f[c];
        }
    }
    G[2][2] += 1e-10;
    double coef[3] = {0.0};
    if (!solve_3x3(G, rhs, coef)) return false;
    double x_lo = static_cast<double>(n + 1) / 100.0;
    double x_hi = static_cast<double>(horizon_max) / 100.0;
    double d_lo = coef[1] + 2.0 * coef[2] * x_lo;
    double d_hi = coef[1] + 2.0 * coef[2] * x_hi;
    return (d_lo > 1e-5 || d_hi > 1e-5);
}

double detect_knee_bw(const std::vector<double>& y) {
    int n = static_cast<int>(y.size());
    if (n < 50) return -1.0;
    double sum_x = 0.0, sum_y = 0.0, sum_xx = 0.0, sum_xy = 0.0;
    for (int i = 0; i < n; ++i) {
        double x = static_cast<double>(i);
        sum_x += x; sum_y += y[i]; sum_xx += x * x; sum_xy += x * y[i];
    }
    double b1 = (n * sum_xy - sum_x * sum_y) / std::max(1e-12, n * sum_xx - sum_x * sum_x);
    double b0 = (sum_y - b1 * sum_x) / n;
    double sse1 = 0.0;
    for (int i = 0; i < n; ++i) {
        double e = y[i] - (b0 + b1 * i);
        sse1 += e * e;
    }
    if (sse1 <= 1e-12) return -1.0;

    int klo = std::max(15, static_cast<int>(0.15 * n));
    int khi = std::min(n - 15, static_cast<int>(0.85 * n));
    if (khi <= klo) return -1.0;

    double best_sse = sse1;
    int best_k = -1;
    for (int k = klo; k <= khi; ++k) {
        double G[3][3] = {{0.0}};
        double rhs[3] = {0.0};
        for (int i = 0; i < n; ++i) {
            double h = (i > k) ? static_cast<double>(i - k) : 0.0;
            double f[3] = {1.0, static_cast<double>(i), h};
            for (int r = 0; r < 3; ++r) {
                rhs[r] += f[r] * y[i];
                for (int c = 0; c < 3; ++c) G[r][c] += f[r] * f[c];
            }
        }
        double coef[3] = {0.0};
        if (!solve_3x3(G, rhs, coef)) continue;
        double s1 = coef[1], s2 = coef[1] + coef[2];
        if (s2 < -1e-5 && s1 <= 5e-4 && (-s2) > 1.5 * std::max(1e-5, -s1)) {
            double sse2 = 0.0;
            for (int i = 0; i < n; ++i) {
                double h = (i > k) ? static_cast<double>(i - k) : 0.0;
                double e = y[i] - (coef[0] + coef[1] * i + coef[2] * h);
                sse2 += e * e;
            }
            if (sse2 < best_sse) {
                best_sse = sse2;
                best_k = k;
            }
        }
    }
    if (best_k < 0 || (sse1 - best_sse) / sse1 < 0.25) return -1.0;
    return static_cast<double>(best_k + 1);
}

bool solve_linear_pd(int d, std::vector<double>& A, std::vector<double>& b, std::vector<double>& x) {
    std::vector<double> L(d * d, 0.0);
    for (int i = 0; i < d; ++i) {
        for (int j = 0; j <= i; ++j) {
            double sum = A[i * d + j];
            for (int k = 0; k < j; ++k) sum -= L[i * d + k] * L[j * d + k];
            if (i == j) {
                if (sum <= 1e-13) return false;
                L[i * d + j] = std::sqrt(sum);
            } else {
                L[i * d + j] = sum / L[j * d + j];
            }
        }
    }
    std::vector<double> y(d, 0.0);
    for (int i = 0; i < d; ++i) {
        double sum = b[i];
        for (int k = 0; k < i; ++k) sum -= L[i * d + k] * y[k];
        y[i] = sum / L[i * d + i];
    }
    x.assign(d, 0.0);
    for (int i = d - 1; i >= 0; --i) {
        double sum = y[i];
        for (int k = i + 1; k < d; ++k) sum -= L[k * d + i] * x[k];
        x[i] = sum / L[i * d + i];
    }
    return true;
}

double calc_cvar5_high(std::vector<double> v) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    int k5 = std::max(1, static_cast<int>(std::floor(0.05 * v.size())));
    double s = 0.0;
    for (size_t i = v.size() - k5; i < v.size(); ++i) s += v[i];
    return s / k5;
}

} // namespace

extern "C" {

// Kernel A: Mechanistic inversion + residual bootstrap (length 24 out_stats)
int invert_trajectory_mechanistic_c(
    const double* soh_ptr,
    int total_len,
    int n_win,
    int n_boot,
    uint64_t seed,
    double* out_stats
) {
    if (!soh_ptr || !out_stats || total_len < 15) return -1;
    int m = (n_win <= 0 || n_win > total_len) ? total_len : n_win;
    std::vector<double> y(soh_ptr, soh_ptr + m);
    std::vector<double> b_sqrt(m), b_lin(m);
    for (int i = 0; i < m; ++i) {
        b_sqrt[i] = std::sqrt(static_cast<double>(i + 1));
        b_lin[i] = static_cast<double>(i + 1);
    }

    auto fit_all = [&](const std::vector<double>& yv,
                       double& sei_eol, double& lin_eol, double& pow_eol, double& dual_eol,
                       double& sei_sse, double& lin_sse, double& pow_sse, double& dual_sse,
                       double& best_b, double& d_a, double& d_c, double& d_d, double& d_s0) {
        Fit1Res rs = fit_1basis_nonneg(yv, b_sqrt);
        sei_sse = rs.sse;
        sei_eol = (rs.s0 <= 0.80) ? 1.0 : std::pow((rs.s0 - 0.80) / rs.a, 2.0);
        sei_eol = clamp_d(sei_eol, 1.0, 20000.0);

        Fit1Res rl = fit_1basis_nonneg(yv, b_lin);
        lin_sse = rl.sse;
        lin_eol = (rl.s0 <= 0.80) ? 1.0 : (rl.s0 - 0.80) / rl.a;
        lin_eol = clamp_d(lin_eol, 1.0, 20000.0);

        pow_sse = 1e30;
        Fit1Res best_rp{1.0, 1e-4, 1e30};
        best_b = 1.0;
        std::vector<double> bp(m);
        for (int gi = 0; gi <= 45; ++gi) {
            double b = 0.25 + 0.05 * gi;
            for (int i = 0; i < m; ++i) bp[i] = std::pow(static_cast<double>(i + 1), b);
            Fit1Res rp = fit_1basis_nonneg(yv, bp);
            if (rp.sse < pow_sse) {
                pow_sse = rp.sse;
                best_rp = rp;
                best_b = b;
            }
        }
        pow_eol = (best_rp.s0 <= 0.80) ? 1.0 : std::pow((best_rp.s0 - 0.80) / best_rp.a, 1.0 / best_b);
        pow_eol = clamp_d(pow_eol, 1.0, 20000.0);

        FitDualRes best_rd{1.0, 0.0, 0.0, 1.0, 1e30};
        for (int gi = 0; gi < 28; ++gi) {
            double d = 0.2 + 0.28 * gi;
            FitDualRes rd = fit_dual_for_d(yv, b_sqrt, d);
            if (rd.sse < best_rd.sse) best_rd = rd;
        }
        double d_center = best_rd.d;
        for (int gi = -5; gi <= 5; ++gi) {
            double d = clamp_d(d_center + 0.04 * gi, 0.15, 8.5);
            FitDualRes rd = fit_dual_for_d(yv, b_sqrt, d);
            if (rd.sse < best_rd.sse) best_rd = rd;
        }
        dual_sse = best_rd.sse;
        d_a = best_rd.a;
        d_c = best_rd.c;
        d_d = best_rd.d;
        d_s0 = best_rd.s0;
        dual_eol = predict_eol_dual(best_rd.s0, best_rd.a, best_rd.c, best_rd.d);
    };

    double sei_eol, lin_eol, pow_eol, dual_eol;
    double sei_sse, lin_sse, pow_sse, dual_sse;
    double best_b, d_a, d_c, d_d, d_s0;
    fit_all(y, sei_eol, lin_eol, pow_eol, dual_eol, sei_sse, lin_sse, pow_sse, dual_sse, best_b, d_a, d_c, d_d, d_s0);

    auto calc_bic = [&](double sse, int k_params) -> double {
        double mse = std::max(1e-12, sse / m);
        return m * std::log(mse) + k_params * std::log(static_cast<double>(m));
    };

    bool poly_viol = check_unconstrained_poly2_violation(y);
    double sigma = clamp_d(std::sqrt(std::max(1e-10, dual_sse / std::max(1, m - 4))), 2e-4, 0.025);

    std::mt19937_64 rng(seed);
    std::normal_distribution<double> ndist(0.0, sigma);
    std::vector<double> boot_dual, boot_sei, boot_pow, boot_knee;
    boot_dual.reserve(std::max(1, n_boot));
    boot_sei.reserve(std::max(1, n_boot));
    boot_pow.reserve(std::max(1, n_boot));
    int viol_cnt = 0;

    std::vector<double> yb(m);
    for (int bi = 0; bi < n_boot; ++bi) {
        for (int i = 0; i < m; ++i) {
            yb[i] = clamp_d(y[i] + ndist(rng), 0.1, 1.25);
        }
        double b_se, b_le, b_pe, b_de, s1, s2, s3, s4, bb, da, dc, dd, ds0;
        fit_all(yb, b_se, b_le, b_pe, b_de, s1, s2, s3, s4, bb, da, dc, dd, ds0);
        boot_dual.push_back(b_de);
        boot_sei.push_back(b_se);
        boot_pow.push_back(b_pe);
        if (check_unconstrained_poly2_violation(yb)) viol_cnt++;
        if (n_win <= 0 && bi < 60) {
            double kn = detect_knee_bw(yb);
            if (kn > 0.0) boot_knee.push_back(kn);
        }
    }

    std::sort(boot_dual.begin(), boot_dual.end());
    std::sort(boot_sei.begin(), boot_sei.end());
    std::sort(boot_pow.begin(), boot_pow.end());
    std::sort(boot_knee.begin(), boot_knee.end());

    out_stats[0] = sei_eol;
    out_stats[1] = lin_eol;
    out_stats[2] = pow_eol;
    out_stats[3] = dual_eol;
    out_stats[4] = std::sqrt(sei_sse / m);
    out_stats[5] = std::sqrt(lin_sse / m);
    out_stats[6] = std::sqrt(pow_sse / m);
    out_stats[7] = std::sqrt(dual_sse / m);
    out_stats[8] = calc_bic(sei_sse, 2);
    out_stats[9] = calc_bic(dual_sse, 4);
    out_stats[10] = d_a;
    out_stats[11] = d_c;
    out_stats[12] = d_d;
    out_stats[13] = best_b;
    out_stats[14] = poly_viol ? 1.0 : 0.0;
    out_stats[15] = n_boot > 0 ? percentile_sorted(boot_dual, 10.0) : dual_eol;
    out_stats[16] = n_boot > 0 ? percentile_sorted(boot_dual, 50.0) : dual_eol;
    out_stats[17] = n_boot > 0 ? percentile_sorted(boot_dual, 90.0) : dual_eol;
    out_stats[18] = n_boot > 0 ? percentile_sorted(boot_sei, 50.0) : sei_eol;
    out_stats[19] = n_boot > 0 ? percentile_sorted(boot_pow, 50.0) : pow_eol;
    out_stats[20] = n_boot > 0 ? (100.0 * viol_cnt / n_boot) : (poly_viol ? 100.0 : 0.0);
    if (!boot_knee.empty()) {
        out_stats[21] = percentile_sorted(boot_knee, 5.0);
        out_stats[22] = percentile_sorted(boot_knee, 50.0);
        out_stats[23] = percentile_sorted(boot_knee, 95.0);
    } else {
        out_stats[21] = -1.0;
        out_stats[22] = -1.0;
        out_stats[23] = -1.0;
    }
    out_stats[24] = d_s0;
    return 0;
}

// Kernel B v2: Group-aware nested Ridge + Exact Bayes Importance-Weighted Conformal (IW-APCS)
//             + Fixed-Discount(0.75) + Flat-q90 baseline comparisons
// out_metrics layout (length 36):
//   0: raw_mape        1: raw_medape       2: raw_rmsle       3: raw_over25       4: raw_emp_cov      5: raw_asym_loss     6: raw_cvar5
//   7: disc75_mape     8: disc75_over25    9: disc75_emp_cov 10: disc75_asym_loss 11: disc75_cvar5
//  12: flat90_mape    13: flat90_over25   14: flat90_emp_cov 15: flat90_asym_loss 16: flat90_cvar5
//  17: iw_mape        18: iw_medape       19: iw_rmsle       20: iw_over25        21: iw_emp_cov      22: iw_asym_loss     23: iw_cvar5
//  24: raw_knee_ov25  25: iw_knee_ov25    26: knee_loss_red_pct
//  27: iw_q_shift_avg 28: flat90_q_shift_avg
//  29: boot_win_vs_raw_pct    30: boot_win_vs_disc75_pct   31: boot_win_vs_flat90_pct
//  32: dummy_mape             33: dummy_asym_loss          34: best_lambda_avg          35: n_evaluated
int evaluate_ood_conformal_v2_c(
    const double* X_flat,
    const double* y_eol,
    const int* fold_id,
    const int* cal_group_id,
    const int* is_knee,
    int n_samples,
    int n_features,
    int n_folds,
    double kappa,
    double fixed_disc,
    int n_boot,
    uint64_t seed,
    double* out_metrics
) {
    if (!X_flat || !y_eol || !fold_id || !cal_group_id || !is_knee || n_samples < 10 || n_features < 1) {
        return -1;
    }

    std::vector<double> p_raw(n_samples, 0.0), p_disc(n_samples, 0.0);
    std::vector<double> p_flat90(n_samples, 0.0), p_iw(n_samples, 0.0), p_dummy(n_samples, 0.0);
    std::vector<int> evaluated(n_samples, 0);

    const double lambdas[5] = {0.05, 0.5, 2.5, 12.0, 50.0};
    double lambda_sum = 0.0, iw_q_sum = 0.0, flat_q_sum = 0.0;
    int fold_used = 0;
    int D = n_features + 1;

    auto fit_predict_ridge = [&](const std::vector<int>& tr_idx,
                                 const std::vector<int>& te_idx,
                                 double lam,
                                 std::vector<double>& out_te_log) -> bool {
        int n_tr = static_cast<int>(tr_idx.size());
        if (n_tr < 4) return false;
        std::vector<double> mu(n_features, 0.0), sd(n_features, 1.0);
        for (int j = 0; j < n_features; ++j) {
            double s = 0.0;
            for (int idx : tr_idx) s += X_flat[idx * n_features + j];
            mu[j] = s / n_tr;
            double v = 0.0;
            for (int idx : tr_idx) {
                double df = X_flat[idx * n_features + j] - mu[j];
                v += df * df;
            }
            sd[j] = std::max(1e-5, std::sqrt(v / n_tr));
        }
        std::vector<double> A(D * D, 0.0), b(D, 0.0), w;
        for (int idx : tr_idx) {
            double yt = std::log(std::max(10.0, y_eol[idx]));
            std::vector<double> row(D, 1.0);
            for (int j = 0; j < n_features; ++j) {
                row[j] = clamp_d((X_flat[idx * n_features + j] - mu[j]) / sd[j], -8.0, 8.0);
            }
            for (int r = 0; r < D; ++r) {
                b[r] += row[r] * yt;
                for (int c = 0; c < D; ++c) A[r * D + c] += row[r] * row[c];
            }
        }
        for (int j = 0; j < n_features; ++j) A[j * D + j] += lam;
        A[(D - 1) * D + (D - 1)] += 1e-8;
        if (!solve_linear_pd(D, A, b, w)) return false;

        out_te_log.resize(te_idx.size());
        for (size_t k = 0; k < te_idx.size(); ++k) {
            int idx = te_idx[k];
            double yp = w[D - 1];
            for (int j = 0; j < n_features; ++j) {
                double xnorm = clamp_d((X_flat[idx * n_features + j] - mu[j]) / sd[j], -8.0, 8.0);
                yp += w[j] * xnorm;
            }
            out_te_log[k] = clamp_d(yp, 2.3, 9.5);
        }
        return true;
    };

    for (int f = 0; f < n_folds; ++f) {
        std::vector<int> tr_idx, te_idx;
        for (int i = 0; i < n_samples; ++i) {
            if (fold_id[i] == f) te_idx.push_back(i);
            else tr_idx.push_back(i);
        }
        if (te_idx.empty() || tr_idx.size() < 8) continue;

        // Build inner 4-fold partition strictly grouped by cal_group_id (prevents sibling cell leakage)
        std::vector<int> uniq_g;
        for (int idx : tr_idx) uniq_g.push_back(cal_group_id[idx]);
        std::sort(uniq_g.begin(), uniq_g.end());
        uniq_g.erase(std::unique(uniq_g.begin(), uniq_g.end()), uniq_g.end());
        bool use_group = (uniq_g.size() >= 4);

        double best_lam = lambdas[2], best_mse = 1e30;
        std::vector<double> best_oof_res;
        int n_tr = static_cast<int>(tr_idx.size());

        for (double lam : lambdas) {
            double mse_acc = 0.0;
            int cnt_acc = 0;
            std::vector<double> res_fold;
            for (int inf = 0; inf < 4; ++inf) {
                std::vector<int> sub_tr, sub_cal;
                for (int k = 0; k < n_tr; ++k) {
                    int idx = tr_idx[k];
                    int bkt = use_group ? (std::abs(cal_group_id[idx]) % 4) : (k % 4);
                    if (bkt == inf) sub_cal.push_back(idx);
                    else sub_tr.push_back(idx);
                }
                if (sub_tr.size() < 4 || sub_cal.empty()) continue;
                std::vector<double> cal_log;
                if (!fit_predict_ridge(sub_tr, sub_cal, lam, cal_log)) continue;
                for (size_t k = 0; k < sub_cal.size(); ++k) {
                    double yt = std::log(std::max(10.0, y_eol[sub_cal[k]]));
                    double err = cal_log[k] - yt; // log(pred_raw / true)
                    mse_acc += err * err;
                    cnt_acc++;
                    res_fold.push_back(err);
                }
            }
            if (cnt_acc > 0 && (mse_acc / cnt_acc) < best_mse) {
                best_mse = mse_acc / cnt_acc;
                best_lam = lam;
                best_oof_res = std::move(res_fold);
            }
        }

        std::vector<double> te_log;
        if (!fit_predict_ridge(tr_idx, te_idx, best_lam, te_log)) continue;

        // 1) Flat unweighted 90% split conformal shift (kappa-invariant baseline)
        double q_flat90 = 0.0;
        // 2) Exact Bayes Importance-Weighted Conformal shift (IW-APCS):
        //    For L_kappa(gamma*pred, y), first-order condition gives E[R * I(R <= 1/gamma)] / E[R] = kappa / (1 + kappa),
        //    where R = exp(pred_log - true_log) = pred_raw / y.
        double q_iw = 0.0;
        if (!best_oof_res.empty()) {
            std::vector<double> sorted_res = best_oof_res;
            std::sort(sorted_res.begin(), sorted_res.end());
            q_flat90 = std::max(0.0, percentile_sorted(sorted_res, 90.0));

            double tau_kappa = kappa / (1.0 + kappa);
            std::vector<std::pair<double, double>> vw;
            vw.reserve(best_oof_res.size());
            for (double e : best_oof_res) {
                double R = std::exp(clamp_d(e, -4.0, 4.0));
                vw.emplace_back(R, R); // value R weighted by R
            }
            double R_star = weighted_quantile_pairs(vw, tau_kappa);
            q_iw = std::max(0.0, std::log(std::max(1e-6, R_star)));
        }

        double log_sum = 0.0;
        for (int idx : tr_idx) log_sum += std::log(std::max(10.0, y_eol[idx]));
        double dummy_val = std::exp(log_sum / n_tr);

        for (size_t k = 0; k < te_idx.size(); ++k) {
            int idx = te_idx[k];
            double raw_e = std::exp(te_log[k]);
            p_raw[idx] = raw_e;
            p_disc[idx] = raw_e * fixed_disc;
            p_flat90[idx] = std::exp(clamp_d(te_log[k] - q_flat90, 2.0, 9.5));
            p_iw[idx] = std::exp(clamp_d(te_log[k] - q_iw, 2.0, 9.5));
            p_dummy[idx] = dummy_val;
            evaluated[idx] = 1;
        }
        lambda_sum += best_lam;
        iw_q_sum += q_iw;
        flat_q_sum += q_flat90;
        fold_used++;
    }

    std::vector<int> ev_idx;
    for (int i = 0; i < n_samples; ++i) if (evaluated[i]) ev_idx.push_back(i);
    int ne = static_cast<int>(ev_idx.size());
    if (ne < 5) return -2;

    auto asym_loss = [&](double pred, double tru) -> double {
        double rel = (pred - tru) / std::max(1.0, tru);
        return (rel > 0.0) ? (kappa * rel) : (-rel);
    };

    struct StatsAgg {
        double mape = 0.0, rmsle_sq = 0.0, ov25 = 0.0, cov = 0.0, loss = 0.0;
        std::vector<double> apes, losses;
    };
    StatsAgg s_raw, s_disc, s_flat, s_iw, s_dum;
    double kp_ov = 0.0, kiw_ov = 0.0, kp_loss = 0.0, kiw_loss = 0.0;
    int k_cnt = 0;

    auto acc = [&](StatsAgg& st, double pred, double yt) {
        double ape = 100.0 * std::fabs(pred - yt) / yt;
        double le = std::log(std::max(1.0, pred)) - std::log(std::max(1.0, yt));
        double al = asym_loss(pred, yt);
        st.mape += ape;
        st.rmsle_sq += le * le;
        st.ov25 += (pred > 1.25 * yt) ? 100.0 : 0.0;
        st.cov += (pred <= yt * 1.0001) ? 100.0 : 0.0;
        st.loss += al;
        st.apes.push_back(ape);
        st.losses.push_back(al);
    };

    for (int idx : ev_idx) {
        double yt = y_eol[idx];
        acc(s_raw, p_raw[idx], yt);
        acc(s_disc, p_disc[idx], yt);
        acc(s_flat, p_flat90[idx], yt);
        acc(s_iw, p_iw[idx], yt);
        acc(s_dum, p_dummy[idx], yt);
        if (is_knee[idx]) {
            k_cnt++;
            if (p_raw[idx] > 1.25 * yt) kp_ov += 100.0;
            if (p_iw[idx] > 1.25 * yt) kiw_ov += 100.0;
            kp_loss += asym_loss(p_raw[idx], yt);
            kiw_loss += asym_loss(p_iw[idx], yt);
        }
    }

    int batch_sz = std::min(50, ne);
    std::mt19937_64 rng(seed);
    std::uniform_int_distribution<int> udist(0, ne - 1);
    std::vector<double> b_raw, b_disc, b_flat, b_iw;
    int win_raw = 0, win_disc = 0, win_flat = 0;

    for (int bi = 0; bi < n_boot; ++bi) {
        double sr = 0.0, sd_l = 0.0, sf = 0.0, si = 0.0;
        for (int k = 0; k < batch_sz; ++k) {
            int j = udist(rng);
            sr += s_raw.losses[j];
            sd_l += s_disc.losses[j];
            sf += s_flat.losses[j];
            si += s_iw.losses[j];
        }
        double mr = sr / batch_sz, md = sd_l / batch_sz, mf = sf / batch_sz, mi = si / batch_sz;
        b_raw.push_back(mr); b_disc.push_back(md); b_flat.push_back(mf); b_iw.push_back(mi);
        if (mi < mr) win_raw++;
        if (mi < md) win_disc++;
        if (mi < mf) win_flat++;
    }

    auto med_vec = [](std::vector<double> v) -> double {
        std::sort(v.begin(), v.end());
        return percentile_sorted(v, 50.0);
    };

    out_metrics[0] = s_raw.mape / ne;
    out_metrics[1] = med_vec(s_raw.apes);
    out_metrics[2] = std::sqrt(s_raw.rmsle_sq / ne);
    out_metrics[3] = s_raw.ov25 / ne;
    out_metrics[4] = s_raw.cov / ne;
    out_metrics[5] = s_raw.loss / ne;
    out_metrics[6] = calc_cvar5_high(b_raw);

    out_metrics[7] = s_disc.mape / ne;
    out_metrics[8] = s_disc.ov25 / ne;
    out_metrics[9] = s_disc.cov / ne;
    out_metrics[10] = s_disc.loss / ne;
    out_metrics[11] = calc_cvar5_high(b_disc);

    out_metrics[12] = s_flat.mape / ne;
    out_metrics[13] = s_flat.ov25 / ne;
    out_metrics[14] = s_flat.cov / ne;
    out_metrics[15] = s_flat.loss / ne;
    out_metrics[16] = calc_cvar5_high(b_flat);

    out_metrics[17] = s_iw.mape / ne;
    out_metrics[18] = med_vec(s_iw.apes);
    out_metrics[19] = std::sqrt(s_iw.rmsle_sq / ne);
    out_metrics[20] = s_iw.ov25 / ne;
    out_metrics[21] = s_iw.cov / ne;
    out_metrics[22] = s_iw.loss / ne;
    out_metrics[23] = calc_cvar5_high(b_iw);

    out_metrics[24] = (k_cnt > 0) ? (kp_ov / k_cnt) : -1.0;
    out_metrics[25] = (k_cnt > 0) ? (kiw_ov / k_cnt) : -1.0;
    out_metrics[26] = (k_cnt > 0 && kp_loss > 1e-9) ? (100.0 * (kp_loss - kiw_loss) / kp_loss) : 0.0;

    out_metrics[27] = fold_used > 0 ? (iw_q_sum / fold_used) : 0.0;
    out_metrics[28] = fold_used > 0 ? (flat_q_sum / fold_used) : 0.0;

    out_metrics[29] = (n_boot > 0) ? (100.0 * win_raw / n_boot) : (s_iw.loss < s_raw.loss ? 100.0 : 0.0);
    out_metrics[30] = (n_boot > 0) ? (100.0 * win_disc / n_boot) : (s_iw.loss < s_disc.loss ? 100.0 : 0.0);
    out_metrics[31] = (n_boot > 0) ? (100.0 * win_flat / n_boot) : (s_iw.loss < s_flat.loss ? 100.0 : 0.0);

    out_metrics[32] = s_dum.mape / ne;
    out_metrics[33] = s_dum.loss / ne;
    out_metrics[34] = fold_used > 0 ? (lambda_sum / fold_used) : 1.0;
    out_metrics[35] = static_cast<double>(ne);
    return 0;
}

} // extern "C"
