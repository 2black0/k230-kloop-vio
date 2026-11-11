#include <iostream>
#include <fstream>
#include <sstream>
#include <vector>
#include <map>
#include <string>
#include <cmath>
#include <chrono>
#include <algorithm>
#include <iomanip>
#include <cassert>
#include <memory>
#include <dlfcn.h>
#include <iterator>
#include <set>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <numeric>
#include <random>
#include <thread>
#include <filesystem>

#include <Eigen/Dense>
#include <Eigen/Geometry>
#include <Eigen/Sparse>
#include <opencv2/core.hpp>
#include <opencv2/calib3d.hpp>
#include <opencv2/features2d.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/highgui.hpp>

#include "k230_viz_dump.h"
#ifdef K230_HOST_ONNX
#include "kloop_vio/vpr_engine.h"
#endif

// =============================================================================
// SE(3) Lie Algebra Helper Functions
// =============================================================================
namespace se3_math {

inline Eigen::Matrix3d skew(const Eigen::Vector3d& w) {
    Eigen::Matrix3d S;
    S <<  0.0,   -w.z(),  w.y(),
          w.z(),  0.0,   -w.x(),
         -w.y(),  w.x(),  0.0;
    return S;
}

inline Eigen::Matrix3d expSO3(const Eigen::Vector3d& w) {
    double theta = w.norm();
    if (theta < 1e-7) {
        return Eigen::Matrix3d::Identity() + skew(w);
    }
    Eigen::Vector3d a = w / theta;
    Eigen::Matrix3d S = skew(a);
    return Eigen::Matrix3d::Identity() + std::sin(theta) * S + (1.0 - std::cos(theta)) * S * S;
}

inline Eigen::Vector3d logSO3(const Eigen::Matrix3d& R) {
    double tr = R.trace();
    double cos_theta = std::clamp((tr - 1.0) * 0.5, -1.0, 1.0);
    double theta = std::acos(cos_theta);
    if (theta < 1e-7) {
        return Eigen::Vector3d(
            0.5 * (R(2, 1) - R(1, 2)),
            0.5 * (R(0, 2) - R(2, 0)),
            0.5 * (R(1, 0) - R(0, 1))
        );
    }
    double factor = theta / (2.0 * std::sin(theta));
    return Eigen::Vector3d(
        factor * (R(2, 1) - R(1, 2)),
        factor * (R(0, 2) - R(2, 0)),
        factor * (R(1, 0) - R(0, 1))
    );
}

inline Eigen::Matrix4d expSE3(const Eigen::Matrix<double, 6, 1>& xi) {
    Eigen::Vector3d rho = xi.head<3>();
    Eigen::Vector3d w = xi.tail<3>();

    Eigen::Matrix4d T = Eigen::Matrix4d::Identity();
    double theta = w.norm();
    Eigen::Matrix3d R = expSO3(w);
    T.block<3, 3>(0, 0) = R;

    if (theta < 1e-7) {
        T.block<3, 1>(0, 3) = rho;
    } else {
        Eigen::Vector3d a = w / theta;
        Eigen::Matrix3d S = skew(a);
        Eigen::Matrix3d V = Eigen::Matrix3d::Identity() +
                            ((1.0 - std::cos(theta)) / theta) * S +
                            ((theta - std::sin(theta)) / theta) * S * S;
        T.block<3, 1>(0, 3) = V * rho;
    }
    return T;
}

inline Eigen::Matrix<double, 6, 1> logSE3(const Eigen::Matrix4d& T) {
    Eigen::Matrix3d R = T.block<3, 3>(0, 0);
    Eigen::Vector3d t = T.block<3, 1>(0, 3);
    Eigen::Vector3d w = logSO3(R);

    double theta = w.norm();
    Eigen::Matrix<double, 6, 1> xi;
    xi.tail<3>() = w;

    if (theta < 1e-7) {
        xi.head<3>() = t;
    } else {
        Eigen::Vector3d a = w / theta;
        Eigen::Matrix3d S = skew(a);
        double half_theta = 0.5 * theta;
        Eigen::Matrix3d V_inv = Eigen::Matrix3d::Identity() - 0.5 * skew(w) +
                                (1.0 - (half_theta / std::tan(half_theta))) * S * S;
        xi.head<3>() = V_inv * t;
    }
    return xi;
}

} // namespace se3_math

// =============================================================================
// Standalone Native SE(3) Pose Graph Optimizer
// =============================================================================
struct NativeSE3Edge {
    int i = 0;
    int j = 0;
    Eigen::Matrix4d T_ij = Eigen::Matrix4d::Identity();
    Eigen::Matrix<double, 6, 6> info = Eigen::Matrix<double, 6, 6>::Identity();
    bool is_loop = false;
};

class NativeSE3PoseGraphOptimizer {
public:
    // Robust kernel applied to loop edges only (odometry edges stay quadratic).
    // 0 = Huber(delta^2 = kernel_c2), 1 = Cauchy(scale^2 = kernel_c2); chi2 is the edge's Mahalanobis cost.
    static inline int kernel = 0;
    static inline double kernel_c2 = 1.0;
    static inline std::vector<std::array<double, 5>>* iter_log = nullptr;  // optional: iteration, error, lambda, step, accepted

    // Baselines for the C1 comparison: 2 = DCS (Agarwal et al. 2013, Phi = kernel_c2), 3 = GNC with the Geman-McClure
    // surrogate (Yang et al. 2020, c^2 = kernel_c2, annealed through gnc_mu by optimizeGNC).
    static inline double gnc_mu = 1.0;
    // 4 = Switchable Constraints (Suenderhauf & Protzel 2012) with a linear switch Psi(s)=s in [0,1] and switch prior information
    //     Phi = kernel_c2: min over s of s^2*chi2 + Phi*(s-1)^2 has the closed form s*=Phi/(Phi+chi2), i.e. the Geman-McClure
    //     cost without annealing (the original uses a sigmoid switch; the linear variant keeps the closed form).
    // 5 = Max-Mixture (Olson & Agarwal 2013): null hypothesis with covariance mm_alpha times wider, switched to when
    //     chi2 > kernel_c2 (continuous cost, hard max over the two components).
    static inline double mm_alpha = 1000.0;

    static double kernelCost(double chi2) {
        if (kernel == 1) return kernel_c2 * std::log1p(chi2 / kernel_c2);
        if (kernel == 2) return chi2 <= kernel_c2 ? chi2 : kernel_c2 + 2.0 * kernel_c2 * (chi2 - kernel_c2) / (kernel_c2 + chi2);
        if (kernel == 3) return gnc_mu * kernel_c2 * chi2 / (gnc_mu * kernel_c2 + chi2);
        if (kernel == 4) return kernel_c2 * chi2 / (kernel_c2 + chi2);
        if (kernel == 5) return chi2 <= kernel_c2 ? chi2 : kernel_c2 + (chi2 - kernel_c2) / mm_alpha;
        if (chi2 <= kernel_c2) return chi2;
        return 2.0 * std::sqrt(kernel_c2 * chi2) - kernel_c2;
    }
    static double kernelWeight(double chi2) {
        if (kernel == 1) return 1.0 / (1.0 + chi2 / kernel_c2);
        if (kernel == 2) { const double s = std::min(1.0, 2.0 * kernel_c2 / (kernel_c2 + chi2)); return s * s; }
        if (kernel == 3) { const double w = gnc_mu * kernel_c2 / (gnc_mu * kernel_c2 + chi2); return w * w; }
        if (kernel == 4) { const double w = kernel_c2 / (kernel_c2 + chi2); return w * w; }
        if (kernel == 5) return chi2 <= kernel_c2 ? 1.0 : 1.0 / mm_alpha;
        return chi2 <= kernel_c2 ? 1.0 : std::sqrt(kernel_c2 / chi2);
    }

    static double computeError(
        const std::vector<Eigen::Matrix4d>& poses,
        const std::vector<NativeSE3Edge>& edges
    ) {
        double total_err = 0.0;
        for (const auto& edge : edges) {
            Eigen::Matrix4d T_err = edge.T_ij.inverse() * poses[edge.i].inverse() * poses[edge.j];
            Eigen::Matrix<double, 6, 1> xi = se3_math::logSE3(T_err);
            double chi2 = xi.transpose() * edge.info * xi;

            total_err += edge.is_loop ? kernelCost(chi2) : chi2;
        }
        return total_err * 0.5;
    }

    static std::pair<std::vector<Eigen::Matrix4d>, std::pair<double, double>> optimize(
        const std::vector<Eigen::Matrix4d>& initial_poses,
        const std::vector<NativeSE3Edge>& edges,
        int max_iters = 10,
        double lambda = 1e-3
    ) {
        std::vector<Eigen::Matrix4d> poses = initial_poses;
        size_t n = poses.size();
        if (n <= 1) return {poses, {0.0, 0.0}};

        size_t num_loops = 0;
        for (const auto& e : edges) {
            if (e.is_loop) num_loops++;
        }
        if (num_loops == 0) {
            std::cout << "  [PGO] No loop edges present; odometry poses are already optimal." << std::endl;
            return {poses, {0.0, 0.0}};
        }

        double init_err = computeError(poses, edges);
        double current_err = init_err;

        for (int iter = 0; iter < max_iters; ++iter) {
            // Sparse normal equations: the odometry chain is block-tridiagonal and loops add few off-diagonal blocks.
            std::vector<Eigen::Triplet<double>> trip;
            trip.reserve(edges.size() * 4 * 36);
            auto add_block = [&trip](int r0, int c0, const Eigen::Matrix<double, 6, 6>& B) {
                for (int a = 0; a < 6; ++a)
                    for (int b = 0; b < 6; ++b) trip.emplace_back(r0 + a, c0 + b, B(a, b));
            };
            Eigen::VectorXd g = Eigen::VectorXd::Zero(6 * (n - 1));

            for (const auto& edge : edges) {
                Eigen::Matrix4d T_err = edge.T_ij.inverse() * poses[edge.i].inverse() * poses[edge.j];
                Eigen::Matrix<double, 6, 1> xi = se3_math::logSE3(T_err);

                double chi2 = xi.transpose() * edge.info * xi;
                double weight = edge.is_loop ? kernelWeight(chi2) : 1.0;

                Eigen::Matrix<double, 6, 6> W = weight * edge.info;

                // Exact first-order Jacobians of r = log(T_ij^-1 T_i^-1 T_j) for right perturbations of the nodes:
                // dr/d(delta_j) = I and dr/d(delta_i) = -Ad(T_ij^-1) (it is -I only if the two nodes coincide).
                Eigen::Matrix4d T_ji = edge.T_ij.inverse();
                Eigen::Matrix<double, 6, 6> Ad = Eigen::Matrix<double, 6, 6>::Zero();
                Ad.block<3, 3>(0, 0) = T_ji.block<3, 3>(0, 0);
                Ad.block<3, 3>(0, 3) = se3_math::skew(T_ji.block<3, 1>(0, 3)) * T_ji.block<3, 3>(0, 0);
                Ad.block<3, 3>(3, 3) = T_ji.block<3, 3>(0, 0);
                // Second-order series of the SE(3) Jacobians of log(): J_r^-1(r) = I + ad/2 + ad^2/12 (node j),
                // J_l^-1(r) = I - ad/2 + ad^2/12 (node i). They matter for loop edges with multi-sigma residuals.
                Eigen::Matrix<double, 6, 6> ad = Eigen::Matrix<double, 6, 6>::Zero();
                ad.block<3, 3>(0, 0) = se3_math::skew(xi.tail<3>());
                ad.block<3, 3>(0, 3) = se3_math::skew(xi.head<3>());
                ad.block<3, 3>(3, 3) = se3_math::skew(xi.tail<3>());
                const Eigen::Matrix<double, 6, 6> I6 = Eigen::Matrix<double, 6, 6>::Identity();
                const Eigen::Matrix<double, 6, 6> ad2 = ad * ad / 12.0;
                Eigen::Matrix<double, 6, 6> Jj = I6 + 0.5 * ad + ad2;
                Eigen::Matrix<double, 6, 6> Ji = -(I6 - 0.5 * ad + ad2) * Ad;
                Eigen::Matrix<double, 6, 6> JiT_W = Ji.transpose() * W;
                Eigen::Matrix<double, 6, 6> JjT_W = Jj.transpose() * W;

                // g = -sum J^T W r (descent direction), H = sum J^T W J
                if (edge.i > 0) {
                    int i_idx = (edge.i - 1) * 6;
                    add_block(i_idx, i_idx, JiT_W * Ji);
                    g.segment<6>(i_idx) -= JiT_W * xi;
                }
                if (edge.j > 0) {
                    int j_idx = (edge.j - 1) * 6;
                    add_block(j_idx, j_idx, JjT_W * Jj);
                    g.segment<6>(j_idx) -= JjT_W * xi;
                }
                if (edge.i > 0 && edge.j > 0) {
                    int i_idx = (edge.i - 1) * 6;
                    int j_idx = (edge.j - 1) * 6;
                    add_block(i_idx, j_idx, JiT_W * Jj);
                    add_block(j_idx, i_idx, JjT_W * Ji);
                }
            }
            Eigen::SparseMatrix<double> H(6 * (n - 1), 6 * (n - 1));
            H.setFromTriplets(trip.begin(), trip.end());

            if (g.norm() < 1e-3) {
                std::cout << "  [PGO] Converged at iter " << iter << " (g.norm=" << g.norm() << ")" << std::endl;
                break;
            }

            for (int k = 0; k < H.rows(); ++k) {
                H.coeffRef(k, k) += lambda * (H.coeff(k, k) + 1e-4);
            }

            Eigen::SimplicialLDLT<Eigen::SparseMatrix<double>> ldlt(H);
            if (ldlt.info() != Eigen::Success) break;
            Eigen::VectorXd delta_x = ldlt.solve(g);
            if (delta_x.hasNaN()) break;
            if (delta_x.norm() < 1e-4) {
                std::cout << "  [PGO] Converged at iter " << iter << " (step.norm=" << delta_x.norm() << ")" << std::endl;
                break;
            }

            std::vector<Eigen::Matrix4d> next_poses = poses;
            for (size_t i = 1; i < n; ++i) {
                Eigen::Matrix<double, 6, 1> d_xi = delta_x.segment<6>((i - 1) * 6);
                next_poses[i] = poses[i] * se3_math::expSE3(d_xi);
            }

            double next_err = computeError(next_poses, edges);
            if (iter_log) iter_log->push_back({static_cast<double>(iter), current_err, lambda, delta_x.norm(), next_err < current_err ? 1.0 : 0.0});
            if (next_err < current_err) {
                double diff = current_err - next_err;
                current_err = next_err;
                poses = next_poses;
                lambda = std::max(1e-6, lambda * 0.5);
                if (diff < 1e-4) {
                    std::cout << "  [PGO] Error reduction saturated at iter " << iter << std::endl;
                    break;
                }
            } else {
                lambda = std::min(1e4, lambda * 2.0);
            }
        }

        return {poses, {init_err, current_err}};
    }

    // Graduated non-convexity: start from a (nearly) convex surrogate and anneal mu down to the true Geman-McClure cost.
    static std::pair<std::vector<Eigen::Matrix4d>, std::pair<double, double>> optimizeGNC(
        const std::vector<Eigen::Matrix4d>& initial_poses,
        const std::vector<NativeSE3Edge>& edges,
        int max_iters
    ) {
        double max_chi2 = 0.0;
        for (const auto& e : edges) {
            if (!e.is_loop) continue;
            Eigen::Matrix<double, 6, 1> xi = se3_math::logSE3(e.T_ij.inverse() * initial_poses[e.i].inverse() * initial_poses[e.j]);
            max_chi2 = std::max(max_chi2, static_cast<double>(xi.transpose() * e.info * xi));
        }
        gnc_mu = 1.0;
        const double init_err = computeError(initial_poses, edges);
        std::vector<Eigen::Matrix4d> poses = initial_poses;
        for (double mu = std::max(1.0, 2.0 * max_chi2 / kernel_c2); mu > 1.0; mu /= 1.4) {
            gnc_mu = mu;
            poses = optimize(poses, edges, 4).first;
        }
        gnc_mu = 1.0;
        auto fin = optimize(poses, edges, max_iters);
        return {fin.first, {init_err, fin.second.second}};
    }

    // Sliding-Window / Sub-Graph PGO:
    // Sequentially processes loop closures in temporal order, optimizing local sub-graphs
    // and propagating gauge corrections forward (real-time streaming compatible, < 100 ms).
    static std::pair<std::vector<Eigen::Matrix4d>, std::pair<double, double>> optimizeSlidingWindow(
        const std::vector<Eigen::Matrix4d>& initial_poses,
        const std::vector<NativeSE3Edge>& edges,
        int max_window_nodes = 60,
        int local_iters = 4
    ) {
        std::vector<Eigen::Matrix4d> poses = initial_poses;
        size_t n = poses.size();
        if (n <= 1) return {poses, {0.0, 0.0}};

        // Extract and sort verified loop edges chronologically by query_idx
        std::vector<NativeSE3Edge> loop_edges;
        for (const auto& e : edges) {
            if (e.is_loop) loop_edges.push_back(e);
        }
        if (loop_edges.empty()) {
            std::cout << "  [PGO-Window] No loop edges; retaining odometry poses." << std::endl;
            return {poses, {0.0, 0.0}};
        }

        std::sort(loop_edges.begin(), loop_edges.end(), [](const NativeSE3Edge& a, const NativeSE3Edge& b) {
            return a.i < b.i;
        });

        double init_err = computeError(poses, edges);
        std::cout << "  [PGO-Window] Running sequential sliding-window optimization on " 
                  << loop_edges.size() << " loop edges..." << std::endl;

        for (size_t l_idx = 0; l_idx < loop_edges.size(); ++l_idx) {
            const auto& loop = loop_edges[l_idx];
            int q_idx = loop.i; // Query (newer)
            int t_idx = loop.j; // Train (older)
            if (q_idx <= t_idx || q_idx >= static_cast<int>(n) || t_idx < 0) continue;

            int local_start = t_idx;
            int M = q_idx - local_start + 1;
            bool anchor_is_prior = false;
            Eigen::Matrix4d T_q_target = Eigen::Matrix4d::Identity();

            if (M > max_window_nodes) {
                local_start = std::max(0, q_idx - max_window_nodes);
                M = q_idx - local_start + 1;
                anchor_is_prior = true;
                T_q_target = poses[t_idx] * loop.T_ij.inverse();
            }

            if (M <= 2) continue;

            // Build local sub-graph poses
            std::vector<Eigen::Matrix4d> local_poses(M);
            for (int k = 0; k < M; ++k) {
                local_poses[k] = poses[local_start + k];
            }

            // Local edges
            std::vector<NativeSE3Edge> local_edges;
            Eigen::Matrix<double, 6, 6> odom_info = Eigen::Matrix<double, 6, 6>::Identity() * 500.0;
            for (int k = 0; k + 1 < M; ++k) {
                NativeSE3Edge e_loc;
                e_loc.i = k;
                e_loc.j = k + 1;
                e_loc.T_ij = local_poses[k].inverse() * local_poses[k + 1];
                e_loc.info = odom_info;
                e_loc.is_loop = false;
                local_edges.push_back(e_loc);
            }

            // Current loop edge
            if (!anchor_is_prior) {
                NativeSE3Edge e_loop_loc = loop;
                e_loop_loc.i = q_idx - local_start;
                e_loop_loc.j = t_idx - local_start;
                local_edges.push_back(e_loop_loc);
            } else {
                NativeSE3Edge e_prior;
                e_prior.i = 0;
                e_prior.j = M - 1;
                e_prior.T_ij = local_poses[0].inverse() * T_q_target;
                e_prior.info = loop.info;
                e_prior.is_loop = true;
                local_edges.push_back(e_prior);
            }

            // Also include previous loop edges contained within this local sub-graph
            for (size_t prev_l = 0; prev_l < l_idx; ++prev_l) {
                const auto& pl = loop_edges[prev_l];
                if (pl.i <= q_idx && pl.i >= local_start && pl.j >= local_start) {
                    NativeSE3Edge e_other = pl;
                    e_other.i = pl.i - local_start;
                    e_other.j = pl.j - local_start;
                    local_edges.push_back(e_other);
                }
            }

            // Optimize local sub-graph
            auto [opt_loc_poses, loc_err] = optimize(local_poses, local_edges, local_iters, 1e-3);

            // Compute delta transform at query node
            Eigen::Matrix4d old_q_pose = poses[q_idx];
            Eigen::Matrix4d new_q_pose = opt_loc_poses[M - 1];
            Eigen::Matrix4d Delta_T = new_q_pose * old_q_pose.inverse();

            // Apply optimized poses to the sub-graph
            for (int k = 0; k < M; ++k) {
                poses[local_start + k] = opt_loc_poses[k];
            }

            // Propagate correction forward to downstream poses (k > q_idx)
            for (size_t k = q_idx + 1; k < n; ++k) {
                poses[k] = Delta_T * poses[k];
            }
        }

        double final_err = computeError(poses, edges);
        return {poses, {init_err, final_err}};
    }
};

// =============================================================================
// Trajectory Structures & Rigid Horn ATE RMSE
// =============================================================================
struct PoseSample {
    double timestamp = 0.0;
    Eigen::Vector3d pos = Eigen::Vector3d::Zero();
    Eigen::Quaterniond rot = Eigen::Quaterniond::Identity();

    Eigen::Matrix4d toMatrix() const {
        Eigen::Matrix4d T = Eigen::Matrix4d::Identity();
        T.block<3, 3>(0, 0) = rot.toRotationMatrix();
        T.block<3, 1>(0, 3) = pos;
        return T;
    }

    static PoseSample fromMatrix(double t, const Eigen::Matrix4d& T) {
        PoseSample s;
        s.timestamp = t;
        s.pos = T.block<3, 1>(0, 3);
        s.rot = Eigen::Quaterniond(T.block<3, 3>(0, 0));
        s.rot.normalize();
        return s;
    }
};

struct KeyframeData {
    int id = 0;
    double timestamp = 0.0;
    std::string img_path;
    Eigen::Matrix4d pose_body = Eigen::Matrix4d::Identity(); // T_WS
    Eigen::Matrix4d pose_cam = Eigen::Matrix4d::Identity();  // T_WC = T_WS * T_SC
    std::map<int, cv::Point2f> features_2d;
    std::map<int, Eigen::Vector3d> landmarks_3d; // P_W in world frame
};

struct CandidateMatch {
    int query_idx = 0;
    int train_idx = 0;
    double similarity = 0.0;
    double delta_t = 0.0;
};

// Computes Rigid Horn alignment (SE(3) with scale=1.0) and ATE RMSE against ground truth
double computeHornATE(
    const std::vector<PoseSample>& est_traj,
    const std::vector<PoseSample>& gt_traj,
    double max_t_diff = 0.05
) {
    if (est_traj.empty() || gt_traj.empty()) return -1.0;

    std::vector<Eigen::Vector3d> est_matched, gt_matched;
    size_t gt_idx = 0;

    for (const auto& est : est_traj) {
        while (gt_idx + 1 < gt_traj.size() &&
               std::abs(gt_traj[gt_idx + 1].timestamp - est.timestamp) <
               std::abs(gt_traj[gt_idx].timestamp - est.timestamp)) {
            gt_idx++;
        }
        if (std::abs(gt_traj[gt_idx].timestamp - est.timestamp) <= max_t_diff) {
            est_matched.push_back(est.pos);
            gt_matched.push_back(gt_traj[gt_idx].pos);
        }
    }

    size_t N = est_matched.size();
    if (N < 10) return -1.0;

    Eigen::Vector3d mu_est = Eigen::Vector3d::Zero();
    Eigen::Vector3d mu_gt = Eigen::Vector3d::Zero();
    for (size_t i = 0; i < N; ++i) {
        mu_est += est_matched[i];
        mu_gt += gt_matched[i];
    }
    mu_est /= static_cast<double>(N);
    mu_gt /= static_cast<double>(N);

    Eigen::Matrix3d H = Eigen::Matrix3d::Zero();
    for (size_t i = 0; i < N; ++i) {
        H += (est_matched[i] - mu_est) * (gt_matched[i] - mu_gt).transpose();
    }

    Eigen::JacobiSVD<Eigen::Matrix3d> svd(H, Eigen::ComputeFullU | Eigen::ComputeFullV);
    Eigen::Matrix3d V = svd.matrixV();
    Eigen::Matrix3d U = svd.matrixU();
    Eigen::Matrix3d R = V * U.transpose();

    if (R.determinant() < 0) {
        V.col(2) *= -1.0;
        R = V * U.transpose();
    }

    Eigen::Vector3d t = mu_gt - R * mu_est;

    double sq_sum = 0.0;
    for (size_t i = 0; i < N; ++i) {
        Eigen::Vector3d p_aligned = R * est_matched[i] + t;
        sq_sum += (p_aligned - gt_matched[i]).squaredNorm();
    }

    return std::sqrt(sq_sum / static_cast<double>(N));
}

// =============================================================================
// Helper: Parse Extrinsics T_BS from Camera Calibration YAML
// =============================================================================
Eigen::Matrix4d parseExtrinsicsYAML(const std::string& calib_path) {
    Eigen::Matrix4d T_SC = Eigen::Matrix4d::Identity();
    if (calib_path.empty()) return T_SC;

    // 1. Try OpenCV FileStorage
    try {
        cv::FileStorage fs(calib_path, cv::FileStorage::READ);
        if (fs.isOpened()) {
            cv::FileNode tbs = fs["T_BS"];
            if (!tbs.empty()) {
                cv::FileNode data_node = tbs["data"];
                if (!data_node.empty() && data_node.isSeq() && data_node.size() == 16) {
                    for (int r = 0; r < 4; ++r) {
                        for (int c = 0; c < 4; ++c) {
                            T_SC(r, c) = static_cast<double>(data_node[r * 4 + c]);
                        }
                    }
                    std::cout << "[Calib] Parsed T_BS via cv::FileStorage:" << std::endl;
                    std::cout << "        t_SC = [" << T_SC(0, 3) << ", " << T_SC(1, 3) << ", " << T_SC(2, 3) << "]" << std::endl;
                    return T_SC;
                }
            }
        }
    } catch (...) {}

    // 2. Fallback text parser
    std::ifstream f(calib_path);
    if (!f.is_open()) return T_SC;

    std::string line;
    bool in_tbs = false;
    std::vector<double> vals;
    while (std::getline(f, line)) {
        if (line.find("T_BS:") != std::string::npos) {
            in_tbs = true;
            continue;
        }
        if (in_tbs) {
            size_t data_pos = line.find("data: [");
            if (data_pos != std::string::npos) {
                std::string sub = line.substr(data_pos + 7);
                while (true) {
                    std::stringstream ss(sub);
                    std::string num_str;
                    while (std::getline(ss, num_str, ',')) {
                        size_t bracket = num_str.find(']');
                        if (bracket != std::string::npos) num_str = num_str.substr(0, bracket);
                        num_str.erase(std::remove_if(num_str.begin(), num_str.end(), ::isspace), num_str.end());
                        if (!num_str.empty()) {
                            try { vals.push_back(std::stod(num_str)); } catch (...) {}
                        }
                    }
                    if (sub.find(']') != std::string::npos || vals.size() >= 16) break;
                    if (!std::getline(f, sub)) break;
                }
                break;
            }
        }
    }

    if (vals.size() == 16) {
        for (int r = 0; r < 4; ++r) {
            for (int c = 0; c < 4; ++c) {
                T_SC(r, c) = vals[r * 4 + c];
            }
        }
        std::cout << "[Calib] Parsed T_BS via text parser:" << std::endl;
        std::cout << "        t_SC = [" << T_SC(0, 3) << ", " << T_SC(1, 3) << ", " << T_SC(2, 3) << "]" << std::endl;
    } else {
        std::cout << "[Calib] Warning: could not parse T_BS extrinsics; using Identity." << std::endl;
    }
    return T_SC;
}

// Decimal rounding with the same result as Python's round(v, n): printf rounds on the exact binary value.
// PnP RANSAC whose hypotheses are scored with points in FRONT of the query camera only. The pinhole projection u = f*x/z of a point behind the
// camera mirrors back into the image, so plain RANSAC can lock onto a pose flipped by ~180 degrees when the 3D points are nearly planar or
// far; such a pose later fails the cheirality test and the (true) loop is lost. Minimal sets (P3P, up to 4 solutions) are checked against all
// points; a point only counts as an inlier if its depth is > min_z and its normalised reprojection error is below thr_norm.
// obj: 3D points in the train camera frame; xn: normalised (undistorted) image points in the query camera. rvec/tvec map train -> query.
static bool solvePnPRansacFront(const std::vector<cv::Point3f>& obj, const std::vector<cv::Point2f>& xn, double thr_norm, int max_iters,
                                unsigned seed, cv::Mat& rvec, cv::Mat& tvec, std::vector<int>& inliers) {
    const int n = static_cast<int>(obj.size());
    if (n < 6) return false;
    const double min_z = 0.1;
    std::mt19937_64 rng(seed);
    const cv::Mat K = cv::Mat::eye(3, 3, CV_64F);
    auto score = [&](const cv::Mat& r, const cv::Mat& t, std::vector<int>* in) {
        cv::Mat R;
        cv::Rodrigues(r, R);
        int cnt = 0;
        for (int i = 0; i < n; ++i) {
            const double X = obj[i].x, Y = obj[i].y, Z = obj[i].z;
            const double xc = R.at<double>(0, 0) * X + R.at<double>(0, 1) * Y + R.at<double>(0, 2) * Z + t.at<double>(0, 0);
            const double yc = R.at<double>(1, 0) * X + R.at<double>(1, 1) * Y + R.at<double>(1, 2) * Z + t.at<double>(1, 0);
            const double zc = R.at<double>(2, 0) * X + R.at<double>(2, 1) * Y + R.at<double>(2, 2) * Z + t.at<double>(2, 0);
            if (zc <= min_z) continue;
            if (std::hypot(xc / zc - xn[i].x, yc / zc - xn[i].y) < thr_norm) { ++cnt; if (in) in->push_back(i); }
        }
        return cnt;
    };
    int best = 0;
    cv::Mat best_r, best_t;
    int iters = max_iters;
    for (int it = 0; it < iters; ++it) {
        int idx[3];
        for (int k = 0; k < 3; ++k) {
            bool dup;
            do { idx[k] = static_cast<int>(rng() % static_cast<unsigned long long>(n)); dup = false; for (int j = 0; j < k; ++j) dup |= (idx[j] == idx[k]); } while (dup);
        }
        std::vector<cv::Point3f> so{obj[idx[0]], obj[idx[1]], obj[idx[2]]};
        std::vector<cv::Point2f> si{xn[idx[0]], xn[idx[1]], xn[idx[2]]};
        std::vector<cv::Mat> rv, tv;
        int ns = 0;
        try { ns = cv::solveP3P(so, si, K, cv::noArray(), rv, tv, cv::SOLVEPNP_P3P); } catch (...) { ns = 0; }
        for (int k = 0; k < ns; ++k) {
            const int c = score(rv[k], tv[k], nullptr);
            if (c > best) {
                best = c; best_r = rv[k].clone(); best_t = tv[k].clone();
                const double w = std::max(1e-3, static_cast<double>(best) / n);   // adaptive stopping at 99.9 % confidence
                iters = std::min(max_iters, static_cast<int>(std::ceil(std::log(1.0 - 0.999) / std::log(std::max(1e-9, 1.0 - w * w * w)))));
            }
        }
    }
    if (best < 6) return false;
    std::vector<int> in;
    score(best_r, best_t, &in);
    std::vector<cv::Point3f> io; std::vector<cv::Point2f> ii;
    for (int i : in) { io.push_back(obj[i]); ii.push_back(xn[i]); }
    try { cv::solvePnPRefineLM(io, ii, K, cv::noArray(), best_r, best_t); } catch (...) {}
    inliers.clear();
    if (score(best_r, best_t, &inliers) < 6) return false;
    rvec = best_r; tvec = best_t;
    return true;
}

static double roundDecimals(double v, int n) {
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.*f", n, v);
    return std::strtod(buf, nullptr);
}

#ifdef K230_HOST_ONNX
// =============================================================================
// Host stand-in for the KPU engine (x86 evaluation build): same interface and preprocessing as the board script
// (BGR->RGB, 224x224, ImageNet mean/std, L2 norm), run with ONNX Runtime instead of nncase.
// =============================================================================
class EmbeddedKpuVpr {
    eqvio_mapping::VPREngine engine_;

public:
    bool init(const std::string& model_path) {
        // 1 thread: keeps the host build deterministic and comparable to the single-core board
        return engine_.init(model_path, 1);
    }

    // Returns an empty (0x0) matrix on failure, like the KPU path.
    Eigen::MatrixXf computeKeyframeEmbeddings(const std::vector<std::string>& img_paths, k230viz::Dump* viz = nullptr) {
        const size_t N = img_paths.size();
        if (N == 0 || !engine_.isInitialized()) return Eigen::MatrixXf();
        const int dim = engine_.getEmbeddingDim();
        Eigen::MatrixXf emb = Eigen::MatrixXf::Zero(static_cast<Eigen::Index>(N), dim);
        auto t0 = std::chrono::steady_clock::now();
        for (size_t i = 0; i < N; ++i) {
            cv::Mat im = cv::imread(img_paths[i], cv::IMREAD_COLOR);  // same as cv2.imread on the board
            if (im.empty()) continue;  // zero row, as on the board
            std::vector<float> v = engine_.computeEmbedding(im);
            if (static_cast<int>(v.size()) != dim) return Eigen::MatrixXf();
            for (int d = 0; d < dim; ++d) emb(static_cast<Eigen::Index>(i), d) = v[d];
        }
        double dur_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        std::cout << "  [Host VPR] Computed " << N << " embeddings with ONNX Runtime in " << std::fixed << std::setprecision(1)
                  << dur_ms << " ms (" << dur_ms / N << " ms/kf)." << std::endl;
        if (viz && viz->on) viz->kpu_times.assign(N * 3, 0.0f);
        return emb;
    }
};
#else
// =============================================================================
// Embedded Native KPU VPR Engine (Direct Hardware Execution via libpython3.13)
// =============================================================================
class EmbeddedKpuVpr {
private:
    void* py_handle_ = nullptr;
    void (*py_init_)() = nullptr;
    void (*py_finalize_)() = nullptr;
    int (*py_run_)(const char*) = nullptr;
    bool initialized_ = false;

public:
    EmbeddedKpuVpr() = default;
    ~EmbeddedKpuVpr() {
        if (initialized_ && py_finalize_) {
            py_finalize_();
        }
        // libpython is intentionally never dlclose()d: extension modules stay mapped after Py_Finalize.
    }

    bool init(const std::string& kmodel_path) {
        if (kmodel_path.find_first_of("'\\\n") != std::string::npos) {
            std::cerr << "  [KPU] Unsupported character in kmodel path: " << kmodel_path << std::endl;
            return false;
        }
        py_handle_ = dlopen("/usr/lib/libpython3.13.so", RTLD_NOW | RTLD_GLOBAL);
        if (!py_handle_) {
            std::cerr << "  [KPU] Cannot dlopen /usr/lib/libpython3.13.so: " << dlerror() << std::endl;
            return false;
        }

        py_init_ = (void (*)())dlsym(py_handle_, "Py_Initialize");
        py_finalize_ = (void (*)())dlsym(py_handle_, "Py_Finalize");
        py_run_ = (int (*)(const char*))dlsym(py_handle_, "PyRun_SimpleString");

        if (!py_init_ || !py_finalize_ || !py_run_) {
            std::cerr << "  [KPU] Cannot resolve Python runtime functions!" << std::endl;
            return false;
        }

        py_init_();
        initialized_ = true;

        std::string init_script = 
            "import os, sys\n"
            "import numpy as np\n"
            "import cv2\n"
            "try:\n"
            "    import nncaseruntime as nn\n"
            "except ImportError:\n"
            "    import nncase_runtime as nn\n"
            "global_kmodel_path = '" + kmodel_path + "'\n"
            "global_interp = nn.Interpreter()\n"
            "with open(global_kmodel_path, 'rb') as f:\n"
            "    global_interp.load_model(f.read())\n";

        if (py_run_(init_script.c_str()) != 0) {
            std::cerr << "  [KPU] Failed to initialize nncase interpreter with " << kmodel_path << std::endl;
            return false;
        }

        std::cout << "  [KPU Engine] Native K230 KPU runtime initialized with model: " << kmodel_path << std::endl;
        return true;
    }

    // When `viz` is enabled, the embedded script also times every keyframe (preprocessing, KPU, CPU) and the result is
    // copied into viz->kpu_times; the default script is unchanged.
    Eigen::MatrixXf computeKeyframeEmbeddings(const std::vector<std::string>& img_paths, k230viz::Dump* viz = nullptr) {
        // Returns an empty (0x0) matrix on any failure so the caller can abort instead of using zeros.
        size_t N = img_paths.size();
        if (N == 0) return Eigen::MatrixXf();

        std::string list_path = "/tmp/kpu_img_list.txt";
        std::ofstream f_list(list_path);
        for (const auto& p : img_paths) {
            f_list << p << "\n";
        }
        f_list.close();

        const bool timing = viz && viz->on;
        std::string exec_script =
            "mean = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 1, 3)\n"
            "std = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 1, 3)\n"
            "with open('/tmp/kpu_img_list.txt') as f:\n"
            "    paths = [l.strip() for l in f if l.strip()]\n"
            "embeddings = []\n";
        if (timing) exec_script += "import time\ntimes = []\n";
        exec_script += "for p in paths:\n";
        if (timing) exec_script += "    t0 = time.perf_counter(); c0 = time.process_time()\n";
        exec_script +=
            "    im = cv2.imread(p)\n"
            "    if im is None:\n";
        if (timing) exec_script += "        times.extend([0.0, 0.0, 0.0])\n";
        exec_script +=
            "        embeddings.append(np.zeros(256, dtype=np.float32))\n"
            "        continue\n"
            "    rgb = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)\n"
            "    resized = cv2.resize(rgb, (224, 224)).astype(np.float32) / 255.0\n"
            "    norm = (resized - mean) / std\n"
            "    chw = np.transpose(norm, (2, 0, 1))[np.newaxis, ...]\n";
        if (timing) exec_script += "    t1 = time.perf_counter()\n";
        exec_script +=
            "    tensor = nn.RuntimeTensor.from_numpy(chw)\n"
            "    global_interp.set_input_tensor(0, tensor)\n"
            "    global_interp.run()\n"
            "    vec = global_interp.get_output_tensor(0).to_numpy()[0]\n";
        if (timing) exec_script += "    t2 = time.perf_counter(); c1 = time.process_time()\n    times.extend([(t1 - t0) * 1e3, (t2 - t1) * 1e3, (c1 - c0) * 1e3])\n";
        exec_script +=
            "    n = np.linalg.norm(vec)\n"
            "    embeddings.append(vec / (n + 1e-7))\n"
            "arr = np.array(embeddings, dtype=np.float32)\n"
            "with open('/tmp/kpu_emb.bin', 'wb') as f_bin:\n"
            "    f_bin.write(arr.tobytes())\n";
        if (timing) exec_script += "np.array(times, dtype=np.float32).tofile('/tmp/kpu_times.bin')\n";

        auto t0 = std::chrono::steady_clock::now();
        if (py_run_(exec_script.c_str()) != 0) {
            std::cerr << "  [KPU Engine] Error during batch KPU execution!" << std::endl;
            return Eigen::MatrixXf();
        }
        auto t1 = std::chrono::steady_clock::now();
        double dur_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        std::cout << "  [KPU Engine] Computed " << N << " embeddings on KPU hardware in " 
                  << std::fixed << std::setprecision(1) << dur_ms << " ms (" 
                  << dur_ms / N << " ms/kf, " << (1000.0 * N / dur_ms) << " FPS)." << std::endl;

        Eigen::Matrix<float, Eigen::Dynamic, 256, Eigen::RowMajor> row_mat(N, 256);
        std::ifstream f_bin("/tmp/kpu_emb.bin", std::ios::binary);
        const std::streamsize want = static_cast<std::streamsize>(N * 256 * sizeof(float));
        if (!f_bin.read(reinterpret_cast<char*>(row_mat.data()), want) || f_bin.gcount() != want) {
            std::cerr << "  [KPU Engine] Embedding file is missing or truncated!" << std::endl;
            return Eigen::MatrixXf();
        }
        if (timing) {
            viz->kpu_times.assign(N * 3, 0.0f);
            std::ifstream f_t("/tmp/kpu_times.bin", std::ios::binary);
            f_t.read(reinterpret_cast<char*>(viz->kpu_times.data()), static_cast<std::streamsize>(N * 3 * sizeof(float)));
        }
        return row_mat;
    }
};
#endif  // K230_HOST_ONNX

// Per-candidate instrumentation: laps the ORB / match / association / PnP phases and, when it leaves scope on ANY path of
// the loop body, records the outcome, the ratio-test matches (with their 3D point and inlier flag) and a memory sample.
// Declare it after the vectors it references so it is destroyed first. Disabled, every call is a single branch.
struct CandScope {
    k230viz::Dump& d;
    k230viz::CandTiming c;
    const bool on;
    double w0 = 0, last = 0;
    const std::vector<cv::DMatch>& good;
    const std::vector<cv::Point3f>& obj;
    const std::vector<int>& corr_match;
    const std::vector<signed char>& corr_src;
    const std::vector<int>& inliers;
    const std::vector<cv::KeyPoint>* kq = nullptr;
    const std::vector<cv::KeyPoint>* kt = nullptr;

    CandScope(k230viz::Dump& dump, int q, int t, const std::vector<cv::DMatch>& g, const std::vector<cv::Point3f>& o,
              const std::vector<int>& cm, const std::vector<signed char>& cs, const std::vector<int>& inl)
        : d(dump), on(dump.on), good(g), obj(o), corr_match(cm), corr_src(cs), inliers(inl) {
        if (!on) return;
        c.q = q;
        c.t = t;
        w0 = last = c.t_start_ms = k230viz::now_ms();
    }
    double lap() { double n = k230viz::now_ms(); double e = n - last; last = n; return e; }
    void after_orb() { if (on) c.orb_ms = lap(); }
    void after_match() { if (on) c.match_ms = lap(); }
    void after_assoc() { if (on) c.assoc_ms = lap(); }
    void after_pnp() { if (on) c.pnp_ms = lap(); }
    void outcome(int o) { c.outcome = o; }

    ~CandScope() {
        if (!on) return;
        c.total_ms = k230viz::now_ms() - w0;
        c.n_good = static_cast<int>(good.size());
        c.n_corr = static_cast<int>(obj.size());
        c.n_inl = static_cast<int>(inliers.size());
        if (kq && kt) {
            std::vector<char> inl(obj.size(), 0);
            for (int i : inliers) if (i >= 0 && i < static_cast<int>(obj.size())) inl[i] = 1;
            std::vector<int> corr_of(good.size(), -1);
            for (size_t k = 0; k < corr_match.size(); ++k) corr_of[corr_match[k]] = static_cast<int>(k);
            for (size_t mi = 0; mi < good.size(); ++mi) {
                const cv::Point2f pq = (*kq)[good[mi].queryIdx].pt, pt = (*kt)[good[mi].trainIdx].pt;
                const int k = corr_of[mi];
                k230viz::Corr r{c.q, c.t, pq.x, pq.y, pt.x, pt.y, 0.f, 0.f, 0.f, -1, 0, 0};
                if (k >= 0) {
                    r.X = obj[k].x; r.Y = obj[k].y; r.Z = obj[k].z;
                    r.src = corr_src[k]; r.inlier = inl[k]; r.has3d = 1;
                }
                d.corrs.push_back(r);
            }
        }
        d.cands.push_back(c);
        const k230viz::Mem m = k230viz::read_mem();
        d.proc.push_back({k230viz::now_ms(), k230viz::cpu_ms(), m.rss_kb, m.hwm_kb, "candidate"});
    }
};

// Self-check for the pose-graph solver: a drifting ring of 24 nodes (15 deg yaw and ~0.8 m per step) closed by one
// exact loop edge. With exact Jacobians the optimizer must recover the ring; the old "-I" Jacobian cannot.
static int runPgoSelfTest() {
    const int N = 24;
    std::vector<Eigen::Matrix4d> truth(N), odom(N);
    for (int k = 0; k < N; ++k) {
        double a = 2.0 * M_PI * k / N;
        truth[k] = se3_math::expSE3((Eigen::Matrix<double, 6, 1>() << 0, 0, 0, 0, 0, 0).finished());
        truth[k].block<3, 3>(0, 0) = se3_math::expSO3(Eigen::Vector3d(0, 0, a));
        truth[k].block<3, 1>(0, 3) = Eigen::Vector3d(3.0 * std::cos(a), 3.0 * std::sin(a), 0.0);
    }
    odom[0] = truth[0];
    for (int k = 1; k < N; ++k) {
        Eigen::Matrix4d rel = truth[k - 1].inverse() * truth[k];
        Eigen::Matrix<double, 6, 1> bias; bias << 0.03, 0.0, 0.0, 0.0, 0.0, 0.02; // forward and yaw drift per step
        odom[k] = odom[k - 1] * rel * se3_math::expSE3(bias);
    }
    Eigen::Matrix<double, 6, 6> info = Eigen::Matrix<double, 6, 6>::Identity() * 1e4;
    std::vector<NativeSE3Edge> edges;
    for (int k = 0; k + 1 < N; ++k) {
        NativeSE3Edge e; e.i = k; e.j = k + 1; e.T_ij = odom[k].inverse() * odom[k + 1]; e.info = info; edges.push_back(e);
    }
    NativeSE3Edge loop; loop.i = N - 1; loop.j = 0; loop.T_ij = truth[N - 1].inverse() * truth[0]; loop.info = info; loop.is_loop = true;
    edges.push_back(loop);
    auto res = NativeSE3PoseGraphOptimizer::optimize(odom, edges, 200);
    // First-order optimality: the numerical gradient of the total error w.r.t. every node (right perturbation) must vanish.
    double max_grad = 0.0;
    const double h = 1e-6;
    for (int k = 1; k < N; ++k) {
        for (int d = 0; d < 6; ++d) {
            Eigen::Matrix<double, 6, 1> xi = Eigen::Matrix<double, 6, 1>::Zero();
            xi(d) = h;
            auto plus = res.first, minus = res.first;
            plus[k] = res.first[k] * se3_math::expSE3(xi);
            minus[k] = res.first[k] * se3_math::expSE3(-xi);
            double g = (NativeSE3PoseGraphOptimizer::computeError(plus, edges) - NativeSE3PoseGraphOptimizer::computeError(minus, edges)) / (2.0 * h);
            max_grad = std::max(max_grad, std::abs(g));
        }
    }
    std::cout << "[SelfTest] PGO ring: graph error " << res.second.first << " -> " << res.second.second
              << ", max |dE/dx| at solution = " << max_grad << std::endl;
    bool ok = res.second.second < 0.5 * res.second.first && max_grad < 1.0; // old "-I" Jacobian: ~25
    std::cout << (ok ? "[SelfTest] PASS" : "[SelfTest] FAIL") << std::endl;
    return ok ? 0 : 1;
}

// Robust kernels on a synthetic ring with drifting odometry, three consistent loops and three outlier loops (all with the
// over-confident information the PnP stage produces). Every robust kernel must clearly beat the quadratic loss.
static int runRobustSelfTest() {
    const int N = 40;
    std::vector<Eigen::Matrix4d> truth(N), odom(N);
    for (int k = 0; k < N; ++k) {
        double a = 2.0 * M_PI * k / N;
        truth[k] = Eigen::Matrix4d::Identity();
        truth[k].block<3, 3>(0, 0) = se3_math::expSO3(Eigen::Vector3d(0, 0, a));
        truth[k].block<3, 1>(0, 3) = Eigen::Vector3d(3.0 * std::cos(a), 3.0 * std::sin(a), 0.0);
    }
    odom[0] = truth[0];
    for (int k = 1; k < N; ++k) {
        Eigen::Matrix<double, 6, 1> bias; bias << 0.02, 0.0, 0.0, 0.0, 0.0, 0.01;
        odom[k] = odom[k - 1] * (truth[k - 1].inverse() * truth[k]) * se3_math::expSE3(bias);
    }
    Eigen::Matrix<double, 6, 6> odom_info = Eigen::Matrix<double, 6, 6>::Identity() * 1e3;
    Eigen::Matrix<double, 6, 6> loop_info = Eigen::Matrix<double, 6, 6>::Identity() * 1e4;
    std::vector<NativeSE3Edge> edges;
    for (int k = 0; k + 1 < N; ++k) {
        NativeSE3Edge e; e.i = k; e.j = k + 1; e.T_ij = odom[k].inverse() * odom[k + 1]; e.info = odom_info; edges.push_back(e);
    }
    auto add_loop = [&](int i, int j, double offset) {
        NativeSE3Edge e; e.i = i; e.j = j; e.is_loop = true; e.info = loop_info;
        e.T_ij = truth[i].inverse() * truth[j];
        if (offset != 0.0) e.T_ij = e.T_ij * se3_math::expSE3((Eigen::Matrix<double, 6, 1>() << offset, -0.7 * offset, 0.3 * offset, 0.0, 0.0, 0.2).finished());
        edges.push_back(e);
    };
    add_loop(N - 1, 0, 0.0); add_loop(N - 2, 1, 0.0); add_loop(N - 3, 2, 0.0);   // consistent
    add_loop(30, 5, 1.5); add_loop(25, 8, -1.2); add_loop(33, 12, 2.0);           // outliers
    auto rmse = [&](const std::vector<Eigen::Matrix4d>& P) {
        double s = 0.0;
        for (int k = 0; k < N; ++k) s += (P[k].block<3, 1>(0, 3) - truth[k].block<3, 1>(0, 3)).squaredNorm();
        return std::sqrt(s / N);
    };
    struct Case { const char* name; int kernel; };
    const Case cases[] = {{"huber", 0}, {"cauchy", 1}, {"dcs", 2}, {"gnc-gm", 3}, {"switchable", 4}, {"max-mixture", 5}};
    const double scales[] = {1.0, 4.0, 16.0, 64.0, 256.0, 1024.0, 4096.0};
    NativeSE3PoseGraphOptimizer::kernel = 0;
    NativeSE3PoseGraphOptimizer::kernel_c2 = 1e12;  // quadratic
    const double e_quad = rmse(NativeSE3PoseGraphOptimizer::optimize(odom, edges, 100).first);
    std::cout << "[SelfTest] robust kernels on ring: odometry-only RMSE " << rmse(odom) << " m, quadratic " << e_quad << " m" << std::endl;
    bool ok = true;
    for (const Case& c : cases) {
        double best = 1e9;
        std::cout << "           " << c.name << ":";
        for (double c2 : scales) {
            NativeSE3PoseGraphOptimizer::kernel = c.kernel;
            NativeSE3PoseGraphOptimizer::kernel_c2 = c2;
            auto res = (c.kernel == 3) ? NativeSE3PoseGraphOptimizer::optimizeGNC(odom, edges, 100)
                                       : NativeSE3PoseGraphOptimizer::optimize(odom, edges, 100);
            const double e = rmse(res.first);
            best = std::min(best, e);
            std::cout << " " << c2 << "->" << std::fixed << std::setprecision(3) << e;
        }
        std::cout << "  (best " << best << ")" << std::defaultfloat << std::endl;
        if (c.kernel >= 1) ok = ok && (best < 0.6 * e_quad);  // a correct robust kernel beats the quadratic loss at some scale
    }
    NativeSE3PoseGraphOptimizer::kernel = 0;
    NativeSE3PoseGraphOptimizer::kernel_c2 = 1.0;
    std::cout << (ok ? "[SelfTest] robust PASS" : "[SelfTest] robust FAIL") << std::endl;
    return ok ? 0 : 1;
}

// Two nearest neighbours under the Hamming distance, same result as cv::BFMatcher(NORM_HAMMING).knnMatch(q, t, k=2):
// exhaustive search, ties keep the lower train index (strict '<', as cv::batchDistance). OpenCV on the K230 counts bits in
// software (~0.85 s per 2000x2000 match); __builtin_popcountll becomes one Zbb `cpop` with -march=rv64gc_zbb.
// ponytail: O(nq*nt) like BFMatcher; an index (LSH) would change the matches.
static std::vector<std::vector<cv::DMatch>> hammingKnn2(const cv::Mat& q, const cv::Mat& t) {
    CV_Assert(q.type() == CV_8U && t.type() == CV_8U && q.cols == t.cols && q.cols % 8 == 0);
    const int words = q.cols / 8;
    std::vector<uint64_t> tw(static_cast<size_t>(t.rows) * words), qw(words);
    for (int j = 0; j < t.rows; ++j) std::memcpy(&tw[static_cast<size_t>(j) * words], t.ptr(j), q.cols);
    std::vector<std::vector<cv::DMatch>> out(q.rows);
    for (int i = 0; i < q.rows; ++i) {
        std::memcpy(qw.data(), q.ptr(i), q.cols);
        int d0 = INT_MAX, d1 = INT_MAX, j0 = -1, j1 = -1;
        for (int j = 0; j < t.rows; ++j) {
            const uint64_t* b = &tw[static_cast<size_t>(j) * words];
            int d = 0;
            if (words == 4)   // ORB (32 bytes): unrolled, ~2x fewer instructions per pair on the C908
                d = __builtin_popcountll(qw[0] ^ b[0]) + __builtin_popcountll(qw[1] ^ b[1]) +
                    __builtin_popcountll(qw[2] ^ b[2]) + __builtin_popcountll(qw[3] ^ b[3]);
            else
                for (int w = 0; w < words; ++w) d += __builtin_popcountll(qw[w] ^ b[w]);
            if (d < d1) {
                if (d < d0) { d1 = d0; j1 = j0; d0 = d; j0 = j; }
                else { d1 = d; j1 = j; }
            }
        }
        if (j0 >= 0) out[i].emplace_back(i, j0, 0, static_cast<float>(d0));
        if (j1 >= 0) out[i].emplace_back(i, j1, 0, static_cast<float>(d1));
    }
    return out;
}

static int runKnnSelfTest() {
    cv::RNG rng(7);
    auto bfm = cv::BFMatcher::create(cv::NORM_HAMMING);
    bool ok = true;
    for (int it = 0; it < 4 && ok; ++it) {
        const int cols = it == 1 ? 64 : 32;   // 32 = ORB (unrolled path), 64 = generic path
        cv::Mat q(300 + it, cols, CV_8U), t(it == 3 ? 1 : 500, cols, CV_8U);
        rng.fill(q, cv::RNG::UNIFORM, 0, 256);
        rng.fill(t, cv::RNG::UNIFORM, 0, 256);
        if (it == 2) { t.row(7).copyTo(t.row(3)); t.row(7).copyTo(t.row(11)); }   // duplicate rows: tie order
        std::vector<std::vector<cv::DMatch>> ref;
        bfm->knnMatch(q, t, ref, 2);
        const auto got = hammingKnn2(q, t);
        for (int i = 0; i < q.rows && ok; ++i) {
            ok = ref[i].size() == got[i].size();
            for (size_t k = 0; ok && k < got[i].size(); ++k)
                ok = ref[i][k].trainIdx == got[i][k].trainIdx && ref[i][k].distance == got[i][k].distance;
        }
    }
    std::cout << (ok ? "[SelfTest] knn PASS" : "[SelfTest] knn FAIL") << std::endl;
    return ok ? 0 : 1;
}

// =============================================================================
// Main Loop Closer & Verifier Implementation
// =============================================================================
int main(int argc, char** argv) {
    if (argc > 1 && std::string(argv[1]) == "--selftest") return runPgoSelfTest() | runRobustSelfTest() | runKnnSelfTest();
    const double run_wall0 = k230viz::now_ms();  // also fixes the origin of now_ms()
    const double run_epoch0 = k230viz::epoch_ms();
    const double run_cpu0 = k230viz::cpu_ms();
    std::cout << "================================================================================" << std::endl;
    std::cout << "       CANRYTE K230 EMBEDDED CLOSED-LOOP PIPELINE (PNP + SE3 PGO + ATE)        " << std::endl;
    std::cout << "================================================================================" << std::endl;

    std::string raw_dir = "/tmp/eqvio_raw";
    std::string dataset_dir = "/root/dataset/EuRoC-MAV-188/MH_01_easy_188x120";
    std::string calib_path = "";
    std::string candidates_json = "";
    std::string kmodel_path = "";
    std::string candidates_csv = "";
    std::string assoc_mode = "tri"; // "tri": triangulated local map + projected VIO landmarks; "trionly": triangulated only; "proj": projected VIO landmarks only; "legacy": pooled 2D feature matching
    double assoc_px = 2.5;
    double gate_chi2 = 16.8;   // Mahalanobis gate of a loop against the odometry prediction (chi2, 6 dof, 99%)
    double max_rot_gate_deg = 30.0; // Kinematic heading rotation gate against odometry prediction (deg)
    bool use_prior_gating = true;   // When false (--no-prior-gating), bypasses both Mahalanobis and heading gates
    double info_scale = 1.0 / 15.0; // PnP reprojection information is scaled by this (effective pixel noise ~3.9 px)
    double drift_t_rate = 0.04;     // odometry drift model: translation std [m / sqrt(s)]
    double drift_r_rate = 0.007;    // odometry drift model: rotation std [rad / sqrt(s)]
    int robust_kernel = 1; double robust_c2 = 4.0; // loop-edge robust kernel: 0 Huber, 1 Cauchy
    int loop_iso = 0; double loop_sig_t = 0.1, loop_sig_r = 0.04; // PGO loop weight: isotropic (1) or PnP-Jacobian information (0)
    // GT-free safety layers (C1). gate_mode 0 keeps the legacy sqrt(dt) drift model; every layer below is off by default.
    int gate_mode = 0;              // --gate-mode 1: L2, odometry drift covariance grows with travelled path length
    double drift_rho_t = 0.025;     // L2: translation drift std per metre of path [m/m]
    double drift_rho_r = 0.0007;    // L2: rotation drift std per metre of path [rad/m]
    double drift_floor_t = 0.06;    // L2: translation floor [m]
    double drift_floor_r = 0.012;   // L2: rotation floor [rad]
    bool cal_on = false;            // --cal A B OFF: L1, PnP std sigma_m = exp(A+OFF) * sigma_J^B (sigma_J: Jacobian-implied 3D rms)
    double cal_a = 0.0, cal_b = 1.0, cal_off = 0.0;
    double cal_rot = 1.0;           // --cal-rot R: extra std inflation of the PnP rotation block (PnP attitude is often no better than the VIO's)
    bool cal_pgo = false;           // --cal-pgo: use the calibrated covariance as the PGO loop weight
    double kappa = 0.0;             // --kappa K (L3): accept only if tr(cov_meas_t) <= K * tr(cov_drift_t); 0 = off
    double min_eig = 0.0;           // --min-eig E (L1): reject if the smallest eigenvalue of the PnP information < E; 0 = off
    // Stress test: corrupt a seeded fraction of the real PnP measurements with a pose offset (same outliers for every variant)
    double inject_p = 0.0; unsigned inject_seed = 0;
    double inject_t_lo = 0.0, inject_t_hi = 0.0, inject_r_lo = 0.0, inject_r_hi = 0.0;  // metres, degrees
    unsigned inject_block = 1;      // --inject-block B: loops whose (query/B, train/B) agree share ONE corruption (coherent, aliasing-like outliers)
    int pnp_front = 0;              // --pnp-front: cheirality-aware PnP RANSAC for every pair (1); --pnp-front-fallback: only when the standard RANSAC fails or fails cheirality (2)
    double cheir_frac = 0.85;       // --cheir-frac F: PnP inliers must have positive depth (>0.1 m) in the query camera for at least this fraction (0 disables)
    int min_inliers = 10;           // --min-inliers N: minimum PnP inliers for a loop (default 10)
    bool log_cheirality = false;    // --log-cheirality (diagnosis): solutions that fail the cheirality check are still logged in pnp_diag.csv (accepted=0) before being dropped
    std::string oracle_loops_csv;   // --oracle-loops FILE (diagnosis only, needs GT): q,t,tx,ty,tz,qw,qx,qy,qz,sig_t,sig_r loops added to the graph without any verification
    bool oracle_only = false;       // --oracle-only: drop the PnP-verified loops, keep only the oracle ones (ceiling of what loop closure can reach)
    std::string meas_override_csv;  // --meas-override FILE (diagnosis only): q,t,tx,ty,tz,qw,qx,qy,qz replaces the body-frame PnP pose of that pair
    std::set<std::pair<int, int>> diag_drop;  // --diag-drop q:t,q:t (diagnosis only): remove these loops before the pose graph
    int causal_per_query = 0;       // --causal N: online mode; keep the N most similar candidates per query, no global budget, incremental PGO
    int online_latency_kf = 0;
    int causal_stride = 1;
    int orb_features = 2000;        // --orb-features N: ORB keypoints per image for loop verification
    bool live_mode = false;         // --live: follow the EqVIO CSVs while they are written; one keyframe at a time (implies --causal 1)
    std::string live_done;          // --live-done FILE: EqVIO has finished once this file exists
    double live_idle_s = 15.0;      // --live-idle S: stop after S seconds without new odometry
    bool live_drop = true;          // --live-no-drop: verify every keyframe even when a backlog exists          // --causal-stride S: after a query is verified, skip the next S-1 queries (bounds the PnP rate)      // --online-latency K: a PGO solve triggered at keyframe q is applied from keyframe q+K on
    int cand_cap = 100;             // --cand-cap N: global candidate budget handed to geometric verification (default 100)
    int cand_nms = 0;               // --cand-nms B: before the 100-candidate budget, keep one candidate per (query/B, train/B) block pair (0 = off)
    int decorr_window = 0;          // --decorr W: loops within W keyframes of each other (query and train) share errors: weight each by 1/neighbours
    unsigned ransac_seed = 0;       // --ransac-seed S: shuffle the 2D-3D correspondences before PnP RANSAC (0 = original order)
    double mm_alpha_arg = 1000.0;   // --mm-alpha A: null-hypothesis covariance inflation of the Max-Mixture kernel (--kernel 5)
    double pcm_chi2 = 0.0;          // --pcm CHI2 (L4): keep the largest set of mutually consistent loops (pairwise cycle chi2 <= CHI2); 0 = off
    double sup_loop_chi2 = 0.0;     // --sup LOOP WIN (L5): after PGO, drop the worst loop and re-solve while a loop edge chi2 > LOOP ...
    double sup_win_chi2 = 0.0;      // ... or the odometry deformation over any 10-edge window exceeds WIN (mean chi2 per DoF); 0 = test off
    bool use_safepgo = true;  // ground-truth safeguard (evaluation only): restore raw odometry when the corrected ATE is worse
    std::string viz_dir;          // --viz-dump DIR: write timing, memory, matches, keypoints, similarity, PGO history for the viewer
    int kpu_irq = 85;             // --kpu-irq N: Linux IRQ number (row key in /proc/interrupts) that counts KPU activity (K230: 85)
    int cluster_pick = 1; // which loop survives per cluster: 0 = largest information trace, 1 = smallest chi2 vs odometry
    int cluster_kf = 4;             // keep one loop per (query/cluster, train/cluster) pair; 1 disables
    double odom_sig_t = 0.03, odom_sig_r = 0.01; // PGO odometry edge std (translation m, rotation rad)
    double tri_parallax_deg = 2.5; // min triangulation angle
    double tri_max_offset = 1.0; // companion frames are searched within +-this many seconds of the keyframe (2 s helped an x86 replay but not the K230: see the plan)
    double tri_baseline = 0.5;  // min camera baseline (m) to the companion frame used for triangulation
    double lm_window = 2.0; // seconds of VIO landmarks pooled around each keyframe (world points are static)
    std::string gt_csv = "";
    std::string out_dir = "/tmp/closed_loop_out";
    std::string camera_model = "pinhole";
    double fx = 114.6635, fy = 114.3240, cx = 91.80375, cy = 62.09375;
    double k1 = -0.28340811, k2 = 0.07395907, p1 = 0.00019359, p2 = 1.76187114e-05;
    std::string pgo_mode = "full";
    int pgo_window = 60;
    int pgo_iters = 40;
    double kf_interval = 0.70; // matches scripts/k230_vpr_candidates.py pacing
    double min_loop_dt = 20.0;
    double sim_thresh = 0.75;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--raw-dir" && i + 1 < argc) raw_dir = argv[++i];
        else if (arg == "--dataset-dir" && i + 1 < argc) dataset_dir = argv[++i];
        else if (arg == "--calib" && i + 1 < argc) calib_path = argv[++i];
        else if (arg == "--candidates-json" && i + 1 < argc) candidates_json = argv[++i];
        else if (arg == "--kmodel" && i + 1 < argc) kmodel_path = argv[++i];
        else if (arg == "--candidates-csv" && i + 1 < argc) candidates_csv = argv[++i];
        else if (arg == "--assoc" && i + 1 < argc) assoc_mode = argv[++i];
        else if (arg == "--assoc-px" && i + 1 < argc) assoc_px = std::stod(argv[++i]);
        else if (arg == "--lm-window" && i + 1 < argc) lm_window = std::stod(argv[++i]);
        else if (arg == "--tri-baseline" && i + 1 < argc) tri_baseline = std::stod(argv[++i]);
        else if (arg == "--tri-max-offset" && i + 1 < argc) tri_max_offset = std::stod(argv[++i]);
        else if (arg == "--tri-parallax" && i + 1 < argc) tri_parallax_deg = std::stod(argv[++i]);
        else if (arg == "--gate-chi2" && i + 1 < argc) gate_chi2 = std::stod(argv[++i]);
        else if (arg == "--info-scale" && i + 1 < argc) info_scale = std::stod(argv[++i]);
        else if (arg == "--drift-t" && i + 1 < argc) drift_t_rate = std::stod(argv[++i]);
        else if (arg == "--drift-r" && i + 1 < argc) drift_r_rate = std::stod(argv[++i]);
        else if (arg == "--odom-sig-t" && i + 1 < argc) odom_sig_t = std::stod(argv[++i]);
        else if (arg == "--odom-sig-r" && i + 1 < argc) odom_sig_r = std::stod(argv[++i]);
        else if (arg == "--cluster" && i + 1 < argc) cluster_kf = std::stoi(argv[++i]);
        else if (arg == "--cluster-pick" && i + 1 < argc) cluster_pick = std::stoi(argv[++i]);
        else if (arg == "--no-safepgo") use_safepgo = false;
        else if (arg == "--gate-mode" && i + 1 < argc) gate_mode = std::stoi(argv[++i]);
        else if (arg == "--drift-rho-t" && i + 1 < argc) drift_rho_t = std::stod(argv[++i]);
        else if (arg == "--drift-rho-r" && i + 1 < argc) drift_rho_r = std::stod(argv[++i]);
        else if (arg == "--drift-floor-t" && i + 1 < argc) drift_floor_t = std::stod(argv[++i]);
        else if (arg == "--drift-floor-r" && i + 1 < argc) drift_floor_r = std::stod(argv[++i]);
        else if (arg == "--cal" && i + 3 < argc) { cal_on = true; cal_a = std::stod(argv[++i]); cal_b = std::stod(argv[++i]); cal_off = std::stod(argv[++i]); }
        else if (arg == "--cal-pgo") cal_pgo = true;
        else if (arg == "--cal-rot" && i + 1 < argc) cal_rot = std::stod(argv[++i]);
        else if (arg == "--kappa" && i + 1 < argc) kappa = std::stod(argv[++i]);
        else if (arg == "--pcm" && i + 1 < argc) pcm_chi2 = std::stod(argv[++i]);
        else if (arg == "--mm-alpha" && i + 1 < argc) mm_alpha_arg = std::stod(argv[++i]);
        else if (arg == "--inject-block" && i + 1 < argc) inject_block = std::max(1u, static_cast<unsigned>(std::stoul(argv[++i])));
        else if (arg == "--meas-override" && i + 1 < argc) meas_override_csv = argv[++i];
        else if (arg == "--pnp-front") pnp_front = 1;
        else if (arg == "--pnp-front-fallback") pnp_front = 2;
        else if (arg == "--cheir-frac" && i + 1 < argc) cheir_frac = std::stod(argv[++i]);
        else if (arg == "--min-inliers" && i + 1 < argc) min_inliers = std::stoi(argv[++i]);
        else if (arg == "--log-cheirality") log_cheirality = true;
        else if (arg == "--oracle-loops" && i + 1 < argc) oracle_loops_csv = argv[++i];
        else if (arg == "--oracle-only") oracle_only = true;
        else if (arg == "--diag-drop" && i + 1 < argc) {
            std::stringstream ss(argv[++i]);
            std::string tok;
            while (std::getline(ss, tok, ',')) {
                const auto c = tok.find(':');
                if (c != std::string::npos) diag_drop.insert({std::stoi(tok.substr(0, c)), std::stoi(tok.substr(c + 1))});
            }
        }
        else if (arg == "--cand-cap" && i + 1 < argc) cand_cap = std::stoi(argv[++i]);
        else if (arg == "--causal" && i + 1 < argc) causal_per_query = std::stoi(argv[++i]);
        else if (arg == "--online-latency" && i + 1 < argc) online_latency_kf = std::stoi(argv[++i]);
        else if (arg == "--live") live_mode = true;
        else if (arg == "--orb-features" && i + 1 < argc) orb_features = std::stoi(argv[++i]);
        else if (arg == "--live-done" && i + 1 < argc) live_done = argv[++i];
        else if (arg == "--live-idle" && i + 1 < argc) live_idle_s = std::stod(argv[++i]);
        else if (arg == "--live-no-drop") live_drop = false;
        else if (arg == "--causal-stride" && i + 1 < argc) causal_stride = std::max(1, std::stoi(argv[++i]));
        else if (arg == "--cand-nms" && i + 1 < argc) cand_nms = std::stoi(argv[++i]);
        else if (arg == "--decorr" && i + 1 < argc) decorr_window = std::stoi(argv[++i]);
        else if (arg == "--ransac-seed" && i + 1 < argc) ransac_seed = static_cast<unsigned>(std::stoul(argv[++i]));
        else if (arg == "--inject" && i + 6 < argc) {
            inject_p = std::stod(argv[++i]); inject_seed = static_cast<unsigned>(std::stoul(argv[++i]));
            inject_t_lo = std::stod(argv[++i]); inject_t_hi = std::stod(argv[++i]);
            inject_r_lo = std::stod(argv[++i]); inject_r_hi = std::stod(argv[++i]);
        }
        else if (arg == "--sup" && i + 2 < argc) { sup_loop_chi2 = std::stod(argv[++i]); sup_win_chi2 = std::stod(argv[++i]); }
        else if (arg == "--min-eig" && i + 1 < argc) min_eig = std::stod(argv[++i]);
        else if (arg == "--no-prior-gating") use_prior_gating = false;
        else if (arg == "--gate-rot" && i + 1 < argc) max_rot_gate_deg = std::stod(argv[++i]);
        else if (arg == "--viz-dump" && i + 1 < argc) viz_dir = argv[++i];
        else if (arg == "--kpu-irq" && i + 1 < argc) kpu_irq = std::stoi(argv[++i]);
        else if (arg == "--loop-iso" && i + 1 < argc) loop_iso = std::stoi(argv[++i]);
        else if (arg == "--loop-sig-t" && i + 1 < argc) loop_sig_t = std::stod(argv[++i]);
        else if (arg == "--loop-sig-r" && i + 1 < argc) loop_sig_r = std::stod(argv[++i]);
        else if (arg == "--kernel" && i + 1 < argc) robust_kernel = std::stoi(argv[++i]);
        else if (arg == "--kernel-c2" && i + 1 < argc) robust_c2 = std::stod(argv[++i]);
        else if (arg == "--gt" && i + 1 < argc) gt_csv = argv[++i];
        else if (arg == "--out-dir" && i + 1 < argc) out_dir = argv[++i];
        else if (arg == "--camera-model" && i + 1 < argc) camera_model = argv[++i];
        else if (arg == "--fx" && i + 1 < argc) fx = std::stod(argv[++i]);
        else if (arg == "--fy" && i + 1 < argc) fy = std::stod(argv[++i]);
        else if (arg == "--cx" && i + 1 < argc) cx = std::stod(argv[++i]);
        else if (arg == "--cy" && i + 1 < argc) cy = std::stod(argv[++i]);
        else if (arg == "--k1" && i + 1 < argc) k1 = std::stod(argv[++i]);
        else if (arg == "--k2" && i + 1 < argc) k2 = std::stod(argv[++i]);
        else if (arg == "--p1" && i + 1 < argc) p1 = std::stod(argv[++i]);
        else if (arg == "--p2" && i + 1 < argc) p2 = std::stod(argv[++i]);
        else if (arg == "--pgo-mode" && i + 1 < argc) pgo_mode = argv[++i];
        else if (arg == "--pgo-window" && i + 1 < argc) pgo_window = std::stoi(argv[++i]);
        else if (arg == "--pgo-iters" && i + 1 < argc) pgo_iters = std::stoi(argv[++i]);
        else if (arg == "--kf-interval" && i + 1 < argc) kf_interval = std::stod(argv[++i]);
        else if (arg == "--min-loop-dt" && i + 1 < argc) min_loop_dt = std::stod(argv[++i]);
        else if (arg == "--sim-thresh" && i + 1 < argc) sim_thresh = std::stod(argv[++i]);
    }

    std::cout << "[Config] Raw Directory     : " << raw_dir << std::endl;
    std::cout << "[Config] Dataset Directory : " << dataset_dir << std::endl;
    std::cout << "[Config] Calib YAML        : " << (calib_path.empty() ? "(none)" : calib_path) << std::endl;
    std::cout << "[Config] KPU Model         : " << (kmodel_path.empty() ? "(none)" : kmodel_path) << std::endl;
    std::cout << "[Config] Candidates JSON   : " << (candidates_json.empty() ? "(direct KPU)" : candidates_json) << std::endl;
    std::cout << "[Config] Ground Truth CSV  : " << (gt_csv.empty() ? "(none)" : gt_csv) << std::endl;
    std::cout << "[Config] Output Directory  : " << out_dir << std::endl;
    std::cout << "[Config] Camera Model      : " << camera_model << " (fx=" << fx << ", fy=" << fy << ")" << std::endl;
    std::cout << "[Config] PGO Mode          : " << pgo_mode << " (window=" << pgo_window << ", iters=" << pgo_iters << ")" << std::endl;

    k230viz::Dump viz;
    if (!viz_dir.empty()) {
        viz.on = true;
        viz.dir = viz_dir;
        viz.kpu_irq = kpu_irq;
        if (system(("mkdir -p " + viz_dir).c_str()) != 0) { std::cerr << "[Error] cannot create " << viz_dir << std::endl; return 1; }
    }
    auto st_load = viz.begin("load_inputs");

    // 0. Parse Camera Extrinsics T_SC
    Eigen::Matrix4d T_SC = parseExtrinsicsYAML(calib_path);

    // 1. Parse IMU / Body Poses from IMUState.csv (T_WS)
    std::string odom_path = raw_dir + "/IMUState.csv";
    if (live_mode) {
        if (causal_per_query <= 0) causal_per_query = 1;
        std::cout << "[Live] waiting for " << odom_path << std::endl;
        while (!std::filesystem::exists(odom_path)) std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
    std::ifstream f_odom(odom_path);
    bool is_imu = true;

    if (!f_odom.is_open()) {
        std::cout << "[Step 1] IMUState.csv not found at " << odom_path << "; falling back to camera.csv..." << std::endl;
        odom_path = raw_dir + "/camera.csv";
        f_odom.open(odom_path);
        is_imu = false;
        if (!f_odom.is_open()) {
            std::cerr << "[Error] Cannot open odometry file in " << raw_dir << std::endl;
            return 1;
        }
    }

    std::vector<PoseSample> full_raw_traj; // Body poses T_WS
    std::string line;
    if (!live_mode) std::getline(f_odom, line); // header (live mode: the CSVs are followed by LiveTail below)

    while (!live_mode && std::getline(f_odom, line)) {
        if (line.empty()) continue;
        std::stringstream ss(line);
        std::string val;
        std::vector<double> cols;
        while (std::getline(ss, val, ',')) {
            try { cols.push_back(std::stod(val)); } catch (...) {}
        }
        if (cols.size() >= 8 && cols[0] > 0.0) {
            PoseSample p;
            p.timestamp = cols[0];
            p.pos = Eigen::Vector3d(cols[1], cols[2], cols[3]);
            p.rot = Eigen::Quaterniond(cols[4], cols[5], cols[6], cols[7]); // qw, qx, qy, qz
            p.rot.normalize();
            full_raw_traj.push_back(p);
        }
    }
    std::cout << "[Step 1] Parsed " << full_raw_traj.size() << " poses from " 
              << (is_imu ? "IMUState.csv (T_WS body frame)" : "camera.csv") << "." << std::endl;
    if (full_raw_traj.empty() && !live_mode) {
        std::cerr << "[Error] Empty trajectory loaded." << std::endl;
        return 1;
    }

    // Cumulative odometry path length (GT-free): odometry drift between two keyframes scales with the distance travelled
    // between them, not with elapsed time (L2).
    std::vector<double> traj_cum(full_raw_traj.size(), 0.0);
    for (size_t i = 1; i < full_raw_traj.size(); ++i)
        traj_cum[i] = traj_cum[i - 1] + (full_raw_traj[i].pos - full_raw_traj[i - 1].pos).norm();
    auto path_at = [&](double t) {
        auto it = std::lower_bound(full_raw_traj.begin(), full_raw_traj.end(), t,
            [](const PoseSample& a, double v) { return a.timestamp < v; });
        if (it == full_raw_traj.begin()) return traj_cum.front();
        if (it == full_raw_traj.end()) return traj_cum.back();
        size_t j = static_cast<size_t>(it - full_raw_traj.begin());
        double a = (t - full_raw_traj[j - 1].timestamp) / std::max(1e-9, full_raw_traj[j].timestamp - full_raw_traj[j - 1].timestamp);
        return traj_cum[j - 1] + a * (traj_cum[j] - traj_cum[j - 1]);
    };

    std::map<std::pair<int, int>, Eigen::Matrix4d> meas_override;
    if (!meas_override_csv.empty()) {
        std::ifstream f_ov(meas_override_csv);
        std::string ov_line;
        std::getline(f_ov, ov_line);  // header
        while (std::getline(f_ov, ov_line)) {
            std::stringstream ss(ov_line);
            std::string tok;
            std::vector<double> v;
            while (std::getline(ss, tok, ',')) v.push_back(std::stod(tok));
            if (v.size() < 9) continue;
            Eigen::Matrix4d T = Eigen::Matrix4d::Identity();
            T.block<3, 3>(0, 0) = Eigen::Quaterniond(v[5], v[6], v[7], v[8]).normalized().toRotationMatrix();  // qw,qx,qy,qz
            T.block<3, 1>(0, 3) = Eigen::Vector3d(v[2], v[3], v[4]);
            meas_override[{static_cast<int>(v[0]), static_cast<int>(v[1])}] = T;
        }
        std::cout << "[Diag] measurement override for " << meas_override.size() << " pairs from " << meas_override_csv << std::endl;
    }

    // 2. Parse features.csv and points.csv
    std::string feat_path = raw_dir + "/features.csv";
    std::string pts_path = raw_dir + "/points.csv";
    std::ifstream f_feat(feat_path);
    std::ifstream f_pts(pts_path);

    std::map<double, std::map<int, cv::Point2f>> all_features;
    if (f_feat.is_open() && !live_mode) {
        std::getline(f_feat, line);
        while (std::getline(f_feat, line)) {
            std::stringstream ss(line);
            std::string val;
            std::vector<std::string> tokens;
            while (std::getline(ss, val, ',')) tokens.push_back(val);
            if (tokens.size() >= 3) {
                try {
                    double t = std::stod(tokens[0]);
                    for (size_t idx = 1; idx + 2 < tokens.size(); idx += 3) {
                        int fid = std::stoi(tokens[idx]);
                        float u = std::stof(tokens[idx + 1]);
                        float v = std::stof(tokens[idx + 2]);
                        all_features[t][fid] = cv::Point2f(u, v);
                    }
                } catch (...) {}
            }
        }
    }

    std::map<double, std::map<int, Eigen::Vector3d>> all_landmarks;
    if (f_pts.is_open() && !live_mode) {
        std::getline(f_pts, line);
        while (std::getline(f_pts, line)) {
            std::stringstream ss(line);
            std::string val;
            std::vector<std::string> tokens;
            while (std::getline(ss, val, ',')) tokens.push_back(val);
            if (tokens.size() >= 4) {
                try {
                    double t = std::stod(tokens[0]);
                    for (size_t idx = 1; idx + 3 < tokens.size(); idx += 4) {
                        int pid = std::stoi(tokens[idx]);
                        double px = std::stod(tokens[idx + 1]);
                        double py = std::stod(tokens[idx + 2]);
                        double pz = std::stod(tokens[idx + 3]);
                        all_landmarks[t][pid] = Eigen::Vector3d(px, py, pz);
                    }
                } catch (...) {}
            }
        }
    }

    // Pool landmarks within +-lm_window of the keyframe, keeping each landmark's estimate closest in time to the keyframe.
    auto attach_landmarks = [&](KeyframeData& kf) {
        if (all_landmarks.empty()) return;
        std::map<int, double> best_dt;
        auto it_end = all_landmarks.upper_bound(kf.timestamp + lm_window);
        for (auto it = all_landmarks.lower_bound(kf.timestamp - lm_window); it != it_end; ++it) {
            double d = std::abs(it->first - kf.timestamp);
            for (const auto& [pid, p3d] : it->second) {
                auto b = best_dt.find(pid);
                if (b == best_dt.end() || d < b->second) { best_dt[pid] = d; kf.landmarks_3d[pid] = p3d; }
            }
        }
    };

    // 3. Load Synchronized Keyframes and Candidates from JSON
    std::vector<KeyframeData> keyframes;
    std::vector<CandidateMatch> candidates;

    std::ifstream f_cand(candidates_json);
    if (f_cand.is_open()) {
        std::string content((std::istreambuf_iterator<char>(f_cand)), std::istreambuf_iterator<char>());

        // Check if JSON has "keyframes" key
        size_t kf_pos = content.find("\"keyframes\"");
        if (kf_pos != std::string::npos) {
            size_t cand_pos = content.find("\"candidates\"", kf_pos);
            std::string kf_substr = (cand_pos != std::string::npos) ? content.substr(kf_pos, cand_pos - kf_pos) : content.substr(kf_pos);

            size_t pos = 0;
            while ((pos = kf_substr.find("\"id\"", pos)) != std::string::npos) {
                size_t id_colon = kf_substr.find(':', pos);
                size_t id_end = kf_substr.find_first_of(",}\n", id_colon);
                int kf_id = std::stoi(kf_substr.substr(id_colon + 1, id_end - (id_colon + 1)));

                size_t t_pos = kf_substr.find("\"timestamp\"", id_end);
                size_t t_colon = kf_substr.find(':', t_pos);
                size_t t_end = kf_substr.find_first_of(",}\n", t_colon);
                double t_val = std::stod(kf_substr.substr(t_colon + 1, t_end - (t_colon + 1)));

                size_t img_pos = kf_substr.find("\"image_path\"", t_end);
                size_t img_quote1 = kf_substr.find('"', img_pos + 12);
                size_t img_quote2 = kf_substr.find('"', img_quote1 + 1);
                std::string p_img = kf_substr.substr(img_quote1 + 1, img_quote2 - (img_quote1 + 1));

                // Find closest pose in full_raw_traj
                auto best_it = std::min_element(full_raw_traj.begin(), full_raw_traj.end(),
                    [t_val](const PoseSample& a, const PoseSample& b) {
                        return std::abs(a.timestamp - t_val) < std::abs(b.timestamp - t_val);
                    });

                KeyframeData kf;
                kf.id = kf_id;
                kf.timestamp = t_val;
                kf.img_path = p_img;
                kf.pose_body = best_it->toMatrix();
                kf.pose_cam = kf.pose_body * T_SC;

                // Attach features & landmarks in window [kf.timestamp - 0.05s, kf.timestamp + 0.05s]
                if (!all_features.empty()) {
                    auto it_start = all_features.lower_bound(kf.timestamp - 0.05);
                    auto it_end = all_features.upper_bound(kf.timestamp + 0.05);
                    for (auto it = it_start; it != it_end; ++it) {
                        for (const auto& [fid, pt] : it->second) {
                            kf.features_2d[fid] = pt;
                        }
                    }
                }
                attach_landmarks(kf);

                keyframes.push_back(kf);
                pos = img_quote2;
            }
            std::cout << "[Step 2] Loaded " << keyframes.size() << " synchronized keyframes directly from candidates JSON." << std::endl;
            if (!keyframes.empty()) {
                std::cout << "        Sample KF 0: t=" << std::fixed << std::setprecision(3) << keyframes[0].timestamp
                          << " | feat=" << keyframes[0].features_2d.size() << " | lm=" << keyframes[0].landmarks_3d.size()
                          << " | img=" << keyframes[0].img_path << std::endl;
            }
        }

        // Parse Candidates
        size_t c_start = content.find("\"candidates\"");
        size_t search_pos = (c_start != std::string::npos) ? c_start : 0;

        while ((search_pos = content.find("\"query_idx\"", search_pos)) != std::string::npos) {
            size_t q_colon = content.find(':', search_pos);
            size_t q_end = content.find_first_of(",}\n", q_colon);
            int q_idx = std::stoi(content.substr(q_colon + 1, q_end - (q_colon + 1)));

            size_t t_pos = content.find("\"train_idx\"", q_end);
            size_t t_colon = content.find(':', t_pos);
            size_t t_end = content.find_first_of(",}\n", t_colon);
            int t_idx = std::stoi(content.substr(t_colon + 1, t_end - (t_colon + 1)));

            size_t s_pos = content.find("\"similarity\"", t_end);
            size_t s_colon = content.find(':', s_pos);
            size_t s_end = content.find_first_of(",}\n", s_colon);
            double sim = std::stod(content.substr(s_colon + 1, s_end - (s_colon + 1)));

            CandidateMatch c;
            c.query_idx = q_idx;
            c.train_idx = t_idx;
            c.similarity = sim;
            candidates.push_back(c);
            search_pos = s_end;
        }
    }

    // Replay candidates dumped by a previous run (vpr_candidates.csv); keyframes come from the fallback selection below.
    if (candidates.empty() && !candidates_csv.empty()) {
        std::ifstream f_csv(candidates_csv);
        std::getline(f_csv, line); // header
        while (std::getline(f_csv, line)) {
            std::stringstream ss(line);
            std::string a, b, c, d;
            if (!(std::getline(ss, a, ',') && std::getline(ss, b, ',') && std::getline(ss, c, ','))) continue;
            std::getline(ss, d, ',');
            CandidateMatch cm;
            cm.query_idx = std::stoi(a); cm.train_idx = std::stoi(b); cm.similarity = std::stod(c);
            cm.delta_t = d.empty() ? 0.0 : std::stod(d);
            candidates.push_back(cm);
        }
    }

    // Image catalog (timestamp -> file name), also used to fetch companion frames for triangulation
    std::string img_dir = dataset_dir + "/mav0/cam0/data";
    std::string catalog_path = dataset_dir + "/mav0/cam0/data.csv";
    std::map<double, std::string> img_map;
    std::ifstream f_cat(catalog_path);
    if (f_cat.is_open()) {
        while (std::getline(f_cat, line)) {
            if (line.empty() || line[0] == '#') continue;
            std::stringstream ss(line);
            std::string t_str, fn_str;
            if (std::getline(ss, t_str, ',') && std::getline(ss, fn_str)) {
                try {
                    double t = std::stod(t_str) * 1e-9;
                    fn_str.erase(std::remove(fn_str.begin(), fn_str.end(), '\r'), fn_str.end());
                    fn_str.erase(std::remove(fn_str.begin(), fn_str.end(), ' '), fn_str.end());
                    img_map[t] = fn_str;
                } catch (...) {}
            }
        }
    }


    // Fallback keyframe selection if JSON did not include keyframe list
    if (keyframes.empty()) {
        double last_kf_t = -1.0;
        for (const auto& sample : full_raw_traj) {
            if (last_kf_t < 0.0 || (sample.timestamp - last_kf_t) >= kf_interval) {
                KeyframeData kf;
                kf.id = static_cast<int>(keyframes.size());
                // Rounded to 1 us like the JSON path: the +-0.05 s feature window below sits exactly on the
                // 20 Hz frame spacing, so unrounded timestamps flip which neighbour frames get included.
                kf.timestamp = roundDecimals(sample.timestamp, 6);
                kf.pose_body = sample.toMatrix();
                kf.pose_cam = kf.pose_body * T_SC;

                if (!img_map.empty()) {
                    // Nearest image by timestamp (same rule as scripts/k230_vpr_candidates.py)
                    auto it = img_map.lower_bound(sample.timestamp);
                    if (it == img_map.end() || (it != img_map.begin() &&
                        sample.timestamp - std::prev(it)->first <= it->first - sample.timestamp)) {
                        it = std::prev(it);
                    }
                    kf.img_path = img_dir + "/" + it->second;
                }

                if (!all_features.empty()) {
                    auto it_start = all_features.lower_bound(kf.timestamp - 0.05);
                    auto it_end = all_features.upper_bound(kf.timestamp + 0.05);
                    for (auto it = it_start; it != it_end; ++it) {
                        for (const auto& [fid, pt] : it->second) {
                            kf.features_2d[fid] = pt;
                        }
                    }
                }
                attach_landmarks(kf);

                keyframes.push_back(kf);
                last_kf_t = sample.timestamp;
            }
        }
        std::cout << "[Step 2] Selected " << keyframes.size() << " fallback keyframes (pacing dt>=" << kf_interval << "s)." << std::endl;
    }

    viz.end(st_load);

    // 3b. Direct KPU VPR: embeddings -> cosine similarity -> candidates (no Python script, no JSON)
    if (candidates.empty() && !kmodel_path.empty() && !live_mode) {
        std::vector<std::string> img_paths;
        for (const auto& kf : keyframes) img_paths.push_back(kf.img_path);

        Eigen::MatrixXf emb;
        k230viz::Dump::Stage st_teardown;
        {
            auto st_init = viz.begin("kpu_init");
            EmbeddedKpuVpr kpu;
            if (!kpu.init(kmodel_path)) return 1;
            viz.end(st_init);
            auto st_embed = viz.begin("kpu_embed", true);
            emb = kpu.computeKeyframeEmbeddings(img_paths, &viz);
            viz.end(st_embed);
            st_teardown = viz.begin("kpu_teardown");  // Py_Finalize runs when `kpu` leaves this block
        }
        viz.end(st_teardown);
        if (emb.rows() != static_cast<Eigen::Index>(keyframes.size())) {
            std::cerr << "[Error] KPU embedding extraction failed." << std::endl;
            return 1;
        }
        auto st_sim = viz.begin("similarity_candidates");
        Eigen::MatrixXf sim = emb * emb.transpose();
        if (viz.on) {
            viz.sim_n = static_cast<int>(emb.rows());
            viz.similarity.assign(sim.data(), sim.data() + sim.size());
            viz.embeddings.resize(static_cast<size_t>(emb.rows() * emb.cols()));
            for (Eigen::Index r = 0; r < emb.rows(); ++r)
                for (Eigen::Index c = 0; c < emb.cols(); ++c) viz.embeddings[static_cast<size_t>(r * emb.cols() + c)] = emb(r, c);
        }

        // Same selection rule as k230_vpr_candidates.py: per query, top-2 long (dt>=35s) + top-1 medium, global top-100.
        int last_verified_q = -1000000;
        for (int q = 0; q < static_cast<int>(keyframes.size()); ++q) {
            std::vector<CandidateMatch> longs, meds;
            for (int t = 0; t < q; ++t) {
                double dt = keyframes[q].timestamp - keyframes[t].timestamp;
                double s = sim(q, t);
                if (dt < min_loop_dt || s < sim_thresh) continue;
                s = roundDecimals(s, 4); // 4-decimal ranking, as in the Python path (ties keep insertion order)
                CandidateMatch c;
                c.query_idx = q; c.train_idx = t; c.similarity = s; c.delta_t = dt;
                (dt >= 35.0 ? longs : meds).push_back(c);
            }
            auto by_sim = [](const CandidateMatch& a, const CandidateMatch& b) { return a.similarity > b.similarity; };
            std::sort(longs.begin(), longs.end(), by_sim);
            std::sort(meds.begin(), meds.end(), by_sim);
            std::vector<CandidateMatch> per_q(longs.begin(), longs.begin() + std::min<size_t>(2, longs.size()));
            per_q.insert(per_q.end(), meds.begin(), meds.begin() + std::min<size_t>(1, meds.size()));
            if (causal_per_query > 0) {
                // Online: only this query and earlier keyframes decide; no ranking against later queries.
                std::stable_sort(per_q.begin(), per_q.end(), by_sim);
                if (per_q.size() > static_cast<size_t>(causal_per_query)) per_q.resize(causal_per_query);
                if (!per_q.empty()) {
                    if (q - last_verified_q < causal_stride) continue;
                    last_verified_q = q;
                }
            }
            candidates.insert(candidates.end(), per_q.begin(), per_q.end());
        }
        if (causal_per_query <= 0)
            std::stable_sort(candidates.begin(), candidates.end(),
                [](const CandidateMatch& a, const CandidateMatch& b) { return a.similarity > b.similarity; });
        if (cand_nms > 0) {
            // Adjacent keyframes of one revisit pass produce near-duplicate candidates that fill the whole budget and starve every
            // other place (e.g. the start/end closure). Keep only the best candidate per block pair of keyframes.
            std::set<std::pair<int, int>> seen;
            std::vector<CandidateMatch> kept;
            for (const auto& c : candidates)
                if (seen.insert({c.query_idx / cand_nms, c.train_idx / cand_nms}).second) kept.push_back(c);
            std::cout << "  [Candidates] NMS (block " << cand_nms << "): " << candidates.size() << " -> " << kept.size() << std::endl;
            candidates = std::move(kept);
        }
        if (causal_per_query <= 0 && candidates.size() > static_cast<size_t>(cand_cap)) candidates.resize(cand_cap);
        viz.end(st_sim);
    }

    std::cout << "[Step 3] Loaded " << candidates.size() << " candidate loop pairs from KPU VPR." << std::endl;

    // 4. Geometric Verification using ORB + PnP RANSAC
    cv::Mat K = (cv::Mat_<double>(3, 3) << fx, 0.0, cx, 0.0, fy, cy, 0.0, 0.0, 1.0);
    cv::Mat D = (cv::Mat_<double>(1, 4) << k1, k2, p1, p2);

    auto orb = cv::ORB::create(orb_features, 1.2f, 8);

    std::map<int, std::pair<std::vector<cv::KeyPoint>, cv::Mat>> orb_cache;
    auto get_orb = [&](int kf_idx) -> std::pair<std::vector<cv::KeyPoint>, cv::Mat>& {
        if (orb_cache.find(kf_idx) == orb_cache.end()) {
            std::vector<cv::KeyPoint> kp;
            cv::Mat desc;
            if (!keyframes[kf_idx].img_path.empty()) {
                cv::Mat img = cv::imread(keyframes[kf_idx].img_path, cv::IMREAD_GRAYSCALE);
                if (!img.empty()) {
                    orb->detectAndCompute(img, cv::noArray(), kp, desc);
                }
            }
            orb_cache[kf_idx] = {kp, desc};
        }
        return orb_cache[kf_idx];
    };

    struct ProjLm { cv::Point2f px; double z; };
    std::map<int, std::vector<ProjLm>> proj_cache;
    auto get_proj = [&](int kf_idx) -> std::vector<ProjLm>& {
        auto it = proj_cache.find(kf_idx);
        if (it != proj_cache.end()) return it->second;
        const auto& kf = keyframes[kf_idx];
        Eigen::Matrix3d R_WC = kf.pose_cam.block<3, 3>(0, 0);
        Eigen::Vector3d t_WC = kf.pose_cam.block<3, 1>(0, 3);
        std::vector<cv::Point3f> pcs;
        for (const auto& [pid, P_w] : kf.landmarks_3d) {
            Eigen::Vector3d P_c = R_WC.transpose() * (P_w - t_WC);
            if (P_c.z() > 0.1 && P_c.z() < 50.0) pcs.emplace_back(P_c.x(), P_c.y(), P_c.z());
        }
        std::vector<ProjLm> out;
        if (!pcs.empty()) {
            std::vector<cv::Point2f> px;
            cv::Mat zero = cv::Mat::zeros(3, 1, CV_64F);
            if (camera_model == "fisheye") cv::fisheye::projectPoints(pcs, px, zero, zero, K, D);
            else cv::projectPoints(pcs, zero, zero, K, D, px);
            const float w = static_cast<float>(2.0 * cx), h = static_cast<float>(2.0 * cy); // approximate image size
            for (size_t i = 0; i < pcs.size(); ++i) {
                if (px[i].x < 0.f || px[i].y < 0.f || px[i].x >= w || px[i].y >= h) continue;
                out.push_back({px[i], static_cast<double>(pcs[i].z)});
            }
        }
        return proj_cache[kf_idx] = std::move(out);
    };

    // Metric 3D points for a keyframe's own ORB keypoints, triangulated against a nearby frame with enough odometry baseline.
    struct TriMap { std::vector<cv::Point3f> pts; std::vector<char> valid; int n_valid = 0; };
    std::map<int, TriMap> tri_cache;
    std::vector<std::string> tri_rows; // per-train-keyframe map statistics for offline analysis
    auto undistort_norm = [&](const std::vector<cv::Point2f>& in, std::vector<cv::Point2f>& out) {
        if (in.empty()) { out.clear(); return; }
        if (camera_model == "fisheye") cv::fisheye::undistortPoints(in, out, K, D);
        else cv::undistortPoints(in, out, K, D);
    };
    auto get_tri = [&](int kf_idx) -> TriMap& {
        auto cached = tri_cache.find(kf_idx);
        if (cached != tri_cache.end()) return cached->second;
        TriMap tm;
        auto& orb_k = get_orb(kf_idx);
        tm.pts.assign(orb_k.first.size(), cv::Point3f(0.f, 0.f, 0.f));
        tm.valid.assign(orb_k.first.size(), 0);
        const auto& kf = keyframes[kf_idx];

        auto nearest_pose = [&](double t) -> const PoseSample& {
            auto it = std::lower_bound(full_raw_traj.begin(), full_raw_traj.end(), t,
                [](const PoseSample& a, double v) { return a.timestamp < v; });
            if (it == full_raw_traj.end()) return full_raw_traj.back();
            if (it != full_raw_traj.begin() && (t - std::prev(it)->timestamp) < (it->timestamp - t)) --it;
            return *it;
        };
        Eigen::Matrix4d T_WC_k = kf.pose_cam;
        Eigen::Matrix4d T_WC_c = Eigen::Matrix4d::Identity();
        std::string comp_path;
        for (int step = 1; step * 0.2 <= tri_max_offset + 1e-9 && comp_path.empty(); ++step) {
            for (double off : {step * 0.2, -step * 0.2}) {
                const PoseSample& ps = nearest_pose(kf.timestamp + off);
                Eigen::Matrix4d T_WC_try = ps.toMatrix() * T_SC;
                if ((T_WC_try.block<3, 1>(0, 3) - T_WC_k.block<3, 1>(0, 3)).norm() < tri_baseline) continue;
                auto it = img_map.lower_bound(ps.timestamp);
                if (it == img_map.end() || (it != img_map.begin() && (ps.timestamp - std::prev(it)->first) < (it->first - ps.timestamp))) it = std::prev(it);
                T_WC_c = T_WC_try;
                comp_path = img_dir + "/" + it->second;
                break;
            }
        }
        if (comp_path.empty() || orb_k.second.rows < 20) return tri_cache[kf_idx] = std::move(tm);

        cv::Mat img_c = cv::imread(comp_path, cv::IMREAD_GRAYSCALE);
        if (img_c.empty()) return tri_cache[kf_idx] = std::move(tm);
        std::vector<cv::KeyPoint> kp_c; cv::Mat des_c;
        orb->detectAndCompute(img_c, cv::noArray(), kp_c, des_c);
        if (des_c.rows < 20) return tri_cache[kf_idx] = std::move(tm);

        std::vector<std::vector<cv::DMatch>> knn;
        knn = hammingKnn2(orb_k.second, des_c);
        std::vector<cv::DMatch> ms;
        for (const auto& m : knn) if (m.size() == 2 && m[0].distance < 0.80f * m[1].distance) ms.push_back(m[0]);
        if (ms.size() < 8) return tri_cache[kf_idx] = std::move(tm);

        // Relative pose keyframe-camera -> companion-camera, normalized coordinates of both observations
        Eigen::Matrix4d T_ck = T_WC_c.inverse() * T_WC_k;
        Eigen::Matrix3d Rr = T_ck.block<3, 3>(0, 0);
        Eigen::Vector3d tr = T_ck.block<3, 1>(0, 3);
        Eigen::Vector3d C2 = -Rr.transpose() * tr; // companion centre in keyframe-camera frame
        std::vector<cv::Point2f> p1, p2, n1, n2;
        for (const auto& m : ms) { p1.push_back(orb_k.first[m.queryIdx].pt); p2.push_back(kp_c[m.trainIdx].pt); }
        undistort_norm(p1, n1); undistort_norm(p2, n2);

        Eigen::Matrix3d E = se3_math::skew(tr) * Rr;
        const double f_px = 0.5 * (fx + fy);
        std::vector<double> tri_zs;
        for (size_t i = 0; i < ms.size(); ++i) {
            Eigen::Vector3d x1(n1[i].x, n1[i].y, 1.0), x2(n2[i].x, n2[i].y, 1.0);
            // Epipolar (Sampson) check
            Eigen::Vector3d Ex1 = E * x1, Etx2 = E.transpose() * x2;
            double denom = Ex1.x() * Ex1.x() + Ex1.y() * Ex1.y() + Etx2.x() * Etx2.x() + Etx2.y() * Etx2.y();
            if (denom < 1e-12) continue;
            double samp_px = f_px * std::abs(x2.dot(Ex1)) / std::sqrt(denom);
            if (samp_px > 1.5) continue;
            // Linear (DLT) triangulation with P1=[I|0], P2=[R|t]
            Eigen::Matrix<double, 4, 4> A;
            Eigen::Matrix<double, 3, 4> P2; P2.block<3, 3>(0, 0) = Rr; P2.col(3) = tr;
            A.row(0) = x1.x() * Eigen::RowVector4d(0, 0, 1, 0) - Eigen::RowVector4d(1, 0, 0, 0);
            A.row(1) = x1.y() * Eigen::RowVector4d(0, 0, 1, 0) - Eigen::RowVector4d(0, 1, 0, 0);
            A.row(2) = x2.x() * P2.row(2) - P2.row(0);
            A.row(3) = x2.y() * P2.row(2) - P2.row(1);
            Eigen::JacobiSVD<Eigen::Matrix<double, 4, 4>> svd(A, Eigen::ComputeFullV);
            Eigen::Vector4d Xh = svd.matrixV().col(3);
            if (std::abs(Xh(3)) < 1e-12) continue;
            Eigen::Vector3d X = Xh.head<3>() / Xh(3);
            Eigen::Vector3d X2 = Rr * X + tr;
            if (X.z() < 0.3 || X.z() > 40.0 || X2.z() < 0.3) continue;
            // Reprojection check in both views and parallax check
            double e1 = f_px * std::hypot(X.x() / X.z() - x1.x(), X.y() / X.z() - x1.y());
            double e2 = f_px * std::hypot(X2.x() / X2.z() - x2.x(), X2.y() / X2.z() - x2.y());
            if (e1 > 2.0 || e2 > 2.0) continue;
            Eigen::Vector3d ray2 = X - C2;
            double cosang = X.dot(ray2) / (X.norm() * ray2.norm());
            if (std::acos(std::clamp(cosang, -1.0, 1.0)) < tri_parallax_deg * M_PI / 180.0) continue;
            int ki = ms[i].queryIdx;
            tm.pts[ki] = cv::Point3f(X.x(), X.y(), X.z());
            tm.valid[ki] = 1;
            tm.n_valid++;
            if (viz.on) viz.tri_pts.push_back({kf_idx, ki, static_cast<float>(X.x()), static_cast<float>(X.y()), static_cast<float>(X.z()),
                                               orb_k.first[ki].pt.x, orb_k.first[ki].pt.y});
            tri_zs.push_back(X.z());
        }
        {
            double med_z = 0.0;
            if (!tri_zs.empty()) { std::nth_element(tri_zs.begin(), tri_zs.begin() + tri_zs.size() / 2, tri_zs.end()); med_z = tri_zs[tri_zs.size() / 2]; }
            double rot_deg = se3_math::logSO3(Rr).norm() * 180.0 / M_PI;
            std::ostringstream row;
            row << kf_idx << "," << ms.size() << "," << tm.n_valid << "," << tr.norm() << "," << rot_deg << "," << med_z << "," << comp_path;
            tri_rows.push_back(row.str());
        }
        return tri_cache[kf_idx] = std::move(tm);
    };

    struct VerifiedConstraint {
        int query_idx = 0;
        int train_idx = 0;
        Eigen::Matrix4d T_sq_st = Eigen::Matrix4d::Identity(); // Relative body pose
        Eigen::Matrix<double, 6, 6> info_pnp = Eigen::Matrix<double, 6, 6>::Identity(); // reprojection-Jacobian information, body edge tangent [rho; omega]
        Eigen::Matrix<double, 6, 6> info_cal = Eigen::Matrix<double, 6, 6>::Identity(); // L1-calibrated information (used when --cal-pgo)
        Eigen::Matrix<double, 6, 6> cov_meas = Eigen::Matrix<double, 6, 6>::Identity(); // measurement covariance used by the gate (PCM input)
        bool injected = false;  // stress test: this measurement was corrupted on purpose
        double corr_scale = 1.0;  // evidence discount for loops whose errors are correlated with their neighbours (--decorr)
        int inliers = 0;
        double similarity = 0.0;
        double d2 = 0.0;
    };
    std::vector<VerifiedConstraint> verified_loops;
    int oracle_added = 0;  // --oracle-loops bookkeeping (provenance: such runs are diagnosis, never results)
    int injected_total = 0, injected_passed_gate = 0;  // stress test bookkeeping (PnP-level / gate-level)
    // PnP rows are buffered here and written once out_dir exists.
    std::vector<std::string> pnp_rows;

    auto t_verify_start = std::chrono::steady_clock::now();
    auto st_verify = viz.begin("verification");
    std::set<int> accepted_kfs;  // keyframes of accepted loops: their ORB keypoints are dumped for the viewer

    // One candidate pair -> geometric verification (callable per keyframe in --live mode).
    // Verification stage timing [ms], summed over candidates (orb: both keyframes' ORB; match: kNN; assoc: triangulation of the
    // train keyframe incl. its companion frame + landmark association; rest = PnP, refinement, covariance = total - the others).
    double vt_orb = 0.0, vt_match = 0.0, vt_assoc = 0.0, vt_total = 0.0;
    int vt_n = 0;
    auto verify_cand = [&](const CandidateMatch& cand) {
        double vt_mark = k230viz::now_ms();
        auto vt_lap = [&](double& acc) { const double n = k230viz::now_ms(); acc += n - vt_mark; vt_mark = n; };
        if (cand.query_idx >= static_cast<int>(keyframes.size()) ||
            cand.train_idx >= static_cast<int>(keyframes.size())) return;
        if (cand.query_idx <= cand.train_idx) return;

        std::vector<cv::DMatch> good_matches;
        std::vector<cv::Point3f> obj_pts;
        std::vector<cv::Point2f> img_pts;
        std::vector<int> corr_match;          // viz only: index into good_matches of each 3D-2D correspondence
        std::vector<signed char> corr_src;    // viz only: 0 triangulated map, 1 projected VIO landmark, 2 legacy
        std::vector<int> inliers;
        CandScope cs(viz, cand.query_idx, cand.train_idx, good_matches, obj_pts, corr_match, corr_src, inliers);

        auto& orb_q = get_orb(cand.query_idx);
        auto& orb_t = get_orb(cand.train_idx);
        vt_lap(vt_orb);
        cs.kq = &orb_q.first;
        cs.kt = &orb_t.first;
        cs.after_orb();

        if (orb_q.second.rows < 20 || orb_t.second.rows < 20) { cs.outcome(k230viz::kFewOrb); return; }

        std::vector<std::vector<cv::DMatch>> knn_matches;
        knn_matches = hammingKnn2(orb_q.second, orb_t.second);
        vt_lap(vt_match);

        for (const auto& m : knn_matches) {
            if (m.size() == 2 && m[0].distance < 0.70f * m[1].distance) {
                good_matches.push_back(m[0]);
            }
        }

        cs.after_match();

        if (good_matches.size() < 12) {
            cs.outcome(k230viz::kFewMatches);
            static int skipped_matches = 0;
            if (skipped_matches++ < 3) {
                std::cout << "  [Diag Skip] Q=" << cand.query_idx << " T=" << cand.train_idx 
                          << " good_matches=" << good_matches.size() << " (< 12)" << std::endl;
            }
            return;
        }

        // Associate 2D matches with 3D landmarks in train keyframe
        const auto& kf_t = keyframes[cand.train_idx];
        const auto& kf_q = keyframes[cand.query_idx];
        Eigen::Matrix3d R_WC_t = kf_t.pose_cam.block<3, 3>(0, 0);
        Eigen::Vector3d t_WC_t = kf_t.pose_cam.block<3, 1>(0, 3);

        std::vector<char> tri_used(good_matches.size(), 0);
        if (assoc_mode == "tri" || assoc_mode == "trionly") {   // trionly: ablation without EqVIO landmarks
            const TriMap& tm = get_tri(cand.train_idx);
            for (size_t mi = 0; mi < good_matches.size(); ++mi) {
                int ti = good_matches[mi].trainIdx;
                if (ti < static_cast<int>(tm.valid.size()) && tm.valid[ti]) {
                    obj_pts.push_back(tm.pts[ti]);
                    img_pts.push_back(orb_q.first[good_matches[mi].queryIdx].pt);
                    tri_used[mi] = 1;
                    if (viz.on) { corr_match.push_back(static_cast<int>(mi)); corr_src.push_back(0); }
                }
            }
        }
        if (assoc_mode == "proj" || assoc_mode == "tri") {
            // Project the train keyframe's landmarks into its own image with its own pose, then match ORB points to
            // the projections. The 3D point is rebuilt from the landmark depth along the matched ORB keypoint's bearing.
            auto& proj = get_proj(cand.train_idx);
            std::vector<char> used(proj.size(), 0);
            std::vector<cv::Point2f> kp_pts;
            for (const auto& m : good_matches) kp_pts.push_back(orb_t.first[m.trainIdx].pt);
            std::vector<cv::Point2f> bearing;
            if (!kp_pts.empty()) {
                if (camera_model == "fisheye") cv::fisheye::undistortPoints(kp_pts, bearing, K, D);
                else cv::undistortPoints(kp_pts, bearing, K, D);
            }
            for (size_t mi = 0; mi < good_matches.size(); ++mi) {
                if (tri_used[mi]) continue;
                int best = -1; double best_d2 = assoc_px * assoc_px;
                for (size_t li = 0; li < proj.size(); ++li) {
                    if (used[li]) continue;
                    double d2 = (kp_pts[mi].x - proj[li].px.x) * (kp_pts[mi].x - proj[li].px.x) +
                                (kp_pts[mi].y - proj[li].px.y) * (kp_pts[mi].y - proj[li].px.y);
                    if (d2 < best_d2) { best_d2 = d2; best = static_cast<int>(li); }
                }
                if (best < 0) continue;
                used[best] = 1;
                double z = proj[best].z;
                obj_pts.emplace_back(bearing[mi].x * z, bearing[mi].y * z, z);
                img_pts.push_back(orb_q.first[good_matches[mi].queryIdx].pt);
                if (viz.on) { corr_match.push_back(static_cast<int>(mi)); corr_src.push_back(1); }
            }
        } else if (!kf_t.landmarks_3d.empty() && !kf_t.features_2d.empty()) {
            for (const auto& m : good_matches) {
                cv::Point2f pt_t = orb_t.first[m.trainIdx].pt;
                cv::Point2f pt_q = orb_q.first[m.queryIdx].pt;
                for (const auto& [pid, p_2d] : kf_t.features_2d) {
                    auto lm_it = kf_t.landmarks_3d.find(pid);
                    if (lm_it != kf_t.landmarks_3d.end()) {
                        double dist_sq = (pt_t.x - p_2d.x)*(pt_t.x - p_2d.x) + (pt_t.y - p_2d.y)*(pt_t.y - p_2d.y);
                        if (dist_sq < 36.0) { // < 6.0 pixels
                            Eigen::Vector3d P_c = R_WC_t.transpose() * (lm_it->second - t_WC_t);
                            if (P_c.z() > 0.1 && P_c.z() < 50.0) {
                                obj_pts.emplace_back(P_c.x(), P_c.y(), P_c.z());
                                img_pts.push_back(pt_q);
                                if (viz.on) { corr_match.push_back(static_cast<int>(&m - good_matches.data())); corr_src.push_back(2); }
                                break;
                            }
                        }
                    }
                }
            }
        }

        cs.after_assoc();

        vt_lap(vt_assoc);
        if (obj_pts.size() < 6) {
            cs.outcome(k230viz::kFew3D);
            static int skipped_obj = 0;
            if (skipped_obj++ < 5) {
                std::cout << "  [Diag Skip] Q=" << cand.query_idx << " T=" << cand.train_idx 
                          << " good_matches=" << good_matches.size() << " feat=" << kf_t.features_2d.size()
                          << " lm=" << kf_t.landmarks_3d.size() << " obj_pts=" << obj_pts.size() << " (< 6)" << std::endl;
            }
            return;
        }

        // Seeded perturbation of the RANSAC sample sets (variance study); the same permutation for every variant.
        if (ransac_seed != 0 && !viz.on) {
            std::seed_seq perm_seed{ransac_seed, static_cast<unsigned>(cand.query_idx), static_cast<unsigned>(cand.train_idx)};
            std::mt19937_64 prng(perm_seed);
            std::vector<size_t> perm(obj_pts.size());
            std::iota(perm.begin(), perm.end(), 0);
            std::shuffle(perm.begin(), perm.end(), prng);
            std::vector<cv::Point3f> o2(obj_pts.size());
            std::vector<cv::Point2f> i2(img_pts.size());
            for (size_t k = 0; k < perm.size(); ++k) { o2[k] = obj_pts[perm[k]]; i2[k] = img_pts[perm[k]]; }
            obj_pts.swap(o2);
            img_pts.swap(i2);
        }

        // Solve 3D-to-2D PnP RANSAC
        cv::Mat rvec, tvec;
        bool succ = false;
        // Fraction of the PnP inliers that lie in front of the query camera (the cheirality test below uses the same rule).
        auto front_ratio = [&](const cv::Mat& rv, const cv::Mat& tv, const std::vector<int>& inl) {
            cv::Mat Rm; cv::Rodrigues(rv, Rm);
            int pos = 0;
            for (int i : inl) {
                const double z = Rm.at<double>(2, 0) * obj_pts[i].x + Rm.at<double>(2, 1) * obj_pts[i].y + Rm.at<double>(2, 2) * obj_pts[i].z + tv.at<double>(2, 0);
                if (z > 0.1) ++pos;
            }
            return inl.empty() ? 0.0 : static_cast<double>(pos) / inl.size();
        };
        const unsigned front_seed = ransac_seed + 7919u * static_cast<unsigned>(cand.query_idx) + static_cast<unsigned>(cand.train_idx);

        std::vector<cv::Point2f> virt_pts;
        cv::Mat K_virt;

        if (camera_model == "fisheye") {
            std::vector<cv::Point2f> pts_norm;
            cv::fisheye::undistortPoints(img_pts, pts_norm, K, D);
            double f_virt = fx * 2.61805;
            K_virt = (cv::Mat_<double>(3, 3) << f_virt, 0.0, cx, 0.0, f_virt, cy, 0.0, 0.0, 1.0);
            virt_pts.reserve(pts_norm.size());
            for (const auto& p : pts_norm) {
                virt_pts.emplace_back(f_virt * p.x + cx, f_virt * p.y + cy);
            }
            if (pnp_front == 1) {
                succ = solvePnPRansacFront(obj_pts, pts_norm, 3.0 / f_virt, 500, front_seed, rvec, tvec, inliers);
            } else {
                succ = cv::solvePnPRansac(
                    obj_pts, virt_pts, K_virt, cv::noArray(), rvec, tvec, false, 500, 3.0f, 0.999, inliers
                );
                if (pnp_front == 2 && (!succ || inliers.size() < 6 || front_ratio(rvec, tvec, inliers) < cheir_frac))
                    succ = solvePnPRansacFront(obj_pts, pts_norm, 3.0 / f_virt, 500, front_seed, rvec, tvec, inliers);
            }
        } else {
            std::vector<cv::Point2f> pts_norm_pin;
            if (pnp_front != 0) cv::undistortPoints(img_pts, pts_norm_pin, K, D);
            if (pnp_front == 1) {
                succ = solvePnPRansacFront(obj_pts, pts_norm_pin, 2.0 / (0.5 * (fx + fy)), 500, front_seed, rvec, tvec, inliers);
            } else {
                succ = cv::solvePnPRansac(
                    obj_pts, img_pts, K, D, rvec, tvec, false, 500, 2.0f, 0.999, inliers
                );
                if (pnp_front == 2 && (!succ || inliers.size() < 6 || front_ratio(rvec, tvec, inliers) < cheir_frac))
                    succ = solvePnPRansacFront(obj_pts, pts_norm_pin, 2.0 / (0.5 * (fx + fy)), 500, front_seed, rvec, tvec, inliers);
            }
        }

        if (!succ || inliers.size() < 6) { cs.outcome(k230viz::kPnpFailed); return; }

        // Cheirality check: triangulated landmarks must project with positive depth in query camera
        cv::Mat R_cv;
        cv::Rodrigues(rvec, R_cv);
        Eigen::Matrix3d R_pnp;
        for (int r = 0; r < 3; ++r) {
            for (int c = 0; c < 3; ++c) R_pnp(r, c) = R_cv.at<double>(r, c);
        }
        Eigen::Vector3d t_pnp(tvec.at<double>(0, 0), tvec.at<double>(1, 0), tvec.at<double>(2, 0));

        int pos_depth = 0;
        for (int idx : inliers) {
            Eigen::Vector3d P_c_t(obj_pts[idx].x, obj_pts[idx].y, obj_pts[idx].z);
            double depth_q = (R_pnp * P_c_t).z() + t_pnp.z();
            if (depth_q > 0.1) pos_depth++;
        }
        const bool cheir_fail = static_cast<double>(pos_depth) / inliers.size() < cheir_frac;
        if (cheir_fail && !log_cheirality) { cs.outcome(k230viz::kCheirality); return; }

        // LM refinement on inliers
        std::vector<cv::Point3f> inl_obj;
        std::vector<cv::Point2f> inl_img;
        for (int idx : inliers) {
            inl_obj.push_back(obj_pts[idx]);
            inl_img.push_back((camera_model == "fisheye") ? virt_pts[idx] : img_pts[idx]);
        }
        try {
            if (camera_model == "fisheye") {
                cv::solvePnPRefineLM(inl_obj, inl_img, K_virt, cv::noArray(), rvec, tvec);
            } else {
                cv::solvePnPRefineLM(inl_obj, inl_img, K, D, rvec, tvec);
            }
            cv::Rodrigues(rvec, R_cv);
            for (int r = 0; r < 3; ++r) {
                for (int c = 0; c < 3; ++c) R_pnp(r, c) = R_cv.at<double>(r, c);
            }
            t_pnp = Eigen::Vector3d(tvec.at<double>(0, 0), tvec.at<double>(1, 0), tvec.at<double>(2, 0));
        } catch (...) {}

        // Relative camera pose from Q to T: T_C_Q^{-1} * T_C_T
        Eigen::Matrix4d T_cq_ct = Eigen::Matrix4d::Identity();
        T_cq_ct.block<3, 3>(0, 0) = R_pnp;
        T_cq_ct.block<3, 1>(0, 3) = t_pnp;

        // Relative body pose from Q to T: T_sq_st = T_SC * (T_C_Q^{-1} * T_C_T) * T_SC^{-1}
        Eigen::Matrix4d T_sq_st_meas = T_SC * T_cq_ct * T_SC.inverse();

        if (!meas_override.empty()) {
            auto ov = meas_override.find({cand.query_idx, cand.train_idx});
            if (ov != meas_override.end()) T_sq_st_meas = ov->second;
        }

        // Stress test: corrupt this measurement (the information matrix below keeps the original confidence, as a real
        // false loop would). The draw depends only on (seed, query, train), never on the variant under test.
        bool injected = false;
        if (inject_p > 0.0) {
            std::seed_seq seed_seq{inject_seed, static_cast<unsigned>(cand.query_idx) / inject_block, static_cast<unsigned>(cand.train_idx) / inject_block};
            std::mt19937_64 rng(seed_seq);
            std::uniform_real_distribution<double> U(0.0, 1.0);
            std::normal_distribution<double> Nrm(0.0, 1.0);
            if (U(rng) < inject_p) {
                Eigen::Vector3d dir(Nrm(rng), Nrm(rng), Nrm(rng)), ax(Nrm(rng), Nrm(rng), Nrm(rng));
                dir.normalize(); ax.normalize();
                Eigen::Matrix<double, 6, 1> d;
                d.head<3>() = (inject_t_lo + U(rng) * (inject_t_hi - inject_t_lo)) * dir;
                d.tail<3>() = (inject_r_lo + U(rng) * (inject_r_hi - inject_r_lo)) * (M_PI / 180.0) * ax;
                T_sq_st_meas = T_sq_st_meas * se3_math::expSE3(d);
                injected = true;
            }
        }

        // Information matrix of the PnP pose from the inlier reprojection Jacobian (right perturbation of T_cq_ct):
        // d(u)/d[rho; omega] = Jpi(X_q) * [R, -R*skew(X_t)], X_q = R*X_t + t. Mapped to the body edge with A = Ad(T_SC^-1).
        Eigen::Matrix<double, 6, 6> info_body = Eigen::Matrix<double, 6, 6>::Zero();
        {
            const double f_eff = (camera_model == "fisheye") ? fx * 2.61805 : 0.5 * (fx + fy);
            Eigen::Matrix<double, 6, 6> info_cam = Eigen::Matrix<double, 6, 6>::Zero();
            for (int idx : inliers) {
                Eigen::Vector3d X_t(obj_pts[idx].x, obj_pts[idx].y, obj_pts[idx].z);
                Eigen::Vector3d X_q = R_pnp * X_t + t_pnp;
                if (X_q.z() < 0.1) continue;
                Eigen::Matrix<double, 2, 3> Jpi;
                Jpi << f_eff / X_q.z(), 0.0, -f_eff * X_q.x() / (X_q.z() * X_q.z()),
                       0.0, f_eff / X_q.z(), -f_eff * X_q.y() / (X_q.z() * X_q.z());
                Eigen::Matrix<double, 2, 6> J;
                J.block<2, 3>(0, 0) = Jpi * R_pnp;
                J.block<2, 3>(0, 3) = -Jpi * R_pnp * se3_math::skew(X_t);
                info_cam += J.transpose() * J;
            }
            Eigen::Matrix4d T_CS = T_SC.inverse();
            Eigen::Matrix<double, 6, 6> A = Eigen::Matrix<double, 6, 6>::Zero();
            A.block<3, 3>(0, 0) = T_CS.block<3, 3>(0, 0);
            A.block<3, 3>(0, 3) = se3_math::skew(T_CS.block<3, 1>(0, 3)) * T_CS.block<3, 3>(0, 0);
            A.block<3, 3>(3, 3) = T_CS.block<3, 3>(0, 0);
            info_body = A.transpose() * info_cam * A;
        }

        // Odometry relative body pose from Q to T: T_sq_st_odom = T_WS_Q^{-1} * T_WS_T
        Eigen::Matrix4d T_sq_st_odom = kf_q.pose_body.inverse() * kf_t.pose_body;

        // Drift check against odometry
        double trans_diff = (T_sq_st_meas.block<3, 1>(0, 3) - T_sq_st_odom.block<3, 1>(0, 3)).norm();
        Eigen::Matrix3d R_diff = T_sq_st_odom.block<3, 3>(0, 0).transpose() * T_sq_st_meas.block<3, 3>(0, 0);
        double rot_diff_deg = se3_math::logSO3(R_diff).norm() * (180.0 / M_PI);
        double dt = std::abs(kf_q.timestamp - kf_t.timestamp);

        // Quality gating: Mahalanobis distance between the PnP measurement and the odometry prediction under
        // (measurement covariance from the reprojection Jacobian) + (odometry drift growing with sqrt(dt)).
        const int req_inliers = min_inliers;
        Eigen::Matrix<double, 6, 1> xi_od = se3_math::logSE3(T_sq_st_meas.inverse() * T_sq_st_odom);
        const Eigen::Matrix<double, 6, 6> info_reg = info_body + 1e-6 * Eigen::Matrix<double, 6, 6>::Identity();
        Eigen::Matrix<double, 6, 6> cov_meas = (info_scale * info_body + 1e-6 * Eigen::Matrix<double, 6, 6>::Identity()).inverse();
        if (cal_on) {
            // L1: the Jacobian covariance is over-confident exactly when the geometry is weak. Calibrate the translation std
            // against the Jacobian-implied one (sigma_m = exp(a+off) * sigma_J^b, fitted on GT-labelled dev sequences) and
            // inflate the whole covariance by the same scalar, which keeps its anisotropy.
            const Eigen::Matrix<double, 6, 6> cov_unit = info_reg.inverse();
            const double sigma_j = std::sqrt(std::max(1e-12, cov_unit.topLeftCorner<3, 3>().trace()));
            const double lambda = std::exp(2.0 * (cal_a + cal_off)) * std::pow(sigma_j, 2.0 * cal_b - 2.0);
            cov_meas = lambda * cov_unit;
            if (cal_rot != 1.0) {  // S cov S with S = diag(1,1,1,r,r,r): inflates the rotation std and keeps the covariance PSD
                cov_meas.bottomRightCorner<3, 3>() *= cal_rot * cal_rot;
                cov_meas.topRightCorner<3, 3>() *= cal_rot;
                cov_meas.bottomLeftCorner<3, 3>() *= cal_rot;
            }
        }
        Eigen::Matrix<double, 6, 6> cov_drift = Eigen::Matrix<double, 6, 6>::Zero();
        if (gate_mode == 1) {
            // L2: drift covariance grows with the odometry path length between the two keyframes (GT-free)
            const double path_len = std::abs(path_at(kf_q.timestamp) - path_at(kf_t.timestamp));
            for (int k = 0; k < 3; ++k) {
                cov_drift(k, k) = drift_rho_t * drift_rho_t * path_len * path_len + drift_floor_t * drift_floor_t;
                cov_drift(3 + k, 3 + k) = drift_rho_r * drift_rho_r * path_len * path_len + drift_floor_r * drift_floor_r;
            }
        } else {
            for (int k = 0; k < 3; ++k) {
                cov_drift(k, k) = drift_t_rate * drift_t_rate * dt + 0.03 * 0.03;
                cov_drift(3 + k, 3 + k) = drift_r_rate * drift_r_rate * dt + 0.01 * 0.01;
            }
        }
        double d2 = xi_od.transpose() * (cov_meas + cov_drift).inverse() * xi_od;
        bool gate_ok = !use_prior_gating || (d2 <= gate_chi2 && rot_diff_deg <= max_rot_gate_deg);
        if (use_prior_gating && gate_ok && kappa > 0.0) {
            // L3: the loop must be more precise than the odometry drift it is meant to correct
            gate_ok = cov_meas.topLeftCorner<3, 3>().trace() <= kappa * cov_drift.topLeftCorner<3, 3>().trace();
        }
        if (use_prior_gating && gate_ok && min_eig > 0.0) {
            // L1: degenerate PnP geometry
            gate_ok = Eigen::SelfAdjointEigenSolver<Eigen::Matrix<double, 6, 6>>(info_body).eigenvalues()(0) >= min_eig;
        }
        cs.after_pnp();

        std::cout << "  [Diag PnP] Q=" << cand.query_idx << " T=" << cand.train_idx 
                  << " | inl=" << inliers.size() << " (req=" << req_inliers << ")"
                  << " | t_diff=" << trans_diff << "m (d2=" << d2 << ", gate=" << gate_chi2 << ")"
                  << " | r_diff=" << rot_diff_deg << "deg | dt=" << dt << "s" << std::endl;

        // Quality signals (no ground truth needed): reprojection RMS, inlier spatial spread, median inlier depth
        double reproj_rms = 0.0, spread_px = 0.0, med_depth = 0.0;
        {
            std::vector<cv::Point3f> o_in; std::vector<cv::Point2f> i_in;
            for (int idx : inliers) { o_in.push_back(obj_pts[idx]); i_in.push_back(img_pts[idx]); }
            std::vector<cv::Point2f> rp;
            if (camera_model == "fisheye") {
                reproj_rms = -1.0; // not evaluated for the virtual-pinhole fisheye path
            } else if (!o_in.empty()) {
                cv::projectPoints(o_in, rvec, tvec, K, D, rp);
                double ss = 0.0;
                for (size_t k = 0; k < rp.size(); ++k) ss += (rp[k].x - i_in[k].x) * (rp[k].x - i_in[k].x) + (rp[k].y - i_in[k].y) * (rp[k].y - i_in[k].y);
                reproj_rms = std::sqrt(ss / rp.size());
            }
            if (!i_in.empty()) {
                double mx = 0, my = 0, vx = 0, vy = 0;
                for (const auto& p : i_in) { mx += p.x; my += p.y; }
                mx /= i_in.size(); my /= i_in.size();
                for (const auto& p : i_in) { vx += (p.x - mx) * (p.x - mx); vy += (p.y - my) * (p.y - my); }
                spread_px = std::sqrt((vx + vy) / i_in.size());
                std::vector<double> zs; for (const auto& o : o_in) zs.push_back(o.z);
                std::nth_element(zs.begin(), zs.begin() + zs.size() / 2, zs.end());
                med_depth = zs[zs.size() / 2];
            }
        }
        {
            Eigen::Quaterniond q_meas(T_sq_st_meas.block<3, 3>(0, 0));
            std::ostringstream row;
            row << std::setprecision(10) << cand.query_idx << "," << cand.train_idx << "," << inliers.size() << ","
                << obj_pts.size() << "," << trans_diff << "," << rot_diff_deg << "," << dt << "," << cand.similarity << ","
                << (!cheir_fail && static_cast<int>(inliers.size()) >= req_inliers && gate_ok ? 1 : 0) << ","
                << T_sq_st_meas(0, 3) << "," << T_sq_st_meas(1, 3) << "," << T_sq_st_meas(2, 3) << ","
                << q_meas.w() << "," << q_meas.x() << "," << q_meas.y() << "," << q_meas.z() << ","
                << reproj_rms << "," << spread_px << "," << med_depth << "," << d2;
            for (int a = 0; a < 6; ++a) for (int b = a; b < 6; ++b) row << "," << info_body(a, b);
            row << "," << (injected ? 1 : 0);
            pnp_rows.push_back(row.str());
            if (injected) ++injected_total;
        }

        if (cheir_fail) { cs.outcome(k230viz::kCheirality); return; }
        if (static_cast<int>(inliers.size()) < req_inliers) { cs.outcome(k230viz::kFewInliers); return; }

        cs.outcome(k230viz::kGateRejected);
        if (gate_ok) {
            cs.outcome(k230viz::kAccepted);
            if (viz.on) { accepted_kfs.insert(cand.query_idx); accepted_kfs.insert(cand.train_idx); }
            VerifiedConstraint vc;
            vc.d2 = d2;
            vc.query_idx = cand.query_idx;
            vc.train_idx = cand.train_idx;
            vc.T_sq_st = T_sq_st_meas;
            vc.info_pnp = info_body;
            vc.info_cal = cov_meas.inverse();
            vc.cov_meas = cov_meas;
            vc.injected = injected;
            vc.inliers = static_cast<int>(inliers.size());
            vc.similarity = cand.similarity;
            verified_loops.push_back(vc);
            if (injected) ++injected_passed_gate;

            std::cout << "  [Loop Verified] Q=" << cand.query_idx << " -> T=" << cand.train_idx
                      << " | inl=" << vc.inliers << " | sim=" << std::fixed << std::setprecision(3) << cand.similarity
                      << " | t_diff=" << trans_diff << "m | r_diff=" << std::setprecision(1) << rot_diff_deg
                      << "deg | dt=" << std::setprecision(1) << dt << "s" << std::endl;
        }
    };

    // ---------------------------------------------------------------------------------------------------------------
    // --live: follow the EqVIO output while it is written. Only complete CSV lines are consumed. A keyframe is created
    // with the batch pacing rule once odometry 0.05 s past it exists; its descriptor is computed at once, its candidates
    // are chosen among earlier keyframes only, and an accepted loop triggers a PGO over keyframes 0..q. With a backlog
    // (keyframes created while the previous one was still being verified) only the newest keyframe is verified.
    std::map<int, Eigen::Matrix4d> live_delta_at;
    std::vector<std::string> live_rows, live_solve_rows;
    double live_pgo_total = 0.0, live_pgo_max = 0.0;
    int live_solves = 0;
    double live_uptime0 = -1.0;  // /proc/uptime [s] at the origin of live_log.csv times (aligns with the board scripts' clock)
    if (live_mode) {
        struct LiveTail {
            std::string path; std::ifstream f; std::string buf; bool header = false;
            void poll(std::vector<std::string>& out) {
                if (!f.is_open()) { f.open(path); if (!f.is_open()) return; }
                f.clear();
                char tmp[65536];
                while (f.read(tmp, sizeof tmp) || f.gcount() > 0) buf.append(tmp, static_cast<size_t>(f.gcount()));
                f.clear();
                size_t start = 0, pos;
                while ((pos = buf.find('\n', start)) != std::string::npos) {
                    std::string ln = buf.substr(start, pos - start);
                    start = pos + 1;
                    if (!header) { header = true; continue; }
                    if (!ln.empty()) out.push_back(std::move(ln));
                }
                buf.erase(0, start);
            }
        };
        auto split_num = [](const std::string& ln) {
            std::vector<std::string> tok; std::stringstream ss(ln); std::string v;
            while (std::getline(ss, v, ',')) tok.push_back(v);
            return tok;
        };
        LiveTail t_odom{odom_path}, t_feat{feat_path}, t_pts{pts_path};
        NativeSE3PoseGraphOptimizer::kernel = robust_kernel;
        NativeSE3PoseGraphOptimizer::kernel_c2 = robust_c2;
        NativeSE3PoseGraphOptimizer::mm_alpha = mm_alpha_arg;
        Eigen::Matrix<double, 6, 6> odom_info_l = Eigen::Matrix<double, 6, 6>::Zero(), floor_l = Eigen::Matrix<double, 6, 6>::Zero();
        for (int k = 0; k < 3; ++k) {
            odom_info_l(k, k) = 1.0 / (odom_sig_t * odom_sig_t); odom_info_l(3 + k, 3 + k) = 1.0 / (odom_sig_r * odom_sig_r);
            floor_l(k, k) = 1.0 / (0.5 * 0.5); floor_l(3 + k, 3 + k) = 1.0 / (0.2 * 0.2);
        }
        EmbeddedKpuVpr kpu;
        if (!kpu.init(kmodel_path)) return 1;
        std::vector<Eigen::VectorXf> embs;
        std::set<int> lm_final;            // train keyframes whose +-lm_window landmark pool is complete
        std::vector<double> kf_avail;      // wall time [ms since start] at which each keyframe became available
        size_t next_sample = 0;
        double last_kf_t = -1.0, last_data_wall = k230viz::now_ms();
        int last_verified_q = -1000000;
        const double wall0 = k230viz::now_ms();
        { std::ifstream fu("/proc/uptime"); if (fu) fu >> live_uptime0; }
        std::cout << "[Live] origin uptime " << std::fixed << std::setprecision(2) << live_uptime0 << " s" << std::endl;
        while (true) {
            std::vector<std::string> lines;
            t_odom.poll(lines);
            const bool got = !lines.empty();
            for (const auto& ln : lines) {
                auto tok = split_num(ln);
                if (tok.size() < 8) continue;
                try {
                    PoseSample p;
                    p.timestamp = std::stod(tok[0]);
                    if (p.timestamp <= 0.0) continue;
                    p.pos = Eigen::Vector3d(std::stod(tok[1]), std::stod(tok[2]), std::stod(tok[3]));
                    p.rot = Eigen::Quaterniond(std::stod(tok[4]), std::stod(tok[5]), std::stod(tok[6]), std::stod(tok[7]));
                    p.rot.normalize();
                    traj_cum.push_back(full_raw_traj.empty() ? 0.0 : traj_cum.back() + (p.pos - full_raw_traj.back().pos).norm());
                    full_raw_traj.push_back(p);
                } catch (...) {}
            }
            lines.clear(); t_feat.poll(lines);
            for (const auto& ln : lines) {
                auto tok = split_num(ln);
                try { double t = std::stod(tok.at(0));
                      for (size_t k = 1; k + 2 < tok.size(); k += 3) all_features[t][std::stoi(tok[k])] = cv::Point2f(std::stof(tok[k + 1]), std::stof(tok[k + 2])); }
                catch (...) {}
            }
            lines.clear(); t_pts.poll(lines);
            for (const auto& ln : lines) {
                auto tok = split_num(ln);
                try { double t = std::stod(tok.at(0));
                      for (size_t k = 1; k + 3 < tok.size(); k += 4) all_landmarks[t][std::stoi(tok[k])] = Eigen::Vector3d(std::stod(tok[k + 1]), std::stod(tok[k + 2]), std::stod(tok[k + 3])); }
                catch (...) {}
            }
            const double now = k230viz::now_ms();
            if (got) last_data_wall = now;
            const double data_t = full_raw_traj.empty() ? -1.0 : full_raw_traj.back().timestamp;

            const size_t first_new = keyframes.size();
            while (next_sample < full_raw_traj.size() && full_raw_traj[next_sample].timestamp + 0.05 <= data_t) {
                const PoseSample& sample = full_raw_traj[next_sample++];
                if (!(last_kf_t < 0.0 || (sample.timestamp - last_kf_t) >= kf_interval)) continue;
                KeyframeData kf;
                kf.id = static_cast<int>(keyframes.size());
                kf.timestamp = roundDecimals(sample.timestamp, 6);
                kf.pose_body = sample.toMatrix();
                kf.pose_cam = kf.pose_body * T_SC;
                if (!img_map.empty()) {
                    auto it = img_map.lower_bound(sample.timestamp);
                    if (it == img_map.end() || (it != img_map.begin() && sample.timestamp - std::prev(it)->first <= it->first - sample.timestamp)) it = std::prev(it);
                    kf.img_path = img_dir + "/" + it->second;
                }
                auto f0 = all_features.lower_bound(kf.timestamp - 0.05), f1 = all_features.upper_bound(kf.timestamp + 0.05);
                for (auto it = f0; it != f1; ++it) for (const auto& [fid, pt] : it->second) kf.features_2d[fid] = pt;
                attach_landmarks(kf);
                keyframes.push_back(kf);
                kf_avail.push_back(now - wall0);
                last_kf_t = sample.timestamp;
            }

            for (size_t qi = first_new; qi < keyframes.size(); ++qi) {
                const int q = static_cast<int>(qi);
                const double t_start = k230viz::now_ms() - wall0;
                Eigen::MatrixXf e = kpu.computeKeyframeEmbeddings({keyframes[q].img_path});
                embs.push_back(e.rows() == 1 ? Eigen::VectorXf(e.row(0).transpose()) : Eigen::VectorXf());
                const double t_vpr = k230viz::now_ms() - wall0;
                // Drop when busy: a keyframe that waited longer than one keyframe interval is only indexed, never verified.
                const bool dropped = live_drop && (t_start - kf_avail[q]) > kf_interval * 1e3;
                std::vector<CandidateMatch> per_q;
                if (!dropped && embs[q].size() > 0) {
                    std::vector<CandidateMatch> longs, meds;
                    for (int t = 0; t < q; ++t) {
                        if (embs[t].size() != embs[q].size()) continue;
                        double dt = keyframes[q].timestamp - keyframes[t].timestamp;
                        double sv = embs[q].dot(embs[t]);
                        if (dt < min_loop_dt || sv < sim_thresh) continue;
                        CandidateMatch c; c.query_idx = q; c.train_idx = t; c.similarity = roundDecimals(sv, 4); c.delta_t = dt;
                        (dt >= 35.0 ? longs : meds).push_back(c);
                    }
                    auto by_sim = [](const CandidateMatch& a, const CandidateMatch& b) { return a.similarity > b.similarity; };
                    std::sort(longs.begin(), longs.end(), by_sim); std::sort(meds.begin(), meds.end(), by_sim);
                    per_q.assign(longs.begin(), longs.begin() + std::min<size_t>(2, longs.size()));
                    per_q.insert(per_q.end(), meds.begin(), meds.begin() + std::min<size_t>(1, meds.size()));
                    std::stable_sort(per_q.begin(), per_q.end(), by_sim);
                    if (per_q.size() > static_cast<size_t>(causal_per_query)) per_q.resize(causal_per_query);
                    if (!per_q.empty() && q - last_verified_q < causal_stride) per_q.clear();
                    if (!per_q.empty()) last_verified_q = q;
                }
                const size_t n_before = verified_loops.size();
                for (const auto& c : per_q) {
                    if (!lm_final.count(c.train_idx)) {  // complete the landmark pool of the (old) train keyframe
                        keyframes[c.train_idx].landmarks_3d.clear();
                        attach_landmarks(keyframes[c.train_idx]);
                        proj_cache.erase(c.train_idx);
                        lm_final.insert(c.train_idx);
                    }
                    candidates.push_back(c);
                    { const double c0 = k230viz::now_ms(); verify_cand(c); vt_total += k230viz::now_ms() - c0; ++vt_n; }
                }
                double solve_ms = 0.0;
                if (verified_loops.size() > n_before) {
                    std::map<std::pair<int, int>, size_t> best;
                    for (size_t i = 0; i < verified_loops.size(); ++i) {
                        const auto& v = verified_loops[i];
                        auto key = cluster_kf > 1 ? std::make_pair(v.query_idx / cluster_kf, v.train_idx / cluster_kf) : std::make_pair(v.query_idx, v.train_idx);
                        auto it = best.find(key);
                        if (it == best.end() || (cluster_pick == 1 ? v.d2 < verified_loops[it->second].d2 : v.info_pnp.trace() > verified_loops[it->second].info_pnp.trace()))
                            best[key] = i;
                    }
                    std::vector<Eigen::Matrix4d> init_q;
                    for (int k = 0; k <= q; ++k) init_q.push_back(keyframes[k].pose_body);
                    std::vector<NativeSE3Edge> es;
                    for (int k = 0; k < q; ++k) {
                        NativeSE3Edge e; e.i = k; e.j = k + 1;
                        e.T_ij = keyframes[k].pose_body.inverse() * keyframes[k + 1].pose_body; e.info = odom_info_l;
                        es.push_back(e);
                    }
                    for (const auto& kv : best) {
                        const auto& v = verified_loops[kv.second];
                        NativeSE3Edge e; e.i = v.query_idx; e.j = v.train_idx; e.T_ij = v.T_sq_st; e.is_loop = true;
                        if (loop_iso) {
                            e.info = Eigen::Matrix<double, 6, 6>::Zero();
                            for (int k = 0; k < 3; ++k) { e.info(k, k) = 1.0 / (loop_sig_t * loop_sig_t); e.info(3 + k, 3 + k) = 1.0 / (loop_sig_r * loop_sig_r); }
                        } else {
                            e.info = (cal_pgo ? v.info_cal : info_scale * v.info_pnp) + floor_l;
                        }
                        e.info *= v.corr_scale;
                        es.push_back(e);
                    }
                    const double s0 = k230viz::now_ms();
                    auto res = NativeSE3PoseGraphOptimizer::optimize(init_q, es, pgo_iters);
                    solve_ms = k230viz::now_ms() - s0;
                    live_pgo_total += solve_ms; live_pgo_max = std::max(live_pgo_max, solve_ms); ++live_solves;
                    const bool ok = res.second.second < res.second.first;
                    if (ok) live_delta_at[q] = res.first[q] * keyframes[q].pose_body.inverse();
                    if (ok && viz.on)   // whole optimized prefix, so a viewer can redraw the corrected trajectory after each solve
                        for (int k = 0; k <= q; ++k) {
                            const Eigen::Matrix4d& P = res.first[k];
                            const Eigen::Quaterniond qq(Eigen::Matrix3d(P.block<3, 3>(0, 0)));
                            viz.solve_poses.push_back({double(q), double(k), P(0, 3), P(1, 3), P(2, 3), qq.x(), qq.y(), qq.z(), qq.w()});
                        }
                    std::ostringstream r;
                    r << q << "," << keyframes[q].timestamp << "," << best.size() << "," << solve_ms << "," << (ok ? 1 : 0);
                    live_solve_rows.push_back(r.str());
                }
                const double t_done = k230viz::now_ms() - wall0;
                std::ostringstream r;
                r << std::setprecision(17) << q << "," << keyframes[q].timestamp << "," << std::setprecision(6) << kf_avail[q] << "," << t_start << ","
                  << t_vpr << "," << t_done << "," << (dropped ? 1 : 0) << "," << per_q.size() << "," << (verified_loops.size() - n_before) << "," << solve_ms;
                live_rows.push_back(r.str());
            }

            const bool done = !live_done.empty() && std::filesystem::exists(live_done);
            if (!got && (done || now - last_data_wall > live_idle_s * 1e3)) {
                if (done) {  // drain the last lines EqVIO flushed before exiting
                    std::vector<std::string> rest; t_odom.poll(rest);
                    if (!rest.empty()) continue;
                }
                break;
            }
            if (!got) std::this_thread::sleep_for(std::chrono::milliseconds(20));
        }
        std::cout << "[Live] " << full_raw_traj.size() << " poses, " << keyframes.size() << " keyframes, " << candidates.size()
                  << " candidates, " << verified_loops.size() << " verified loops, " << live_solves << " PGO solves." << std::endl;
        if (full_raw_traj.empty() || keyframes.empty()) { std::cerr << "[Error] Live mode received no odometry." << std::endl; return 1; }
        if (viz.on && !embs.empty()) {  // descriptors and similarity of the live run, filled after the timed loop
            const int n = static_cast<int>(embs.size()), dim = static_cast<int>(embs[0].size());
            viz.sim_n = n;
            viz.embeddings.assign(static_cast<size_t>(n) * dim, 0.f);
            viz.similarity.assign(static_cast<size_t>(n) * n, 0.f);
            for (int r = 0; r < n; ++r) {
                if (embs[r].size() != dim) continue;
                for (int c = 0; c < dim; ++c) viz.embeddings[static_cast<size_t>(r) * dim + c] = embs[r](c);
                for (int c = 0; c < n; ++c)
                    if (embs[c].size() == dim) viz.similarity[static_cast<size_t>(r) * n + c] = embs[r].dot(embs[c]);
            }
        }
    } else {
        for (const auto& cand : candidates) { const double c0 = k230viz::now_ms(); verify_cand(cand); vt_total += k230viz::now_ms() - c0; ++vt_n; }
    }

    if (vt_n > 0)
        std::cout << "[Verify timing] " << vt_n << " candidates, mean ms: orb " << vt_orb / vt_n << ", match " << vt_match / vt_n
                  << ", tri+assoc " << vt_assoc / vt_n << ", pnp+rest " << (vt_total - vt_orb - vt_match - vt_assoc) / vt_n
                  << ", total " << vt_total / vt_n << std::endl;
    const std::vector<VerifiedConstraint> verified_all = verified_loops;  // before decimation: replayed per prefix in --causal mode
    // Neighbouring keyframes observe the same place with correlated errors: keep the strongest loop per cluster pair.
    if (cluster_kf > 1 && !verified_loops.empty()) {
        std::map<std::pair<int, int>, size_t> best;
        for (size_t i = 0; i < verified_loops.size(); ++i) {
            auto key = std::make_pair(verified_loops[i].query_idx / cluster_kf, verified_loops[i].train_idx / cluster_kf);
            auto it = best.find(key);
            bool better = (it == best.end()) ||
                (cluster_pick == 1 ? verified_loops[i].d2 < verified_loops[it->second].d2
                                   : verified_loops[i].info_pnp.trace() > verified_loops[it->second].info_pnp.trace());
            if (better) best[key] = i;
        }
        std::vector<VerifiedConstraint> kept;
        for (const auto& kv : best) kept.push_back(verified_loops[kv.second]);
        std::sort(kept.begin(), kept.end(), [](const VerifiedConstraint& a, const VerifiedConstraint& b) { return a.query_idx < b.query_idx; });
        std::cout << "  [Cluster] " << verified_loops.size() << " verified loops -> " << kept.size() << " after keeping one per " << cluster_kf << "-keyframe cluster pair." << std::endl;
        verified_loops = std::move(kept);
    }

    if (!diag_drop.empty()) {
        std::vector<VerifiedConstraint> kept;
        for (const auto& vl : verified_loops)
            if (!diag_drop.count({vl.query_idx, vl.train_idx})) kept.push_back(vl);
        std::cout << "  [Diag] dropped " << (verified_loops.size() - kept.size()) << " loops" << std::endl;
        verified_loops = std::move(kept);
    }

    if (!oracle_loops_csv.empty()) {
        // Ceiling analysis only: loops built from ground truth by the analysis script. They bypass candidates, PnP and the gate, and carry the
        // information given in the file, so what is measured is the best a pose graph with these loops could do.
        if (oracle_only) verified_loops.clear();
        std::ifstream f_or(oracle_loops_csv);
        std::string or_line;
        std::getline(f_or, or_line);  // header
        int n_or = 0;
        while (std::getline(f_or, or_line)) {
            std::stringstream ss(or_line);
            std::string tok;
            std::vector<double> v;
            while (std::getline(ss, tok, ',')) v.push_back(std::stod(tok));
            if (v.size() < 11) continue;
            VerifiedConstraint vc;
            vc.query_idx = static_cast<int>(v[0]);
            vc.train_idx = static_cast<int>(v[1]);
            vc.T_sq_st.block<3, 3>(0, 0) = Eigen::Quaterniond(v[5], v[6], v[7], v[8]).normalized().toRotationMatrix();
            vc.T_sq_st.block<3, 1>(0, 3) = Eigen::Vector3d(v[2], v[3], v[4]);
            Eigen::Matrix<double, 6, 6> info = Eigen::Matrix<double, 6, 6>::Zero();
            for (int k = 0; k < 3; ++k) { info(k, k) = 1.0 / (v[9] * v[9]); info(3 + k, 3 + k) = 1.0 / (v[10] * v[10]); }
            vc.info_pnp = info;
            vc.info_cal = info;
            vc.cov_meas = info.inverse();
            vc.inliers = 99;
            vc.similarity = 1.0;
            verified_loops.push_back(vc);
            ++n_or;
        }
        oracle_added = n_or;
        std::cout << "[Diag] oracle loops: " << n_or << " added" << (oracle_only ? " (PnP loops dropped)" : "") << std::endl;
    }

    if (decorr_window > 0) {
        // Neighbouring loops come from the same revisit "pass": their PnP errors (landmark depth, viewpoint bias) are shared, so
        // counting each as independent evidence overweights the family against the odometry. Discount by the family size.
        for (auto& a : verified_loops) {
            int n = 0;
            for (const auto& b : verified_loops)
                if (std::abs(a.query_idx - b.query_idx) <= decorr_window && std::abs(a.train_idx - b.train_idx) <= decorr_window) ++n;
            a.corr_scale = 1.0 / std::max(1, n);
        }
    }

    if (viz.on) {
        for (const auto& vl : verified_loops)
            viz.final_loops.push_back({vl.query_idx, vl.train_idx, vl.inliers, vl.d2, vl.similarity, vl.info_pnp.trace()});
        for (int kf_i : accepted_kfs) {
            auto it = orb_cache.find(kf_i);
            if (it == orb_cache.end()) continue;
            for (const auto& kp : it->second.first)
                viz.keypts.push_back({kf_i, kp.pt.x, kp.pt.y, kp.size, kp.angle, kp.response, kp.octave});
        }
    }
    viz.end(st_verify);
    auto t_verify_end = std::chrono::steady_clock::now();
    double verify_time_ms = std::chrono::duration<double, std::milli>(t_verify_end - t_verify_start).count();

    std::cout << "[Step 4] Geometric Verification complete in " << verify_time_ms << " ms. Verified "
              << verified_loops.size() << " robust metric loop closures." << std::endl;

    auto st_pgo = viz.begin("pgo");
    // 5. Build Pose Graph and Optimize (Nodes = Body Poses T_WS)
    std::vector<Eigen::Matrix4d> initial_poses;
    for (const auto& kf : keyframes) initial_poses.push_back(kf.pose_body);

    // Odometry edges between consecutive keyframes
    std::vector<NativeSE3Edge> odom_edges;
    Eigen::Matrix<double, 6, 6> odom_info = Eigen::Matrix<double, 6, 6>::Zero();
    for (int k = 0; k < 3; ++k) {
        odom_info(k, k) = 1.0 / (odom_sig_t * odom_sig_t);
        odom_info(3 + k, 3 + k) = 1.0 / (odom_sig_r * odom_sig_r);
    }
    for (size_t i = 0; i + 1 < keyframes.size(); ++i) {
        NativeSE3Edge e;
        e.i = static_cast<int>(i);
        e.j = static_cast<int>(i + 1);
        e.T_ij = keyframes[i].pose_body.inverse() * keyframes[i + 1].pose_body;
        e.info = odom_info;
        e.is_loop = false;
        odom_edges.push_back(e);
    }

    // Odometry relative covariance between two keyframes from the travelled path length (the L2 drift model).
    auto odom_cov = [&](int ka, int kb) {
        const double len = std::abs(path_at(keyframes[ka].timestamp) - path_at(keyframes[kb].timestamp));
        Eigen::Matrix<double, 6, 6> C = Eigen::Matrix<double, 6, 6>::Zero();
        for (int k = 0; k < 3; ++k) {
            C(k, k) = drift_rho_t * drift_rho_t * len * len + drift_floor_t * drift_floor_t;
            C(3 + k, 3 + k) = drift_rho_r * drift_rho_r * len * len + drift_floor_r * drift_floor_r;
        }
        return C;
    };

    // L4: pairwise consistency maximisation (Mangelson et al. 2018). Loops a and b close the cycle
    // q_a -Z_a-> t_a -odom-> t_b -Z_b^-1-> q_b -odom-> q_a; both are kept only if the cycle residual is consistent with the
    // summed covariances. The largest mutually consistent set is retained (exact max clique, node-capped).
    int pcm_removed = 0;
    if (pcm_chi2 > 0.0 && verified_loops.size() > 1) {
        const int n = static_cast<int>(verified_loops.size());
        std::vector<std::vector<char>> adj(n, std::vector<char>(n, 0));
        for (int a = 0; a < n; ++a) {
            adj[a][a] = 1;
            for (int b = a + 1; b < n; ++b) {
                const auto& A = verified_loops[a];
                const auto& B = verified_loops[b];
                const Eigen::Matrix4d O_t = keyframes[A.train_idx].pose_body.inverse() * keyframes[B.train_idx].pose_body;
                const Eigen::Matrix4d O_q = keyframes[B.query_idx].pose_body.inverse() * keyframes[A.query_idx].pose_body;
                const Eigen::Matrix<double, 6, 1> xi = se3_math::logSE3(A.T_sq_st * O_t * B.T_sq_st.inverse() * O_q);
                const Eigen::Matrix<double, 6, 6> S = A.cov_meas + B.cov_meas + odom_cov(A.train_idx, B.train_idx) + odom_cov(B.query_idx, A.query_idx);
                const double c2 = xi.transpose() * S.inverse() * xi;
                adj[a][b] = adj[b][a] = (c2 <= pcm_chi2) ? 1 : 0;
            }
        }
        std::vector<int> best;
        double best_score = -1e300;
        long visited = 0;
        std::function<void(std::vector<int>&, std::vector<int>, std::vector<int>)> bk =
            [&](std::vector<int>& R, std::vector<int> P, std::vector<int> X) {
                if (++visited > 200000) return;
                if (P.empty() && X.empty()) {
                    double sc = 0.0;
                    for (int v : R) sc -= verified_loops[v].d2;
                    if (R.size() > best.size() || (R.size() == best.size() && sc > best_score)) { best = R; best_score = sc; }
                    return;
                }
                int pivot = -1, pivot_deg = -1;  // pivot with most neighbours in P
                for (int u : P) { int d = 0; for (int w : P) d += adj[u][w]; if (d > pivot_deg) { pivot_deg = d; pivot = u; } }
                for (int u : X) { int d = 0; for (int w : P) d += adj[u][w]; if (d > pivot_deg) { pivot_deg = d; pivot = u; } }
                std::vector<int> cand;
                for (int v : P) if (!adj[pivot][v]) cand.push_back(v);
                for (int v : cand) {
                    std::vector<int> P2, X2;
                    for (int w : P) if (adj[v][w] && w != v) P2.push_back(w);
                    for (int w : X) if (adj[v][w] && w != v) X2.push_back(w);
                    R.push_back(v);
                    bk(R, P2, X2);
                    R.pop_back();
                    P.erase(std::find(P.begin(), P.end(), v));
                    X.push_back(v);
                }
            };
        std::vector<int> R, P(n), X;
        std::iota(P.begin(), P.end(), 0);
        bk(R, P, X);
        if (!best.empty() && static_cast<int>(best.size()) < n) {
            std::sort(best.begin(), best.end());
            std::vector<VerifiedConstraint> kept;
            for (int v : best) kept.push_back(verified_loops[v]);
            pcm_removed = n - static_cast<int>(kept.size());
            std::cout << "  [PCM] kept " << kept.size() << " of " << n << " loops (max consistent set)." << std::endl;
            verified_loops = std::move(kept);
        }
    }

    // Loop closure edges (i = query_idx, j = train_idx, T_ij = T_sq_st_meas)
    // Loop weight: PnP reprojection information (scaled to the effective pixel noise), floored so weak directions stay bounded.
    Eigen::Matrix<double, 6, 6> loop_floor = Eigen::Matrix<double, 6, 6>::Zero();
    for (int k = 0; k < 3; ++k) { loop_floor(k, k) = 1.0 / (0.5 * 0.5); loop_floor(3 + k, 3 + k) = 1.0 / (0.2 * 0.2); }
    auto build_edges = [&](const std::vector<VerifiedConstraint>& loops) {
        std::vector<NativeSE3Edge> es = odom_edges;
        for (const auto& vl : loops) {
            NativeSE3Edge e;
            e.i = vl.query_idx;
            e.j = vl.train_idx;
            e.T_ij = vl.T_sq_st;
            if (loop_iso) {
                e.info = Eigen::Matrix<double, 6, 6>::Zero();
                for (int k = 0; k < 3; ++k) {
                    e.info(k, k) = 1.0 / (loop_sig_t * loop_sig_t);
                    e.info(3 + k, 3 + k) = 1.0 / (loop_sig_r * loop_sig_r);
                }
            } else {
                e.info = (cal_pgo ? vl.info_cal : info_scale * vl.info_pnp) + loop_floor;
            }
            e.info *= vl.corr_scale;
            e.is_loop = true;
            es.push_back(e);
        }
        return es;
    };

    NativeSE3PoseGraphOptimizer::iter_log = viz.on ? &viz.pgo_iters : nullptr;
    NativeSE3PoseGraphOptimizer::kernel = robust_kernel;
    NativeSE3PoseGraphOptimizer::kernel_c2 = robust_c2;
    NativeSE3PoseGraphOptimizer::mm_alpha = mm_alpha_arg;
    auto solve = [&](const std::vector<NativeSE3Edge>& es) {
        if (pgo_mode == "window" || pgo_mode == "sliding_window")
            return NativeSE3PoseGraphOptimizer::optimizeSlidingWindow(initial_poses, es, pgo_window, pgo_iters);
        if (robust_kernel == 3) return NativeSE3PoseGraphOptimizer::optimizeGNC(initial_poses, es, pgo_iters);
        return NativeSE3PoseGraphOptimizer::optimize(initial_poses, es, pgo_iters);
    };

    auto t_pgo_start = std::chrono::steady_clock::now();
    std::vector<VerifiedConstraint> active_loops = verified_loops;
    std::vector<NativeSE3Edge> edges = build_edges(active_loops);
    std::pair<std::vector<Eigen::Matrix4d>, std::pair<double, double>> pgo_res = solve(edges);

    // L5: causal post-PGO supervisor (replaces the ground-truth SafePGO oracle). The optimised graph is tested without GT:
    // (a) any loop edge with chi2 > sup_loop_chi2 is inconsistent with the rest of the graph; (b) the odometry must not be
    // deformed beyond what its drift model allows (mean chi2 per DoF over any 10-edge window <= sup_win_chi2). On a failure
    // the worst loop is dropped and the graph re-solved; with no loops left the raw odometry is kept (rollback).
    int sup_removed = 0;
    bool sup_rollback = false;
    if ((sup_loop_chi2 > 0.0 || sup_win_chi2 > 0.0) && !active_loops.empty()) {
        constexpr double kEdgeFloorT = 0.005, kEdgeFloorR = 0.002;  // per-edge odometry noise floors [m, rad]
        constexpr int kWin = 10;
        while (!active_loops.empty()) {
            const auto& P = pgo_res.first;
            int worst = -1;
            double worst_chi2 = 0.0;
            for (size_t l = 0; l < active_loops.size(); ++l) {
                const NativeSE3Edge& e = edges[odom_edges.size() + l];
                const Eigen::Matrix<double, 6, 1> xi = se3_math::logSE3(e.T_ij.inverse() * P[e.i].inverse() * P[e.j]);
                const double c2 = xi.transpose() * e.info * xi;
                if (c2 > worst_chi2) { worst_chi2 = c2; worst = static_cast<int>(l); }
            }
            double win_max = 0.0;
            if (sup_win_chi2 > 0.0) {
                std::vector<double> c(odom_edges.size());
                for (size_t i = 0; i < odom_edges.size(); ++i) {
                    const Eigen::Matrix4d O_hat = P[i].inverse() * P[i + 1];
                    const Eigen::Matrix<double, 6, 1> xi = se3_math::logSE3(odom_edges[i].T_ij.inverse() * O_hat);
                    const double len = (keyframes[i + 1].pose_body.block<3, 1>(0, 3) - keyframes[i].pose_body.block<3, 1>(0, 3)).norm();
                    double c2 = 0.0;
                    for (int k = 0; k < 3; ++k) {
                        c2 += xi(k) * xi(k) / (drift_rho_t * drift_rho_t * len * len + kEdgeFloorT * kEdgeFloorT);
                        c2 += xi(3 + k) * xi(3 + k) / (drift_rho_r * drift_rho_r * len * len + kEdgeFloorR * kEdgeFloorR);
                    }
                    c[i] = c2 / 6.0;
                }
                double run = 0.0;
                for (size_t i = 0; i < c.size(); ++i) {
                    run += c[i];
                    if (i >= static_cast<size_t>(kWin)) run -= c[i - kWin];
                    if (i + 1 >= static_cast<size_t>(kWin)) win_max = std::max(win_max, run / kWin);
                }
            }
            const bool trig = (sup_loop_chi2 > 0.0 && worst_chi2 > sup_loop_chi2) || (sup_win_chi2 > 0.0 && win_max > sup_win_chi2);
            if (!trig) break;
            std::cout << "  [Supervisor] loop chi2 max " << worst_chi2 << ", odometry window " << win_max << " -> dropping loop Q="
                      << active_loops[worst].query_idx << " T=" << active_loops[worst].train_idx << std::endl;
            active_loops.erase(active_loops.begin() + worst);
            ++sup_removed;
            edges = build_edges(active_loops);
            if (active_loops.empty()) { sup_rollback = true; break; }
            pgo_res = solve(edges);
        }
        if (sup_rollback) pgo_res = {initial_poses, {0.0, 0.0}};
    }
    int injected_final = 0;
    for (const auto& l : active_loops) injected_final += l.injected ? 1 : 0;
    auto [opt_poses, err_pair] = pgo_res;
    auto t_pgo_end = std::chrono::steady_clock::now();
    double pgo_time_ms = std::chrono::duration<double, std::milli>(t_pgo_end - t_pgo_start).count();

    bool pgo_accepted = (err_pair.second < err_pair.first);
    if (!pgo_accepted) {
        std::cout << "  [PGO] Optimization did not reduce graph error (" << err_pair.first 
                  << " -> " << err_pair.second << "). Retaining open-loop odometry." << std::endl;
        opt_poses = initial_poses;
    } else {
        std::cout << "[Step 5] SE(3) Pose Graph Optimization (" << pgo_mode << ") complete in " << pgo_time_ms << " ms." << std::endl;
        std::cout << "         Initial Error: " << err_pair.first << " -> Final Error: " << err_pair.second << std::endl;
    }

    // Online replay (--causal): every keyframe q that brings a new loop triggers a PGO over keyframes 0..q with the loops known
    // at q (decimated within that prefix). The correction of keyframe q is then applied to all later raw poses, as a
    // drift correction, until the next solve. Verification is per pair and uses only keyframes <= q, so the replay is causal.
    std::vector<PoseSample> online_traj;
    std::vector<std::string> online_rows;
    double online_pgo_ms_total = 0.0, online_pgo_ms_max = 0.0;
    int online_solves = 0;
    if (causal_per_query > 0) {
        std::map<int, Eigen::Matrix4d> delta_at = live_delta_at;  // keyframe of the solve -> correction of that keyframe
        std::set<int> trigger;
        if (live_mode) { online_rows = live_solve_rows; online_solves = live_solves; online_pgo_ms_total = live_pgo_total; online_pgo_ms_max = live_pgo_max; }
        else for (const auto& v : verified_all) trigger.insert(v.query_idx);
        for (int q : trigger) {
            std::map<std::pair<int, int>, size_t> best;
            for (size_t i = 0; i < verified_all.size(); ++i) {
                const auto& v = verified_all[i];
                if (v.query_idx > q) continue;
                auto key = cluster_kf > 1 ? std::make_pair(v.query_idx / cluster_kf, v.train_idx / cluster_kf) : std::make_pair(v.query_idx, v.train_idx);
                auto it = best.find(key);
                bool better = (it == best.end()) ||
                    (cluster_pick == 1 ? v.d2 < verified_all[it->second].d2 : v.info_pnp.trace() > verified_all[it->second].info_pnp.trace());
                if (better) best[key] = i;
            }
            std::vector<VerifiedConstraint> loops_q;
            for (const auto& kv : best) loops_q.push_back(verified_all[kv.second]);
            std::vector<Eigen::Matrix4d> init_q(initial_poses.begin(), initial_poses.begin() + q + 1);
            std::vector<NativeSE3Edge> es;
            for (const auto& e : build_edges(loops_q))
                if (e.i <= q && e.j <= q) es.push_back(e);
            auto t0 = std::chrono::steady_clock::now();
            auto res = NativeSE3PoseGraphOptimizer::optimize(init_q, es, pgo_iters);
            double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            online_pgo_ms_total += ms; online_pgo_ms_max = std::max(online_pgo_ms_max, ms); ++online_solves;
            bool ok = res.second.second < res.second.first;
            if (ok) delta_at[q] = res.first[q] * initial_poses[q].inverse();
            std::ostringstream row;
            row << q << "," << keyframes[q].timestamp << "," << loops_q.size() << "," << ms << "," << (ok ? 1 : 0);
            online_rows.push_back(row.str());
        }
        size_t kf_i = 0;
        for (const auto& s : full_raw_traj) {
            while (kf_i + 1 < keyframes.size() && keyframes[kf_i + 1].timestamp <= s.timestamp) ++kf_i;
            Eigen::Matrix4d D = Eigen::Matrix4d::Identity();
            auto it = delta_at.upper_bound(static_cast<int>(kf_i) - online_latency_kf);
            if (it != delta_at.begin()) D = std::prev(it)->second;
            online_traj.push_back(PoseSample::fromMatrix(s.timestamp, D * s.toMatrix()));
        }
        std::cout << "[Online] " << online_solves << " incremental PGO solves, mean " << (online_solves ? online_pgo_ms_total / online_solves : 0.0)
                  << " ms, max " << online_pgo_ms_max << " ms." << std::endl;
    }

    viz.end(st_pgo);
    auto st_eval = viz.begin("correction_eval");
    // 6. Interpolate Corrections Across Entire Raw Body Trajectory
    std::vector<PoseSample> full_corrected_traj;
    size_t cur_kf_idx = 0;

    for (const auto& s : full_raw_traj) {
        while (cur_kf_idx + 1 < keyframes.size() &&
               keyframes[cur_kf_idx + 1].timestamp <= s.timestamp) {
            cur_kf_idx++;
        }

        Eigen::Matrix4d T_orig = keyframes[cur_kf_idx].pose_body;
        Eigen::Matrix4d T_opt = opt_poses[cur_kf_idx];
        Eigen::Matrix4d Delta_T = T_opt * T_orig.inverse();

        Eigen::Matrix4d T_cur = s.toMatrix();
        Eigen::Matrix4d T_corr = Delta_T * T_cur;

        full_corrected_traj.push_back(PoseSample::fromMatrix(s.timestamp, T_corr));
    }

    // 7. Load Ground Truth & Evaluate ATE RMSE (Body Frame to Body Ground Truth)
    double ate_before = -1.0;
    double ate_after = -1.0;
    double ate_gain_pct = 0.0;
    bool safepgo_triggered = false;

    std::vector<PoseSample> gt_traj;
    if (!gt_csv.empty()) {
        std::ifstream f_gt(gt_csv);
        if (f_gt.is_open()) {
            while (std::getline(f_gt, line)) {
                if (line.empty() || line[0] == '#') continue;
                std::stringstream ss(line);
                std::string val;
                std::vector<double> cols;
                while (std::getline(ss, val, ',')) {
                    try { cols.push_back(std::stod(val)); } catch (...) {}
                }
                if (cols.size() >= 8) {
                    PoseSample g;
                    g.timestamp = (cols[0] > 1e12) ? cols[0] * 1e-9 : cols[0];
                    g.pos = Eigen::Vector3d(cols[1], cols[2], cols[3]);
                    g.rot = Eigen::Quaterniond(cols[4], cols[5], cols[6], cols[7]);
                    g.rot.normalize();
                    gt_traj.push_back(g);
                }
            }
        }
    }

    if (!gt_traj.empty()) {
        ate_before = computeHornATE(full_raw_traj, gt_traj);
        ate_after = computeHornATE(full_corrected_traj, gt_traj);

        // SafePGO Zero-Degradation Supervisor
        if (use_safepgo && ate_after > ate_before && ate_before > 0.0) {
            std::cout << "[SafePGO] Safeguard activated: PGO ATE (" << ate_after 
                      << " m) degraded baseline (" << ate_before << " m)." << std::endl;
            std::cout << "[SafePGO] Restoring raw EqVIO odometry trajectory to guarantee non-degradation floor (+0.00%)." << std::endl;
            full_corrected_traj = full_raw_traj;
            ate_after = ate_before;
            safepgo_triggered = true;
        }

        if (ate_before > 0.0 && ate_after > 0.0) {
            ate_gain_pct = (ate_before - ate_after) / ate_before * 100.0;
        }
        std::cout << "[Step 6] Trajectory Accuracy Evaluation (ATE RMSE vs Ground Truth):" << std::endl;
        std::cout << "         • Baseline ATE (EqVIO Odometry) : " << ate_before << " m" << std::endl;
        std::cout << "         • Proposed ATE (With Closed-Loop): " << ate_after << " m" << std::endl;
        std::cout << "         • Trajectory Error Reduction    : " << (ate_gain_pct >= 0 ? "+" : "")
                  << ate_gain_pct << " %" << (safepgo_triggered ? " (SafePGO Floor Activated)" : "") << std::endl;
    }

    viz.end(st_eval);
    // 8. Save Trajectories in TUM Format & Metrics JSON
    system(("mkdir -p " + out_dir).c_str());

    {   // Per-loop PnP results + keyframe odometry poses, for offline accuracy analysis against ground truth
        std::ofstream f_pnp(out_dir + "/pnp_diag.csv");
        f_pnp << "query_idx,train_idx,inliers,obj_pts,t_diff,r_diff_deg,dt,similarity,accepted,tx,ty,tz,qw,qx,qy,qz,reproj_rms,spread_px,med_depth,d2"; for (int a = 0; a < 6; ++a) for (int b = a; b < 6; ++b) f_pnp << ",I" << a << b; f_pnp << ",injected\n";
        for (const auto& r : pnp_rows) f_pnp << r << "\n";
        // Loops that actually entered the final pose graph (after gate, clustering, PCM and supervisor)
        std::ofstream f_loops(out_dir + "/loops_final.csv");
        f_loops << "query_idx,train_idx,inliers,similarity,d2,injected\n";
        for (const auto& l : active_loops)
            f_loops << l.query_idx << "," << l.train_idx << "," << l.inliers << "," << l.similarity << "," << l.d2 << "," << (l.injected ? 1 : 0) << "\n";
        std::ofstream f_kf(out_dir + "/keyframes.csv");
        f_kf << "id,timestamp,tx,ty,tz,qw,qx,qy,qz,opt_tx,opt_ty,opt_tz\n";
        for (const auto& kf : keyframes) {
            Eigen::Quaterniond q(kf.pose_body.block<3, 3>(0, 0));
            const Eigen::Matrix4d& To = opt_poses[kf.id];
            f_kf << std::fixed << std::setprecision(9) << kf.id << "," << kf.timestamp << "," << kf.pose_body(0, 3) << "," << kf.pose_body(1, 3) << ","
                 << kf.pose_body(2, 3) << "," << q.w() << "," << q.x() << "," << q.y() << "," << q.z() << ","
                 << To(0, 3) << "," << To(1, 3) << "," << To(2, 3) << "\n";
        }
    }

    {
        std::ofstream f_tri(out_dir + "/tri_diag.csv");
        f_tri << "kf_idx,matches,valid,baseline_m,rot_deg,med_depth,companion\n";
        for (const auto& r : tri_rows) f_tri << r << "\n";
    }

    {   // Candidate list actually used, for parity checks against the Python/host pipeline
        std::ofstream f_cand_csv(out_dir + "/vpr_candidates.csv");
        f_cand_csv << "query_idx,train_idx,similarity,delta_t\n";
        for (const auto& c : candidates) {
            f_cand_csv << c.query_idx << "," << c.train_idx << "," << c.similarity << "," << c.delta_t << "\n";
        }
    }

    auto save_tum =[](const std::vector<PoseSample>& traj, const std::string& path) {
        std::ofstream f(path);
        f << std::fixed << std::setprecision(6);
        for (const auto& p : traj) {
            f << p.timestamp << " "
              << p.pos.x() << " " << p.pos.y() << " " << p.pos.z() << " "
              << p.rot.x() << " " << p.rot.y() << " " << p.rot.z() << " " << p.rot.w() << "\n";
        }
    };

    save_tum(full_raw_traj, out_dir + "/trajectory_raw.tum");
    save_tum(full_corrected_traj, out_dir + "/trajectory_corrected.tum");
    if (causal_per_query > 0) {
        save_tum(online_traj, out_dir + "/trajectory_online.tum");
        std::ofstream f_on(out_dir + "/online_solves.csv");
        f_on << "query_kf,timestamp,loops,pgo_ms,accepted\n";
        for (const auto& r : online_rows) f_on << r << "\n";
    }
    if (live_mode) {
        std::ofstream f_lv(out_dir + "/live_log.csv");
        f_lv << "kf,timestamp,avail_ms,start_ms,vpr_done_ms,done_ms,dropped,candidates,accepted,pgo_ms\n";
        for (const auto& r : live_rows) f_lv << r << "\n";
    }

    const double wall_total_ms = k230viz::now_ms() - run_wall0;  // pipeline only: the viz dump is written afterwards
    const double cpu_total_ms = k230viz::cpu_ms() - run_cpu0;
    const long peak_rss_kb = k230viz::read_mem().hwm_kb;
    std::ofstream f_json(out_dir + "/metrics.json");
    f_json << "{\n"
           << "  \"raw_frames\": " << full_raw_traj.size() << ",\n"
           << "  \"keyframes\": " << keyframes.size() << ",\n"
           << "  \"candidate_loops\": " << candidates.size() << ",\n"
           << "  \"verified_loops\": " << verified_loops.size() << ",\n"
           << "  \"verify_time_ms\": " << verify_time_ms << ",\n"
           << "  \"pgo_mode\": \"" << pgo_mode << "\",\n"
           << "  \"pgo_time_ms\": " << pgo_time_ms << ",\n"
           << "  \"pgo_initial_error\": " << err_pair.first << ",\n"
           << "  \"pgo_final_error\": " << err_pair.second << ",\n"
           << "  \"ate_rmse_before_m\": " << ate_before << ",\n"
           << "  \"ate_rmse_after_m\": " << ate_after << ",\n"
           << "  \"ate_gain_pct\": " << ate_gain_pct << ",\n"
           << "  \"causal_per_query\": " << causal_per_query << ",\n"
           << "  \"online_latency_kf\": " << online_latency_kf << ",\n"
           << "  \"causal_stride\": " << causal_stride << ",\n"
           << "  \"live_uptime0_s\": " << live_uptime0 << ",\n"
           << "  \"verify_n\": " << vt_n << ",\n"
           << "  \"verify_ms_orb\": " << vt_orb << ",\n"
           << "  \"verify_ms_match\": " << vt_match << ",\n"
           << "  \"verify_ms_assoc\": " << vt_assoc << ",\n"
           << "  \"verify_ms_total\": " << vt_total << ",\n"
           << "  \"online_solves\": " << online_solves << ",\n"
           << "  \"online_pgo_ms_total\": " << online_pgo_ms_total << ",\n"
           << "  \"online_pgo_ms_max\": " << online_pgo_ms_max << ",\n"
           << "  \"safepgo_enabled\": " << (use_safepgo ? "true" : "false") << ",\n"
           << "  \"prior_gating_enabled\": " << (use_prior_gating ? "true" : "false") << ",\n"
           << "  \"gate_mode\": " << gate_mode << ", \"drift_rho_t\": " << drift_rho_t << ", \"drift_rho_r\": " << drift_rho_r
           << ", \"drift_floor_t\": " << drift_floor_t << ", \"drift_floor_r\": " << drift_floor_r << ",\n"
           << "  \"cal_on\": " << (cal_on ? "true" : "false") << ", \"cal_a\": " << cal_a << ", \"cal_b\": " << cal_b
           << ", \"cal_off\": " << cal_off << ", \"cal_rot\": " << cal_rot << ", \"cal_pgo\": " << (cal_pgo ? "true" : "false") << ", \"kappa\": " << kappa
           << ", \"min_eig\": " << min_eig << ", \"gate_chi2\": " << gate_chi2 << ",\n"
           << "  \"pcm_chi2\": " << pcm_chi2 << ", \"pcm_removed\": " << pcm_removed << ", \"sup_loop_chi2\": " << sup_loop_chi2
           << ", \"sup_win_chi2\": " << sup_win_chi2 << ", \"sup_removed\": " << sup_removed << ", \"sup_rollback\": "
           << (sup_rollback ? "true" : "false") << ", \"loops_final\": " << active_loops.size() << ", \"robust_kernel\": " << robust_kernel
           << ", \"robust_c2\": " << robust_c2 << ", \"mm_alpha\": " << mm_alpha_arg << ",\n"
           << "  \"ransac_seed\": " << ransac_seed << ",\n"
           << "  \"pnp_front\": " << pnp_front << ",\n"
           << "  \"cheir_frac\": " << cheir_frac << ", \"min_inliers\": " << min_inliers << ",\n"
           << "  \"oracle_loops\": " << oracle_added << ", \"oracle_only\": " << (oracle_only ? "true" : "false") << ",\n"
           << "  \"injected_total\": " << injected_total << ", \"injected_passed_gate\": " << injected_passed_gate
           << ", \"injected_final\": " << injected_final << ",\n"
           << "  \"inject_p\": " << inject_p << ", \"inject_seed\": " << inject_seed << ", \"inject_t\": [" << inject_t_lo << ", " << inject_t_hi
           << "], \"inject_r_deg\": [" << inject_r_lo << ", " << inject_r_hi << "], \"inject_block\": " << inject_block << ",\n"
           << "  \"safepgo_triggered\": " << (safepgo_triggered ? "true" : "false") << ",\n"
           << "  \"wall_ms_total\": " << wall_total_ms << ",\n"
           << "  \"cpu_ms_total\": " << cpu_total_ms << ",\n"
           << "  \"peak_rss_kb\": " << peak_rss_kb << "\n"
           << "}\n";
    f_json.close();

    if (viz.on) {
        const double write_ms = viz.write_all();
        std::ofstream f_meta(viz_dir + "/viz_meta.json");
        f_meta << std::fixed << std::setprecision(1) << "{\n  \"start_epoch_ms\": " << run_epoch0 << ",\n  \"viz_write_ms\": " << write_ms
               << ",\n  \"kpu_irq\": " << kpu_irq << ",\n  \"stages\": " << viz.stages.size()
               << ",\n  \"candidates\": " << viz.cands.size() << ",\n  \"matches\": " << viz.corrs.size() << "\n}\n";
        std::cout << "[Viz] dump written to " << viz_dir << " in " << write_ms << " ms" << std::endl;
    }

    std::cout << "================================================================================" << std::endl;
    std::cout << "              ✓ CLOSED-LOOP PIPELINE COMPLETE ON CANAAN K230                    " << std::endl;
    std::cout << "================================================================================" << std::endl;

    return 0;
}
