#include "inekf_mini/robot_state.h"
#include "inekf_mini/correction.h"
#include "inekf_mini/math/lie_group.hpp"

#include <stdexcept>

namespace inekf {
namespace {

struct Row {
    const Eigen::Vector3d* outer_ref;
    const Eigen::Vector3d* data;
    const Eigen::Matrix3d* noise;
    int d_col;  // 擴增向量在 X 的欄位 (-1 = 沒有)
};

// 不變量 EKF 的修正。b = [bR bv bp bd]。
//   left  (量測 frame = 狀態 frame)：Z = Rᵀ(data − ŷ) − bR·o，H = [−bR[o]×, bv, bp, bd]，雜訊 Rᵀ N R
//   right (量測 frame ≠ 狀態 frame)：Z = R·data + ŷ − bR·o，H = −[…]，雜訊 R N Rᵀ
//   其中 ŷ = bv·v + bp·p + bd·d。left 需要 LI 誤差、right 需要 RI 誤差，不同時由 covariance_processing 轉換。
void invariantUpdate(RobotState& state, FrameType frame_type, const Eigen::Vector4d& b, const std::vector<Row>& rows) {
    const int m = static_cast<int>(rows.size());
    if (m == 0) return;
    const bool is_left = (frame_type == state.frame_type());
    const double sign = is_left ? 1.0 : -1.0;
    const int n = state.dim_P();

    Eigen::MatrixXd X = state.get_X();
    const Eigen::Matrix3d R = state.get_rotation();
    const Eigen::Matrix3d Rt = R.transpose();
    const Eigen::Vector3d v = state.get_velocity();
    const Eigen::Vector3d p = state.get_position();

    Eigen::MatrixXd P = state.get_P();
    state.covariance_processing(P, frame_type, true);

    // H 很稀疏：直接組 H (3m × n) 再做矩陣乘法，比手動拼 PHᵀ 清楚
    Eigen::MatrixXd H = Eigen::MatrixXd::Zero(3 * m, n);
    Eigen::VectorXd Z(3 * m);
    Eigen::MatrixXd N = Eigen::MatrixXd::Zero(3 * m, 3 * m);
    for (int i = 0; i < m; ++i) {
        const Row& r = rows[i];
        H.block<3, 3>(3 * i, state.P_Xidx(0)) = -sign * b[0] * SO3::hat(*r.outer_ref);
        H.block<3, 3>(3 * i, state.P_Xidx(3)) = sign * b[1] * Eigen::Matrix3d::Identity();
        H.block<3, 3>(3 * i, state.P_Xidx(6)) = sign * b[2] * Eigen::Matrix3d::Identity();
        Eigen::Vector3d y_est = b[1] * v + b[2] * p;
        if (r.d_col >= 0) {
            H.block<3, 3>(3 * i, state.P_Xvecidx(r.d_col)) = sign * b[3] * Eigen::Matrix3d::Identity();
            y_est += b[3] * state.get_vector(r.d_col);
        }
        if (is_left) {
            Z.segment<3>(3 * i) = Rt * (*r.data - y_est) - b[0] * *r.outer_ref;
            N.block<3, 3>(3 * i, 3 * i) = Rt * *r.noise * R;
        } else {
            Z.segment<3>(3 * i) = R * *r.data + y_est - b[0] * *r.outer_ref;
            N.block<3, 3>(3 * i, 3 * i) = R * *r.noise * Rt;
        }
    }
    const Eigen::MatrixXd PHT = P * H.transpose();
    const Eigen::MatrixXd S = H * PHT + N;
    const Eigen::MatrixXd K = S.ldlt().solve(PHT.transpose()).transpose();
    // Joseph form：(I − KH) P (I − KH)ᵀ + K N Kᵀ
    const Eigen::MatrixXd IKH = Eigen::MatrixXd::Identity(n, n) - K * H;
    Eigen::MatrixXd P_new = IKH * P * IKH.transpose() + K * N * K.transpose();
    P_new = 0.5 * (P_new + P_new.transpose()).eval();

    const Eigen::VectorXd delta = K * Z;
    const int nt = state.dim_theta();
    if (nt > 0) state.set_theta(state.get_theta() + delta.head(nt));
    const Eigen::MatrixXd dX = SEk3::Exp(delta.tail(n - nt));
    X = is_left ? Eigen::MatrixXd(X * dX) : Eigen::MatrixXd(dX * X);
    state.set_X(X);
    state.set_P(state.covariance_processing(P_new, frame_type, false));
}
}  // namespace

void CorrectionBlock::correct(RobotState& state) {
    std::vector<Row> rows;
    rows.reserve(obs.size());
    for (const auto& ob : obs) rows.push_back({&ob.outer_ref, &ob.data, &ob.noise, -1});
    const Eigen::Vector4d b4(b[0], b[1], b[2], 0.0);
    invariantUpdate(state, frame_type, b4, rows);
}

void DynamicCorrectionBlock::correct(RobotState& state) {
    bool need_structure_update = false;
    std::vector<Row> rows;
    rows.reserve(obs.size());
    for (auto& ob : obs) {
        const int col = *(ob.index_ptr);
        const bool in_matrix = (col != -1);
        if (in_matrix != ob.is_active) need_structure_update = true;
        // 在矩陣裡的觀測都用來修正；要離開的 (is_active = false) 看 use_leaving_obs
        if (in_matrix && (ob.is_active || use_leaving_obs)) rows.push_back({&ob.outer_ref, &ob.data, &ob.noise, col});
    }
    invariantUpdate(state, frame_type, b, rows);
    if (b[3] != 0 && need_structure_update) {
        if (!Registry_) throw std::logic_error("DynamicCorrectionBlock 必須用 CorrectionRegistry::addBlock 建立");
        state.update_structure(Registry_->blocks);
    }
}
}  // namespace inekf
