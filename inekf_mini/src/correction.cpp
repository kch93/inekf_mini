#include "inekf_mini/correction.h"

#include <stdexcept>

#include "inekf_mini/math/lie_group.hpp"

namespace inekf {
namespace {

// 一筆觀測的線性化：z = H ξ + n，H = [−bR[o]×  bv·I  bp·I  bd·I]，cov(n) = N
struct Row {
    Eigen::Vector4d b;   // left：b，right：−b
    Eigen::Vector3d o;
    Eigen::Vector3d z;
    Eigen::Matrix3d N;
    int d;               // d 在 P 的索引，−1 = 不在狀態裡
};

ErrorType required_error(const RobotState& state, FrameType frame_type) {
    return frame_type == state.frame_type() ? ErrorType::LeftInvariant : ErrorType::RightInvariant;
}

// d_col：d 在 X 的欄位，−1 = 不在狀態裡
Row linearize(const RobotState& state, FrameType frame_type, const Eigen::Vector4d& b, const Observation& ob,
              int d_col = -1) {
    const bool left = (frame_type == state.frame_type());
    const Eigen::Matrix3d R = state.get_rotation();
    Eigen::Vector3d y = b[1] * state.get_velocity() + b[2] * state.get_position();
    if (d_col >= 0) y += b[3] * state.get_vector(d_col);

    Row row;
    row.b = (left ? 1.0 : -1.0) * b;
    row.o = ob.outer_ref;
    row.d = d_col >= 0 ? state.P_Xvecidx(d_col) : -1;
    if (left) {
        row.z = R.transpose() * (ob.data - y) - b[0] * ob.outer_ref;
        row.N = R.transpose() * ob.noise * R;
    } else {
        row.z = R * ob.data + y - b[0] * ob.outer_ref;
        row.N = R * ob.noise * R.transpose();
    }
    return row;
}

struct Innovation {
    Eigen::MatrixXd PHT, S;
    Eigen::VectorXd z;
};

// PHᵀ、S = H P Hᵀ + N，只取 H 用到的欄塊 / 列塊
Innovation compute_innovation(const RobotState& state, ErrorType error, const std::vector<Row>& rows) {
    const int m = static_cast<int>(rows.size());
    const int iR = state.P_Xidx(0), iv = state.P_Xidx(3), ip = state.P_Xidx(6);
    const Eigen::MatrixXd P = state.get_P(error);
    Innovation y{Eigen::MatrixXd(P.rows(), 3 * m), Eigen::MatrixXd(3 * m, 3 * m), Eigen::VectorXd(3 * m)};

    for (int i = 0; i < m; ++i) {   // P Hᵀ
        const Row& r = rows[i];
        auto PHT_i = y.PHT.middleCols<3>(3 * i);
        PHT_i = r.b[0] * P.middleCols<3>(iR) * SO3::skew(r.o)
              + r.b[1] * P.middleCols<3>(iv)
              + r.b[2] * P.middleCols<3>(ip);
        if (r.d >= 0) PHT_i += r.b[3] * P.middleCols<3>(r.d);
        y.z.segment<3>(3 * i) = r.z;
    }
    for (int i = 0; i < m; ++i) {   // H (P Hᵀ) + N，要等 PHᵀ 全部算完
        const Row& r = rows[i];
        auto S_i = y.S.middleRows<3>(3 * i);
        S_i = -r.b[0] * SO3::skew(r.o) * y.PHT.middleRows<3>(iR)
            + r.b[1] * y.PHT.middleRows<3>(iv)
            + r.b[2] * y.PHT.middleRows<3>(ip);
        if (r.d >= 0) S_i += r.b[3] * y.PHT.middleRows<3>(r.d);
        S_i.middleCols<3>(3 * i) += r.N;
    }
    return y;
}

}  // namespace

void CorrectionBlock::correct(RobotState& state) const {
    const ErrorType error = required_error(state, frame_type);
    const Eigen::Vector4d b4(b[0], b[1], b[2], 0.0);
    std::vector<Row> rows;
    for (const auto& ob : obs) rows.push_back(linearize(state, frame_type, b4, ob));
    const Innovation y = compute_innovation(state, error, rows);
    state.update(error, y.PHT, y.S, y.z);
}

void DynamicCorrectionBlock::correct(RobotState& state) {
    if (b[3] == 0.0) throw std::invalid_argument("DynamicCorrectionBlock: bd 不能是 0，請用 CorrectionBlock");
    const ErrorType error = required_error(state, frame_type);

    // 1. 修正
    std::vector<Row> rows;
    for (const auto& ob : obs) {
        if (state.contains(ob.slot) && (ob.is_active || use_leaving_obs))
            rows.push_back(linearize(state, frame_type, b, ob, state.column(ob.slot)));
    }
    const Innovation y = compute_innovation(state, error, rows);
    state.update(error, y.PHT, y.S, y.z);

    // 2. 移出
    for (auto& ob : obs) {
        if (state.contains(ob.slot) && !ob.is_active) {
            state.remove(ob.slot);
            ob.slot = Slot();
        }
    }

    // 3. 加入：取 z = 0 解出 d，誤差 ξ_d = −(H ξ + n) / bd
    for (auto& ob : obs) {
        if (!ob.is_active || state.contains(ob.slot)) continue;
        const Row r = linearize(state, frame_type, b, ob);
        const Eigen::Vector3d d = (error == ErrorType::LeftInvariant)
            ? Eigen::Vector3d(state.get_rotation() * r.z / b[3])
            : Eigen::Vector3d(-r.z / b[3]);
        const Innovation y_new = compute_innovation(state, error, {r});
        ob.slot = state.augment(d, error, -y_new.PHT / r.b[3], y_new.S / (b[3] * b[3]), process_noise);
    }
}

// PHᵀ、S 在 error 的誤差座標下；LI：X̂ Exp(δ)，RI：Exp(δ) X̂
void RobotState::update(ErrorType error, const Eigen::MatrixXd& PHT, const Eigen::MatrixXd& S,
                        const Eigen::VectorXd& z) {
    if (z.size() == 0) return;
    const bool left = (error == ErrorType::LeftInvariant);
    Eigen::MatrixXd P = get_P(error);

    const Eigen::MatrixXd K = S.ldlt().solve(PHT.transpose()).transpose();
    P -= K * PHT.transpose();

    const Eigen::VectorXd delta = K * z;
    if (DIM_THETA > 0) Theta_ += delta.head(DIM_THETA);
    const Eigen::MatrixXd dX = SEk3::Exp(delta.tail(dim_P() - DIM_THETA));
    X_ = left ? Eigen::MatrixXd(X_ * dX) : Eigen::MatrixXd(dX * X_);

    if (error != error_internal) convert_error(P, error_internal);
    P_ = 0.5 * (P + P.transpose());
}

}  // namespace inekf