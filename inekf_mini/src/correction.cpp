#include "inekf_mini/correction.h"

#include <stdexcept>

#include "inekf_mini/math/lie_group.hpp"
#include "inekf_mini/robot_state.h"

namespace inekf {

// setModel 的係數 → b：Body 量測是 X⁻¹ b 的形式，X⁻¹ 的平移欄帶負號，所以 v、p、d 要反號
namespace {
Eigen::Vector4d modelToB(FrameType frame, double ref, double v, double p, double d) {
    const double s = (frame == FrameType::Body) ? -1.0 : 1.0;
    return Eigen::Vector4d(ref, s * v, s * p, s * d);
}
}  // namespace

void CorrectionBlock::setModel(FrameType frame, double ref, double v, double p) {
    frame_type = frame;
    b = modelToB(frame, ref, v, p, 0.0).head<3>();
}

void DynamicCorrectionBlock::setModel(FrameType frame, double ref, double v, double p, double d) {
    frame_type = frame;
    b = modelToB(frame, ref, v, p, d);
}

ErrorType requiredError(const RobotState& state, FrameType frame_type) {
    return frame_type == state.frame_type() ? ErrorType::LeftInvariant : ErrorType::RightInvariant;
}

// 不變量 EKF 的 b 形式量測：
//   left  (量測 frame = 狀態 frame)：Z = Rᵀ(data − ŷ) − bR·o，H = [−bR[o]×, bv, bp, bd]，雜訊 Rᵀ N R
//   right (量測 frame ≠ 狀態 frame)：Z = R·data + ŷ − bR·o，H = −[…]，雜訊 R N Rᵀ
//   其中 ŷ = bv·v + bp·p + bd·d
LinearizedRow linearizeB(const RobotState& state, FrameType frame_type, const Eigen::Vector4d& b,
                         const Eigen::Vector3d& outer_ref, const Eigen::Vector3d& data, const Eigen::Matrix3d& noise,
                         Slot d_slot, bool is_new) {
    using T = HTerm::Target;
    const bool is_left = (frame_type == state.frame_type());
    const double sign = is_left ? 1.0 : -1.0;
    const Eigen::Matrix3d R = state.get_rotation();
    const Eigen::Matrix3d I = Eigen::Matrix3d::Identity();

    LinearizedRow row;
    if (b[0] != 0) row.terms.push_back({T::Rotation, Slot(), -sign * b[0] * SO3::hat(outer_ref)});
    if (b[1] != 0) row.terms.push_back({T::Velocity, Slot(), sign * b[1] * I});
    if (b[2] != 0) row.terms.push_back({T::Position, Slot(), sign * b[2] * I});
    Eigen::Vector3d y_est = b[1] * state.get_velocity() + b[2] * state.get_position();
    if (b[3] != 0) {
        if (is_new) {
            row.terms.push_back({T::New, Slot(), sign * b[3] * I});
        } else if (d_slot.valid()) {
            row.terms.push_back({T::Vector, d_slot, sign * b[3] * I});
            y_est += b[3] * state.get_vector(state.column(d_slot));
        }
    }
    if (is_left) {
        row.z = R.transpose() * (data - y_est) - b[0] * outer_ref;
        row.N = R.transpose() * noise * R;
    } else {
        row.z = R * data + y_est - b[0] * outer_ref;
        row.N = R * noise * R.transpose();
    }
    return row;
}

void CorrectionBlock::correct(RobotState& state) const {
    Linearization lin{requiredError(state, frame_type), {}};
    const Eigen::Vector4d b4(b[0], b[1], b[2], 0.0);
    for (const auto& ob : obs) lin.rows.push_back(linearizeB(state, frame_type, b4, ob.outer_ref, ob.data, ob.noise));
    state.update(lin);
}

bool DynamicCorrectionBlock::inState(const RobotState& state, int i) const {
    return state.contains(obs.at(i).slot);
}

void DynamicCorrectionBlock::correct(RobotState& state) {
    // 1. 修正
    Linearization lin{requiredError(state, frame_type), {}};
    for (const auto& ob : obs) {
        if (state.contains(ob.slot) && (ob.is_active || use_leaving_obs))
            lin.rows.push_back(linearizeB(state, frame_type, b, ob.outer_ref, ob.data, ob.noise, ob.slot));
    }
    state.update(lin);
    if (b[3] == 0) return;
    // 2. 移出
    for (auto& ob : obs) {
        if (state.contains(ob.slot) && !ob.is_active) {
            state.remove(ob.slot);
            ob.slot = Slot();
        }
    }
    // 3. 加入：初值讓創新量為 0
    //   left ：data = b0·R·o + b1·v + b2·p + b3·d   right：data = Rᵀ (b0·o − b1·v − b2·p − b3·d)
    const bool is_left = (frame_type == state.frame_type());
    for (auto& ob : obs) {
        if (!ob.is_active || state.contains(ob.slot)) continue;
        const Eigen::Matrix3d R = state.get_rotation();
        const Eigen::Vector3d rhs = is_left ? Eigen::Vector3d(ob.data - b[0] * R * ob.outer_ref)
                                            : Eigen::Vector3d(b[0] * ob.outer_ref - R * ob.data);
        const Eigen::Vector3d mean = (rhs - b[1] * state.get_velocity() - b[2] * state.get_position()) / b[3];
        const LinearizedRow row = linearizeB(state, frame_type, b, ob.outer_ref, ob.data, ob.noise, Slot(), true);
        ob.slot = state.augment(mean, row, requiredError(state, frame_type), process_noise);
    }
}

// ---------------------------------------------------------------------------
// RobotState::update —— EKF 修正 (跟 propagate() 放在 propagation.cpp 一樣，宣告在 RobotState)
// ---------------------------------------------------------------------------
void RobotState::update(const Linearization& lin) {
    const int m = static_cast<int>(lin.rows.size());
    if (m == 0) return;
    const int n = dim_P();
    const bool left = (lin.error == ErrorType::LeftInvariant);
    const bool convert = (lin.error != error_internal);

    Eigen::MatrixXd P = P_;
    if (convert) change_error_type(P, X_, DIM_THETA, left);

    // PHᵀ 與 S：只用到 H 指向的 P 欄塊
    Eigen::MatrixXd PHT = Eigen::MatrixXd::Zero(n, 3 * m);
    Eigen::VectorXd Z(3 * m);
    for (int i = 0; i < m; ++i) {
        Z.segment<3>(3 * i) = lin.rows[i].z;
        for (const auto& t : lin.rows[i].terms)
            PHT.middleCols<3>(3 * i).noalias() += P.middleCols<3>(P_index(t)) * t.H.transpose();
    }
    Eigen::MatrixXd S = Eigen::MatrixXd::Zero(3 * m, 3 * m);
    for (int i = 0; i < m; ++i) {
        for (const auto& t : lin.rows[i].terms)
            S.middleRows<3>(3 * i).noalias() += t.H * PHT.middleRows<3>(P_index(t));
        S.block<3, 3>(3 * i, 3 * i) += lin.rows[i].N;
    }
    const Eigen::MatrixXd K = S.ldlt().solve(PHT.transpose()).transpose();
    // 最佳增益下 Joseph form = P − K (PHᵀ)ᵀ
    P.noalias() -= K * PHT.transpose();
    P = 0.5 * (P + P.transpose()).eval();

    const Eigen::VectorXd delta = K * Z;
    if (DIM_THETA > 0) Theta_ += delta.head(DIM_THETA);
    const Eigen::MatrixXd dX = SEk3::Exp(delta.tail(n - DIM_THETA));
    X_ = left ? Eigen::MatrixXd(X_ * dX) : Eigen::MatrixXd(dX * X_);
    if (convert) change_error_type(P, X_, DIM_THETA, !left);
    P_ = P;
}

}  // namespace inekf
