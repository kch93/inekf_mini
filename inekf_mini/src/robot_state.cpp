#include "inekf_mini/robot_state.h"
#include "inekf_mini/math/lie_group.hpp"

#include <stdexcept>
#include <string>

namespace inekf {
RobotState::RobotState(const RobotStateConfig& config, FrameType f_type, ErrorType e_type) :
    frame_internal(f_type), error_internal(e_type),
    DIM_THETA(config.bias_estimate_enable ? 6 : 0), BASE_DIM_P(DIM_THETA + 3*(BASE_DIM_X - 2)),
    R_imu_in_base(config.R_imu_in_base), p_imu_in_base(config.p_imu_in_base) {
    X_ = Eigen::MatrixXd::Identity(BASE_DIM_X, BASE_DIM_X);
    Theta_ = Eigen::VectorXd::Zero(DIM_THETA);
    P_ = Eigen::MatrixXd::Zero(BASE_DIM_P, BASE_DIM_P);
    Q_ = Eigen::MatrixXd::Zero(BASE_DIM_P, BASE_DIM_P);

    auto set_var = [](Eigen::MatrixXd& M, int i, double std) { M.diagonal().segment<3>(i).setConstant(std * std); };
    if (DIM_THETA > 0) {
        set_var(P_, 0, config.bg_init_std);
        set_var(P_, 3, config.ba_init_std);
        set_var(Q_, 0, config.gyro_bias_std);
        set_var(Q_, 3, config.accel_bias_std);
    }
    set_var(P_, DIM_THETA,     config.rot_init_std);
    set_var(P_, DIM_THETA + 3, config.vel_init_std);
    set_var(P_, DIM_THETA + 6, config.pos_init_std);
    set_var(Q_, DIM_THETA,     config.gyro_noise_std);
    set_var(Q_, DIM_THETA + 3, config.accel_noise_std);
}

void RobotState::set_theta(const Eigen::VectorXd& theta) {
    if (theta.size() != Theta_.size())
        throw std::invalid_argument("RobotState::set_theta: 維度 " + std::to_string(theta.size()) + "，應為 " +
                                    std::to_string(Theta_.size()));
    Theta_ = theta;
}
void RobotState::set_X(const Eigen::MatrixXd& X) {
    if (X.rows() != X_.rows() || X.cols() != X_.cols())
        throw std::invalid_argument("RobotState::set_X: 維度 " + std::to_string(X.rows()) + "×" + std::to_string(X.cols()) +
                                    "，應為 " + std::to_string(X_.rows()) + "×" + std::to_string(X_.cols()) +
                                    " (增減擴增向量請用 augment / remove)");
    X_ = X;
}
void RobotState::set_P(const Eigen::MatrixXd& P) {
    if (P.rows() != P_.rows() || P.cols() != P_.cols())
        throw std::invalid_argument("RobotState::set_P: 維度 " + std::to_string(P.rows()) + "×" + std::to_string(P.cols()) +
                                    "，應為 " + std::to_string(P_.rows()) + "×" + std::to_string(P_.cols()));
    P_ = P;
}

Eigen::MatrixXd RobotState::world_X() const {
    return frame_internal == FrameType::World ? X_ : SEk3::inverse(X_);
}

void RobotState::set_world_state(const Eigen::Matrix3d& R_wb, const Eigen::Vector3d& v_w, const Eigen::Vector3d& p_w) {
    Eigen::MatrixXd Xw = world_X();
    Xw.block<3, 3>(0, 0) = R_wb;
    Xw.block<3, 1>(0, 3) = v_w;
    Xw.block<3, 1>(0, 4) = p_w;
    X_ = frame_internal == FrameType::World ? Xw : SEk3::inverse(Xw);
}

void RobotState::initialize_from_static_imu(const Eigen::Vector3d& mean_gyro, const Eigen::Vector3d& mean_acc) {
    // 靜止時比力 f = −g (向上)，轉到 base 後應該跟 world z 對齊：R_wb f_b = |f| e_z
    const Eigen::Vector3d f_b = R_imu_in_base * mean_acc;
    const Eigen::Matrix3d R_wb =
        Eigen::Quaterniond::FromTwoVectors(f_b.normalized(), Eigen::Vector3d::UnitZ()).toRotationMatrix();
    set_world_state(R_wb, Eigen::Vector3d::Zero(), world_position());
    if (bias_estimate_enabled()) {
        Theta_.segment<3>(0) = mean_gyro;
        // 預期的比力 (IMU frame) = R_ibᵀ R_wbᵀ (−g)
        Theta_.segment<3>(3) = mean_acc + R_imu_in_base.transpose() * R_wb.transpose() * g;
    }
}

// ---------------------------------------------------------------------------
// 擴增向量的 handle
// ---------------------------------------------------------------------------
bool RobotState::contains(Slot slot) const {
    return slot.index >= 0 && slot.index < static_cast<int>(slot_col_.size()) &&
           slot_gen_[slot.index] == slot.generation && slot_col_[slot.index] >= 0;
}

int RobotState::column(Slot slot) const {
    if (!contains(slot)) throw std::out_of_range("RobotState::column: slot 不在狀態裡 (已移除或無效)");
    return slot_col_[slot.index];
}

// ---------------------------------------------------------------------------
// 擴增 / 移除
// ---------------------------------------------------------------------------
Slot RobotState::augment(const Eigen::Vector3d& mean, ErrorType error, const Eigen::MatrixXd& cross,
                         const Eigen::Matrix3d& self, const Eigen::Matrix3d& process_noise) {
    const int n = dim_P(), col = dim_X();
    if (cross.rows() != n || cross.cols() != 3)
        throw std::invalid_argument("RobotState::augment: cross 應為 dim_P × 3");

    Eigen::MatrixXd P = get_P(error);
    P.conservativeResize(n + 3, n + 3);
    P.topRightCorner(n, 3) = cross;
    P.bottomLeftCorner(3, n) = cross.transpose();
    P.bottomRightCorner<3, 3>() = self;

    X_.conservativeResize(col + 1, col + 1);
    X_.row(col).setZero();
    X_.col(col).setZero();
    X_(col, col) = 1.0;
    X_.block<3, 1>(0, col) = mean;

    Q_.conservativeResize(n + 3, n + 3);
    Q_.bottomRows<3>().setZero();
    Q_.rightCols<3>().setZero();
    Q_.bottomRightCorner<3, 3>() = process_noise;

    if (error != error_internal) convert_error(P, error_internal);
    P_ = 0.5 * (P + P.transpose());

    // 發 slot
    int idx;
    if (!free_slots_.empty()) { idx = free_slots_.back(); free_slots_.pop_back(); }
    else { idx = static_cast<int>(slot_col_.size()); slot_col_.push_back(-1); slot_gen_.push_back(0); }
    slot_col_[idx] = col;
    col_slot_.push_back(idx);
    return Slot{idx, slot_gen_[idx]};
}

void RobotState::remove(Slot slot) {
    const int col = column(slot);
    const int last = dim_X() - 1;
    if (col != last) {  // 最後一欄搬進空位
        const int pc = P_Xvecidx(col), pl = P_Xvecidx(last);
        X_.block<3, 1>(0, col) = X_.block<3, 1>(0, last);
        const Eigen::Matrix3d diag = P_.block<3, 3>(pl, pl);
        const Eigen::MatrixXd colblk = P_.middleCols<3>(pl);
        P_.middleCols<3>(pc) = colblk;
        P_.middleRows<3>(pc) = colblk.transpose();
        P_.block<3, 3>(pc, pc) = diag;
        Q_.block<3, 3>(pc, pc) = Q_.block<3, 3>(pl, pl);
        const int moved = col_slot_.back();
        slot_col_[moved] = col;
        col_slot_[col - BASE_DIM_X] = moved;
    }
    col_slot_.pop_back();
    X_.conservativeResize(last, last);
    P_.conservativeResize(dim_P() - 3, dim_P() - 3);
    Q_.conservativeResize(Q_.rows() - 3, Q_.rows() - 3);
    slot_col_[slot.index] = -1;
    ++slot_gen_[slot.index];
    free_slots_.push_back(slot.index);
}

void RobotState::convert_error(Eigen::MatrixXd& P, ErrorType to) const {
    const int n = P.rows() - DIM_THETA;
    const Eigen::MatrixXd Ad = (to == ErrorType::LeftInvariant) ? SEk3::adjoint_inv(X_) : SEk3::adjoint(X_);
    P.bottomRightCorner(n, n) = Ad * P.bottomRightCorner(n, n) * Ad.transpose();
    if (DIM_THETA > 0) {
        P.topRightCorner(DIM_THETA, n) = P.topRightCorner(DIM_THETA, n) * Ad.transpose();
        P.bottomLeftCorner(n, DIM_THETA) = P.topRightCorner(DIM_THETA, n).transpose();
    }
}

Eigen::MatrixXd RobotState::get_P(ErrorType error) const {
    Eigen::MatrixXd P = P_;
    if (error != error_internal) convert_error(P, error);
    return P;
}
} // namespace inekf