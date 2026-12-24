#include "inekf_mini/robot_state.h"
#include "inekf_mini/math/lie_group.hpp"

#include <stdexcept>
#include <string>

namespace inekf {
// 預設初始化
RobotState::RobotState(const RobotStateConfig& config, FrameType f_type, ErrorType e_type) :
    frame_internal(f_type), error_internal(e_type), config_(config) {
    R_imu_in_base = config_.R_imu_in_base;
    p_imu_in_base = config_.p_imu_in_base;

    // initial state SEk3
    BASE_DIM_X = 5;
    X_ = Eigen::MatrixXd::Identity(BASE_DIM_X, BASE_DIM_X); // R,v,p

    DIM_THETA = bias_estimate_enabled() ? 6 : 0;
    Theta_ = Eigen::VectorXd::Zero(DIM_THETA);

    BASE_DIM_P = DIM_THETA + 3*(BASE_DIM_X - 2);
    P_ = Eigen::MatrixXd::Zero(BASE_DIM_P, BASE_DIM_P);
    Q_ = Eigen::MatrixXd::Zero(BASE_DIM_P, BASE_DIM_P);

    if (bias_estimate_enabled()) {
        P_.block<3, 3>(0, 0) = Eigen::Matrix3d::Identity() * std::pow(config_.bg_init_std, 2);
        P_.block<3, 3>(3, 3) = Eigen::Matrix3d::Identity() * std::pow(config_.ba_init_std, 2);

        Q_.block<3, 3>(0, 0) = Eigen::Matrix3d::Identity() * std::pow(config_.gyro_bias_std, 2);
        Q_.block<3, 3>(3, 3) = Eigen::Matrix3d::Identity() * std::pow(config_.accel_bias_std, 2);
    }
    P_.block<3, 3>(DIM_THETA, DIM_THETA)         = Eigen::Matrix3d::Identity() * std::pow(config_.rot_init_std, 2);
    P_.block<3, 3>(DIM_THETA + 3, DIM_THETA + 3) = Eigen::Matrix3d::Identity() * std::pow(config_.vel_init_std, 2);
    P_.block<3, 3>(DIM_THETA + 6, DIM_THETA + 6) = Eigen::Matrix3d::Identity() * std::pow(config_.pos_init_std, 2);

    Q_.block<3, 3>(DIM_THETA, DIM_THETA)         = Eigen::Matrix3d::Identity() * std::pow(config_.gyro_noise_std, 2);
    Q_.block<3, 3>(DIM_THETA + 3, DIM_THETA + 3) = Eigen::Matrix3d::Identity() * std::pow(config_.accel_noise_std, 2);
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

int RobotState::P_index(const HTerm& t) const {
    switch (t.target) {
        case HTerm::Target::Rotation: return P_Xidx(0);
        case HTerm::Target::Velocity: return P_Xidx(3);
        case HTerm::Target::Position: return P_Xidx(6);
        case HTerm::Target::Vector:   return P_Xvecidx(column(t.slot));
        case HTerm::Target::New:      break;
    }
    throw std::invalid_argument("RobotState: Target::New 只能用在 augment()");
}

// ---------------------------------------------------------------------------
// 修正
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

// ---------------------------------------------------------------------------
// 擴增 / 移除
// ---------------------------------------------------------------------------
Slot RobotState::augment(const Eigen::Vector3d& mean, const LinearizedRow& row, ErrorType lin_error,
                         const Eigen::Matrix3d& process_noise) {
    const HTerm* h_new = nullptr;
    for (const auto& t : row.terms) {
        if (t.target == HTerm::Target::New) {
            if (h_new) throw std::invalid_argument("RobotState::augment: 只能有一個 Target::New");
            h_new = &t;
        }
    }
    if (!h_new) throw std::invalid_argument("RobotState::augment: 需要一個 Target::New");
    const Eigen::FullPivLU<Eigen::Matrix3d> lu(h_new->H);
    if (!lu.isInvertible()) throw std::invalid_argument("RobotState::augment: H_new 不可逆 (量測解不出新向量)");
    const Eigen::Matrix3d Hinv = lu.inverse();

    // 先決定 slot (之後 P_index 要用到既有的 slot)
    int idx;
    if (!free_slots_.empty()) { idx = free_slots_.back(); free_slots_.pop_back(); }
    else { idx = static_cast<int>(slot_col_.size()); slot_col_.push_back(-1); slot_gen_.push_back(0); }

    // 長出一欄 (X) / 三列三欄 (P、Q)
    const int n_old = dim_P();
    const int col = dim_X();
    X_.conservativeResize(col + 1, col + 1);
    X_.row(col).setZero();
    X_.col(col).setZero();
    X_(col, col) = 1.0;
    X_.block<3, 1>(0, col) = mean;
    P_.conservativeResize(n_old + 3, n_old + 3);
    P_.bottomRows<3>().setZero();
    P_.rightCols<3>().setZero();
    Q_.conservativeResize(n_old + 3, n_old + 3);
    Q_.bottomRows<3>().setZero();
    Q_.rightCols<3>().setZero();
    Q_.bottomRightCorner<3, 3>() = process_noise;
    slot_col_[idx] = col;
    col_slot_.push_back(idx);

    // 在線性化的誤差座標下：ξ_new = F ξ_old + G n，F = −H_new⁻¹ [H_j]，G n 的共變異數 = H_new⁻¹ N H_new⁻ᵀ
    const bool convert = (lin_error != error_internal);
    const bool left = (lin_error == ErrorType::LeftInvariant);
    Eigen::MatrixXd P = P_;
    if (convert) change_error_type(P, X_, DIM_THETA, left);
    Eigen::MatrixXd cross = Eigen::MatrixXd::Zero(3, n_old);   // F P_old
    for (const auto& t : row.terms) {
        if (t.target == HTerm::Target::New) continue;
        cross.noalias() -= Hinv * t.H * P.block(P_index(t), 0, 3, n_old);
    }
    Eigen::Matrix3d self = Hinv * row.N * Hinv.transpose();      // F P_old Fᵀ + G N Gᵀ
    for (const auto& t : row.terms) {
        if (t.target == HTerm::Target::New) continue;
        self.noalias() -= Hinv * t.H * cross.middleCols<3>(P_index(t)).transpose();
    }
    P.block(n_old, 0, 3, n_old) = cross;
    P.block(0, n_old, n_old, 3) = cross.transpose();
    P.bottomRightCorner<3, 3>() = 0.5 * (self + self.transpose());
    if (convert) change_error_type(P, X_, DIM_THETA, !left);
    P_ = P;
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

void RobotState::change_error_type(Eigen::MatrixXd& P_ref, const Eigen::MatrixXd& X, int dim_theta, bool to_left) {
    // ξ_R = Ad_X ξ_L
    const int dim_xi = P_ref.rows() - dim_theta;
    const Eigen::MatrixXd Adj = to_left ? SEk3::adjoint_inv(X) : SEk3::adjoint(X);
    auto P_xx = P_ref.block(dim_theta, dim_theta, dim_xi, dim_xi);
    P_xx = Adj * P_xx * Adj.transpose();
    if (dim_theta > 0) {
        auto P_tx = P_ref.block(0, dim_theta, dim_theta, dim_xi);
        P_tx = P_tx * Adj.transpose();
        P_ref.block(dim_theta, 0, dim_xi, dim_theta) = P_tx.transpose();
    }
}

Eigen::MatrixXd& RobotState::covariance_processing(Eigen::MatrixXd& P_ref, FrameType block_frame_type, bool is_pre) {
    // 量測需要的誤差：frame 相同 → LI，不同 → RI
    const bool need_left = (block_frame_type == frame_internal);
    const bool have_left = (error_internal == ErrorType::LeftInvariant);
    if (need_left != have_left) {
        // 修正前：系統 → 量測需要的；修正後：反過來
        change_error_type(P_ref, X_, DIM_THETA, is_pre ? need_left : have_left);
    }
    return P_ref;
}
} // namespace inekf
