#include "inekf_mini/robot_state.h"
#include "inekf_mini/correction.h"
#include "inekf_mini/math/lie_group.hpp"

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

// d type 的管理函式，根據修正塊的觀測結果調整矩陣結構
void RobotState::update_structure(const std::vector<std::shared_ptr<DynamicCorrectionBlock>>& blocks) {
    int Xobs_num = dim_X() - BASE_DIM_X;
    std::vector<int*> Xobs_ptrs(Xobs_num, nullptr);
    std::vector<std::pair<DynamicCorrectionBlock::Observation*, std::shared_ptr<DynamicCorrectionBlock>>> new_obs;

    // -------------------------------------------------------------------------
    // 步驟 1：掃描觀測狀態並分類（Status Scanning & Classification）
    // -------------------------------------------------------------------------
    int active_obs_num = 0;
    for (const auto& block : blocks) {
        for (auto& ob : block->obs) {
            if (ob.is_active) {
                if (*(ob.index_ptr) != -1) { // in_matrix
                    int ob_in_Xobs_idx = *(ob.index_ptr) - BASE_DIM_X;
                    Xobs_ptrs[ob_in_Xobs_idx] = ob.index_ptr.get();
                    active_obs_num++;
                } else {
                    new_obs.push_back({&ob, block});
                }
            } else {
                *(ob.index_ptr) = -1;
            }
        }
    }

    // -------------------------------------------------------------------------
    // 步驟 2：雙指標原地壓縮（In-place Contraction）
    // -------------------------------------------------------------------------
    int left = 0;
    int right = Xobs_num - 1;
    while (true) {
        while (left < right && Xobs_ptrs[left] != nullptr) left++; // left 往右走，直到踩到「坑」（nullptr）
        while (left < right && Xobs_ptrs[right] == nullptr) right--; // right 往左走，直到踩到「活人」（有效指標）
        if (left >= right) break;

        int X_target_idx = left  + BASE_DIM_X;  int X_source_idx = right + BASE_DIM_X;
        int P_target_idx = 3*left  + BASE_DIM_P;  int P_source_idx = 3*right + BASE_DIM_P;

        X_.block<3,1>(0, X_target_idx) = X_.block<3,1>(0, X_source_idx);
        Eigen::Matrix3d source_diagonal = P_.block<3, 3>(P_source_idx, P_source_idx);
        P_.block(0, P_target_idx, dim_P(), 3) = P_.block(0, P_source_idx, dim_P(), 3);
        P_.block(P_target_idx, 0, 3, dim_P()) = P_.block(0, P_source_idx, dim_P(), 3).transpose();
        P_.block<3, 3>(P_target_idx, P_target_idx) = source_diagonal;
        Q_.block<3, 3>(P_target_idx, P_target_idx) = Q_.block<3, 3>(P_source_idx, P_source_idx);

        // Xobs_ptrs[left] 已為 -1
        *(Xobs_ptrs[right]) = X_target_idx;
        Xobs_ptrs[left] = Xobs_ptrs[right];
        Xobs_ptrs[right] = nullptr;

        left++;
        right--;
    }

    // -------------------------------------------------------------------------
    // 步驟 3：新住客填補或擴張（State Augmentation & Initialization）
    // -------------------------------------------------------------------------
    int now_active_X_dim = BASE_DIM_X + active_obs_num;
    int now_active_P_dim = BASE_DIM_P + 3*active_obs_num;

    int new_obs_size = new_obs.size();
    int required_X_dim = now_active_X_dim + new_obs_size;
    int required_P_dim = now_active_P_dim + 3*new_obs_size;

    if (required_X_dim != dim_X()){
        X_.conservativeResize(required_X_dim, required_X_dim);
        P_.conservativeResize(required_P_dim, required_P_dim);
        Q_.conservativeResize(required_P_dim, required_P_dim);
    }
    if (new_obs_size > 0) {
        X_.block(0, now_active_X_dim, required_X_dim, new_obs_size).setZero();
        X_.block(now_active_X_dim, 0, new_obs_size, required_X_dim).setZero();
        X_.block(now_active_X_dim, now_active_X_dim, new_obs_size, new_obs_size).setIdentity();
        P_.block(0, now_active_P_dim, required_P_dim, 3*new_obs_size).setZero();
        P_.block(now_active_P_dim, 0, 3*new_obs_size, required_P_dim).setZero();
        Q_.block(0, now_active_P_dim, required_P_dim, 3*new_obs_size).setZero();
        Q_.block(now_active_P_dim, 0, 3*new_obs_size, required_P_dim).setZero();
    }

    // 把新住客依序填入尾端。
    // 量測模型 (CorrectionBlock 的說明)：
    //   left  (量測 frame = 狀態 frame)：data = b0·R·o + b1·v + b2·p + b3·d
    //   right (量測 frame ≠ 狀態 frame)：data = Rᵀ (b0·o − b1·v − b2·p − b3·d)
    // 解出 d 當初值；誤差在「配對」的座標 (left ↔ LI、right ↔ RI) 下是線性的：
    //   ξ_d = F ξ_base + G n,  F = −(1/b3)[−b0[o]×, b1·I, b2·I],  G n 的共變異數 = T N Tᵀ / b3²
    //   (T = Rᵀ (left) 或 R (right))。系統誤差跟配對的不同時，先轉過去、擴增完再轉回來。
    for (const auto& new_ob : new_obs) {
        const auto& ob = new_ob.first;
        const auto& block = new_ob.second;
        const int col = now_active_X_dim;
        const int pidx = now_active_P_dim;
        *(ob->index_ptr) = col;

        const Eigen::Matrix3d R = get_rotation();
        const Eigen::Vector3d v = get_velocity();
        const Eigen::Vector3d p = get_position();
        const Eigen::Vector4d& b = block->b;
        const bool is_left = (block->frame_type == frame_internal);

        // 均值
        const Eigen::Vector3d rhs = is_left ? Eigen::Vector3d(ob->data - b[0] * R * ob->outer_ref)
                                            : Eigen::Vector3d(b[0] * ob->outer_ref - R * ob->data);
        X_.block<3,1>(0, col) = (rhs - b[1] * v - b[2] * p) / b[3];

        // 共變異數：只動到目前為止的子矩陣 (後面還沒加的新住客不影響)
        const int n = pidx + 3;
        const Eigen::MatrixXd X_sub = X_.topLeftCorner(col + 1, col + 1);
        Eigen::MatrixXd P_sub = P_.topLeftCorner(n, n);
        const bool matched = (is_left == (error_internal == ErrorType::LeftInvariant));
        if (!matched) change_error_type(P_sub, X_sub, DIM_THETA, is_left);

        Eigen::MatrixXd F = Eigen::MatrixXd::Zero(3, pidx);
        F.block<3, 3>(0, P_Xidx(0)) = (b[0] / b[3]) * SO3::hat(ob->outer_ref);
        F.block<3, 3>(0, P_Xidx(3)) = -(b[1] / b[3]) * Eigen::Matrix3d::Identity();
        F.block<3, 3>(0, P_Xidx(6)) = -(b[2] / b[3]) * Eigen::Matrix3d::Identity();
        const Eigen::Matrix3d T = is_left ? Eigen::Matrix3d(R.transpose()) : R;

        const Eigen::MatrixXd cross = F * P_sub.topLeftCorner(pidx, pidx);  // 3 × pidx
        P_sub.block(pidx, 0, 3, pidx) = cross;
        P_sub.block(0, pidx, pidx, 3) = cross.transpose();
        P_sub.block<3, 3>(pidx, pidx) = cross * F.transpose() + T * ob->noise * T.transpose() / (b[3] * b[3]);

        if (!matched) change_error_type(P_sub, X_sub, DIM_THETA, !is_left);
        P_.topLeftCorner(n, n) = P_sub;
        Q_.block<3, 3>(pidx, pidx) = block->process_noise;

        now_active_X_dim++;
        now_active_P_dim += 3;
    }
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
