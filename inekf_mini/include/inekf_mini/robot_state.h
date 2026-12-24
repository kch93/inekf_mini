#ifndef ROBOT_STATE_H
#define ROBOT_STATE_H

#include "inekf_mini/types.h"

namespace inekf {

struct RobotStateConfig {
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW // 確保 Eigen 記憶體對齊安全

    // --- 模式設定 ---
    bool bias_estimate_enable = true;

    // --- 幾何外參 (IMU 相對於 Base)：v_base = R_imu_in_base · v_imu，IMU 原點在 base frame 的位置 ---
    Eigen::Matrix3d R_imu_in_base = Eigen::Matrix3d::Identity();
    Eigen::Vector3d p_imu_in_base = Eigen::Vector3d::Zero();

    // --- 初始狀態不確定性 (P 矩陣初始化用，標準差) ---
    double rot_init_std = 1e-2;
    double vel_init_std = 1e-1;
    double pos_init_std = 1e-2;
    double bg_init_std  = 1e-3;
    double ba_init_std  = 1e-2;

    // --- 過程噪聲「密度」(連續時間，IMU frame) ---
    // 單位：gyro [rad/s/√Hz]、accel [m/s²/√Hz]、bias 隨機遊走 [rad/s²/√Hz]、[m/s³/√Hz]。
    // 每個取樣的標準差 σ = 密度 / √dt (例如 1 kHz、σ = 0.003 rad/s → 密度 ≈ 1e-4)。
    double gyro_noise_std    = 1e-4; // 陀螺儀白噪聲
    double accel_noise_std   = 1e-3; // 加速度計白噪聲
    double gyro_bias_std     = 1e-6; // 陀螺儀隨機遊走 (Bias 穩定性)
    double accel_bias_std    = 1e-5; // 加速度計隨機遊走
};

// InEKF 的狀態：X ∈ SE_K(3) (R, v, p, 擴增的向量 d_i)、bias θ = [b_g; b_a] (IMU frame)、共變異數 P。
//
// 座標與誤差定義：
//   FrameType::World：X 存 world 量 (R = R_wb, v, p, d 都在 world)
//   FrameType::Body ：X 存 X_world⁻¹ (R = R_wbᵀ, v = −R_wbᵀ v_w, …)
//   ErrorType::RightInvariant：X = Exp(ξ) X̂；LeftInvariant：X = X̂ Exp(ξ)。bias 誤差：θ = θ̂ + δθ
//   P 的排列：[δθ (6, 有估 bias 才有); ξ_R; ξ_v; ξ_p; ξ_d1; …]
//
// 不管內部用哪種組合，world_* / base_* 這些函式都回傳同樣意義的量。
class RobotState {
private:
    FrameType frame_internal;
    ErrorType error_internal;

    RobotStateConfig config_;

    Eigen::MatrixXd X_;      // SEn(3) state matrix (R, v, p, + extra states)
    Eigen::VectorXd Theta_;  // 6x1 Bias (bg, ba)
    Eigen::MatrixXd P_;      // covariance matrix
    Eigen::MatrixXd Q_;      // Process noise covariance (IMU 部分在 IMU frame；d 的部分在 base frame)

    // base dimensions for indexing
    int BASE_DIM_X;
    int DIM_THETA;
    int BASE_DIM_P;
    Eigen::Vector3d g = Eigen::Vector3d(0, 0, -9.80665);

    // IMU 在 Base 框架下的外參，這是為了方便計算 IMU 觀測對 Base 狀態的影響
    Eigen::Matrix3d R_imu_in_base;
    Eigen::Vector3d p_imu_in_base;

    // 擴增向量的 handle 表：slot index → X 的欄位 (-1 = 空)、generation；欄位 → slot index
    std::vector<int> slot_col_;
    std::vector<std::uint32_t> slot_gen_;
    std::vector<int> col_slot_;   // 長度 = 擴增向量數，第 i 個對應 X 第 BASE_DIM_X + i 欄
    std::vector<int> free_slots_;

    int P_index(const HTerm& t) const;   // HTerm 指向的誤差區塊在 P 的起始索引
public:
    // read-only access
    FrameType frame_type() const { return frame_internal; }
    ErrorType error_type() const { return error_internal; }
    bool bias_estimate_enabled() const { return config_.bias_estimate_enable; }
    const RobotStateConfig& config() const { return config_; }
    const Eigen::Vector3d& gravity() const { return g; }

    RobotState(const RobotStateConfig& config, FrameType f_type, ErrorType e_type);

    // ---------------------------------------------------------------------
    // 主要流程
    // ---------------------------------------------------------------------
    // w_raw / a_raw：IMU frame 的原始陀螺儀與比力 (靜止時 a_raw ≈ +g 向上)。dt ≤ 0 時不做事。
    void propagate(const Eigen::Vector3d& w_raw, const Eigen::Vector3d& a_raw, double dt);

    // 靜止時用 IMU 平均值初始化：姿態對齊重力 (yaw = 0)、v = 0、bias_g = 平均角速度、
    // bias_a = 比力大小跟 |g| 的差 (沿量測方向)。位置與擴增狀態不動。
    void initialize_from_static_imu(const Eigen::Vector3d& mean_gyro, const Eigen::Vector3d& mean_acc);

    // 通用的不變量 EKF 修正：lin 在 lin.error 的誤差座標下線性化 (稀疏 H)。
    // 誤差定義跟系統不同時自動轉換；更新方式：LI → X̂ Exp(δ)，RI → Exp(δ) X̂。
    void update(const Linearization& lin);

    // 擴增向量 (例如新的接觸點)：
    //   mean：新向量在「內部 frame」的初值 (要讓 row 的創新量為 0)
    //   row ：同一個量測在 lin_error 座標下的線性化，其中恰好一項是 Target::New (H_new 可逆)
    //   共變異數由 0 = H_base ξ_base + H_new ξ_new + 雜訊 推出：ξ_new = −H_new⁻¹ (H_base ξ_base + 雜訊)
    //   —— 跟修正用的是同一個線性化，不另外推導。
    Slot augment(const Eigen::Vector3d& mean, const LinearizedRow& row, ErrorType lin_error,
                 const Eigen::Matrix3d& process_noise);
    // 移除擴增向量 (把最後一欄搬進空位，P 剩下的是原本 P 的子矩陣)
    void remove(Slot slot);
    bool contains(Slot slot) const;
    int column(Slot slot) const;   // X 的欄位；不在狀態裡丟例外
    int num_vectors() const { return static_cast<int>(col_slot_.size()); }

    // 把 P 轉到量測需要的誤差定義 (is_pre = true)，或轉回來 (false)。
    // 量測的 frame 跟狀態相同 → 需要 Left-Invariant 誤差；不同 → Right-Invariant。
    Eigen::MatrixXd& covariance_processing(Eigen::MatrixXd& P, FrameType block_frame_type, bool is_pre);
    // 通用的誤差座標轉換：to_left = true 把 RI 的 P 轉成 LI，false 反過來 (X 決定 Adjoint)
    static void change_error_type(Eigen::MatrixXd& P, const Eigen::MatrixXd& X, int dim_theta, bool to_left);

    // dimensions and indices
    int dim_theta() const { return Theta_.size(); } // 6 或 0
    int dim_X() const { return X_.cols(); } // n + 3
    int dim_P() const { return P_.rows(); } // 3*(n+1) + dim_theta
    int P_Xidx(int offset) const { return DIM_THETA + offset; } // 基礎狀態在 P 中的起始索引 (0: R, 3: v, 6: p)
    int P_Xvecidx(int col_idx) const { return BASE_DIM_P + 3*(col_idx - BASE_DIM_X); } // X 第 col_idx 欄在 P 的索引

    // ---------------------------------------------------------------------
    // 原始存取 (內部 frame 的量)
    // ---------------------------------------------------------------------
    Eigen::Matrix3d get_rotation() const { return X_.block<3, 3>(0, 0); }
    Eigen::Vector3d get_velocity() const { return X_.block<3, 1>(0, 3); }
    Eigen::Vector3d get_position() const { return X_.block<3, 1>(0, 4); }
    Eigen::Vector3d get_vector(int col_idx) const { return X_.block<3, 1>(0, col_idx); }
    // 沒有估 bias 時回傳 0
    Eigen::Vector3d get_bg() const { return DIM_THETA ? Eigen::Vector3d(Theta_.head<3>()) : Eigen::Vector3d::Zero(); }
    Eigen::Vector3d get_ba() const { return DIM_THETA ? Eigen::Vector3d(Theta_.tail<3>()) : Eigen::Vector3d::Zero(); }

    const Eigen::VectorXd& get_theta() const { return Theta_; }
    const Eigen::MatrixXd& get_X() const { return X_; }
    const Eigen::MatrixXd& get_P() const { return P_; }
    const Eigen::MatrixXd& get_Q() const { return Q_; }

    void set_rotation(const Eigen::Matrix3d& R) { X_.block<3, 3>(0, 0) = R;}
    void set_velocity(const Eigen::Vector3d& v) { X_.block<3, 1>(0, 3) = v;}
    void set_position(const Eigen::Vector3d& p) { X_.block<3, 1>(0, 4) = p; }
    void set_vector(int col_idx, const Eigen::Vector3d& vec) { X_.block<3, 1>(0, col_idx) = vec; }

    // 維度必須跟目前的狀態一樣 (增減擴增向量請用 augment / remove)，否則丟 std::invalid_argument
    void set_theta(const Eigen::VectorXd& theta);
    void set_X(const Eigen::MatrixXd& X);
    void set_P(const Eigen::MatrixXd& P);
    // IMU 白噪聲的功率譜密度 (密度², IMU frame)
    void set_Q_imu(const Eigen::Vector3d& gyro_var, const Eigen::Vector3d& accel_var) {
        Q_.block<3,3>(DIM_THETA, DIM_THETA) = gyro_var.asDiagonal();
        Q_.block<3,3>(DIM_THETA + 3, DIM_THETA + 3) = accel_var.asDiagonal();
    }
    // 單一擴增狀態 (例如接觸點 d) 的過程噪聲 (base frame)，可以每一步改。
    // block->process_noise 只在狀態剛加入時寫一次，這個函式用來覆蓋它。
    void set_Q_vec(Slot slot, const Eigen::Matrix3d& q) { set_Q_vec(column(slot), q); }
    void set_Q_vec(int col_idx, const Eigen::Matrix3d& q) {
        const int i = P_Xvecidx(col_idx);
        Q_.block<3,3>(i, i) = q;
    }

    // ---------------------------------------------------------------------
    // World / Base 的量 (跟內部 frame 無關)
    // ---------------------------------------------------------------------
    Eigen::Matrix3d world_orientation() const {  // R_wb：base → world
        if (frame_internal == FrameType::Body) { return get_rotation().transpose(); }
        return get_rotation();
    }
    Eigen::Quaterniond world_orientation_quat() const {
        return Eigen::Quaterniond(world_orientation()).normalized();
    }
    Eigen::Vector3d world_lin_vel() const {
        if (frame_internal == FrameType::World) { return get_velocity(); }
        return -get_rotation().transpose() * get_velocity();
    }
    Eigen::Vector3d world_position() const {
        if (frame_internal == FrameType::World) { return get_position(); }
        return -get_rotation().transpose() * get_position();
    }
    Eigen::Vector3d world_vector(int col_idx) const {  // 擴增向量 (例如接觸點) 的 world 座標
        if (frame_internal == FrameType::World) { return get_vector(col_idx); }
        return -get_rotation().transpose() * get_vector(col_idx);
    }
    // 用 world 量設定狀態 (擴增向量不動)
    void set_world_state(const Eigen::Matrix3d& R_wb, const Eigen::Vector3d& v_w, const Eigen::Vector3d& p_w);
    // 整個 X 的 world 版本 (Body frame 時 = X⁻¹)
    Eigen::MatrixXd world_X() const;

    // --- Isaac Lab Standard Observation Mapping (base frame) ---
    Eigen::Vector3d base_lin_vel() const {
        if (frame_internal == FrameType::Body) { return -get_velocity(); }
        return get_rotation().transpose() * get_velocity();
    }
    Eigen::Vector3d base_ang_vel(const Eigen::Vector3d& w_raw) const {
        return R_imu_in_base * (w_raw - get_bg());
    }
    Eigen::Vector3d projected_gravity() const {  // 重力方向 (單位向量) 在 base frame
        if (frame_internal == FrameType::World) {
            return -get_rotation().row(2).transpose();
        }
        return -get_rotation().col(2);
    }
};
} // namespace inekf

#endif
