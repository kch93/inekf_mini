#ifndef CONTACT_AIDED_INEKF_H
#define CONTACT_AIDED_INEKF_H

// contact_aided_inekf.h —— 足式機器人用的高階 API (IMU 傳播 + 腿部運動學接觸修正)
//
// 用法：
//   inekf::ContactAidedInEKF::Config cfg;
//   cfg.state.R_imu_in_base = ...;                     // IMU 外參、雜訊密度
//   inekf::ContactAidedInEKF filter(4, cfg);           // 4 個接觸槽 (例如四隻腳)
//   filter.initializeFromStaticImu(mean_gyro, mean_acc);  // 或 filter.setState(R, v, p)
//   每一步：
//     filter.propagate(gyro, acc, dt);
//     filter.correctContacts(contacts);                // 每個槽：是否靜止接觸 + 腳在 base frame 的位置
//     filter.position(), filter.velocity(), filter.orientation(), ...
//
// 內部的 frame / error 組合 (World/Body × RI/LI) 只影響線性化，輸出一律是 world / base frame 的量。
// 底層的 RobotState、CorrectionBlock 仍然可以用 state() 直接存取，自訂量測照樣可以加。

#include <optional>

#include "inekf_mini/correction.h"
#include "inekf_mini/robot_state.h"

namespace inekf {

// 某個接觸槽這一步的量測
struct ContactMeasurement {
    bool active = false;                                    // 靜止接觸 (InEKF 只能用「點不動」的接觸)
    Eigen::Vector3d position = Eigen::Vector3d::Zero();     // 接觸點相對 base 的位置 (base frame，正運動學)
    Eigen::Matrix3d covariance = Eigen::Matrix3d::Identity() * 1e-4;  // position 的共變異數 (base frame)
    // 接觸點的隨機遊走 (base frame，速度的功率譜密度 [m²/s])；不給就用 Config::contact_velocity_std
    std::optional<Eigen::Matrix3d> velocity_covariance;
};

struct ContactAidedInEKFConfig {
    FrameType frame = FrameType::World;
    ErrorType error = ErrorType::RightInvariant;
    RobotStateConfig state;                 // IMU 外參、初始不確定度、雜訊密度
    double contact_velocity_std = 0.05;     // 接觸點滑動的不確定度 [m/s/√Hz]
    // 離地那一步要不要用當下的資料再修正一次 (見 DynamicCorrectionBlock::use_leaving_obs)
    bool correct_on_contact_release = false;
};

class ContactAidedInEKF {
public:
    using Config = ContactAidedInEKFConfig;

    explicit ContactAidedInEKF(int num_contacts, const Config& config = Config());
    // 內部的 correction block 存著 registry 的指標 → 不能複製或搬移 (要搬就放進 unique_ptr)
    ContactAidedInEKF(const ContactAidedInEKF&) = delete;
    ContactAidedInEKF& operator=(const ContactAidedInEKF&) = delete;

    // ---------------- 初始化 ----------------
    // 直接給 world 的姿態 (base → world)、速度、位置
    void setState(const Eigen::Matrix3d& R_world_base, const Eigen::Vector3d& v_world, const Eigen::Vector3d& p_world);
    // 靜止時用 IMU 的平均值：姿態對齊重力 (yaw = 0)、速度歸零、估 bias (有開的話)
    void initializeFromStaticImu(const Eigen::Vector3d& mean_gyro, const Eigen::Vector3d& mean_acc);
    // 把所有接觸點移出狀態 (例如重新初始化、機器人被抱起來)
    void clearContacts();

    // ---------------- 每一步 ----------------
    // gyro / accel：IMU frame 的原始量測 (accel = 比力，靜止時約 +g 向上)
    void propagate(const Eigen::Vector3d& gyro, const Eigen::Vector3d& accel, double dt);
    // contacts.size() 必須等於 numContacts()。新接觸的點這一步加入狀態，下一步開始修正。
    void correctContacts(const std::vector<ContactMeasurement>& contacts);
    // 其他常見量測
    void correctPosition(const Eigen::Vector3d& p_world, const Eigen::Matrix3d& cov_world);      // mocap / GNSS
    void correctBodyVelocity(const Eigen::Vector3d& v_base, const Eigen::Matrix3d& cov_base);    // 速度感測

    // ---------------- 輸出 (world / base frame) ----------------
    Eigen::Matrix3d rotation() const { return state_.world_orientation(); }       // R_wb：base → world
    Eigen::Quaterniond orientation() const { return state_.world_orientation_quat(); }
    Eigen::Vector3d position() const { return state_.world_position(); }
    Eigen::Vector3d velocity() const { return state_.world_lin_vel(); }            // world frame
    Eigen::Vector3d bodyVelocity() const { return state_.base_lin_vel(); }         // base frame
    Eigen::Vector3d projectedGravity() const { return state_.projected_gravity(); }
    Eigen::Vector3d gyroBias() const { return state_.get_bg(); }                   // IMU frame
    Eigen::Vector3d accelBias() const { return state_.get_ba(); }                  // IMU frame
    // 扣掉 bias、轉到 base frame 的角速度
    Eigen::Vector3d angularVelocity(const Eigen::Vector3d& gyro) const { return state_.base_ang_vel(gyro); }

    int numContacts() const { return static_cast<int>(contacts_->obs.size()); }
    bool contactInState(int i) const;
    Eigen::Vector3d contactPosition(int i) const;  // world；不在狀態裡時丟例外

    // 共變異數 (world frame 的一階誤差：R = Exp(δφ) R̂、v = v̂ + δv、p = p̂ + δp)
    Eigen::Matrix3d rotationCovariance() const;
    Eigen::Matrix3d velocityCovariance() const;
    Eigen::Matrix3d positionCovariance() const;
    // 整個 P 轉成 World-RightInvariant 的座標 (排列同 RobotState：[δθ; ξ_R; ξ_v; ξ_p; ξ_d…])
    Eigen::MatrixXd covarianceWorldRI() const;

    // 濾波器發散 (出現 NaN / Inf) 後就不再更新，需要重新建立
    bool diverged() const { return diverged_; }

    // ---------------- 低階存取 ----------------
    RobotState& state() { return state_; }
    const RobotState& state() const { return state_; }
    CorrectionRegistry& registry() { return registry_; }

private:
    void checkFinite();

    Config config_;
    RobotState state_;
    CorrectionRegistry registry_;
    std::shared_ptr<DynamicCorrectionBlock> contacts_;
    bool diverged_ = false;
};

}  // namespace inekf

#endif  // CONTACT_AIDED_INEKF_H
