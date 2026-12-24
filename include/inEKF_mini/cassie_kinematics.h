// cassie_kinematics.h —— Cassie 腿部正運動學 (Pinocchio)，產生 InEKF 需要的接觸量測
//
// 跟濾波器無關：輸入關節角 / 角速度與 base 的速度，輸出每隻腳在 pelvis frame 的位置、
// 共變異數 (編碼器雜訊經 Jacobian 傳播) 與腳的 world 速度大小 (給 ZUPT 判斷接觸用)。
#pragma once

#include <array>
#include <memory>
#include <string>
#include <vector>

#include <pinocchio/multibody.hpp>
#include <pinocchio/parsers/urdf.hpp>
#include <pinocchio/algorithm/frames.hpp>
#include <pinocchio/algorithm/jacobian.hpp>
#include <pinocchio/algorithm/kinematics.hpp>

class CassieKinematics {
public:
    struct Foot {
        Eigen::Vector3d position = Eigen::Vector3d::Zero();      // 腳相對 pelvis，pelvis frame
        Eigen::Matrix3d covariance = Eigen::Matrix3d::Identity();
        double speed = 0.0;                                       // 腳的 world 速度大小 [m/s]
    };

    // encoder_var：關節角的變異數 [rad²]；model_error_std：運動學模型本身的誤差 [m] (等向)。
    // Cassie 的小腿 / 腳跟彈簧與閉鏈連桿不在這個 URDF 裡，腳的位置誤差比編碼器雜訊推出來的大，
    // 尤其是垂直方向 (腿伸直時，關節角誤差幾乎只影響水平位置)。0.05 是在資料集上掃過的值：
    // 只用編碼器雜訊 (≈ 0) 時垂直速度 RMSE 0.18 m/s，0.05 時 0.008 m/s。
    explicit CassieKinematics(const std::string& urdf_path, double encoder_var = 1e-3, double model_error_std = 0.05)
        : encoder_var_(encoder_var), model_var_(model_error_std * model_error_std) {
        pinocchio::urdf::buildModel(urdf_path, pinocchio::JointModelFreeFlyer(), model_);
        data_ = std::make_unique<pinocchio::Data>(model_);
        pelvis_id_ = model_.getFrameId("pelvis");
        toe_ids_ = {model_.getFrameId("left_toe"), model_.getFrameId("right_toe")};
        // 資料檔的 14 個關節順序
        const std::vector<std::string> joint_names = {
            "hip_abduction_left", "hip_rotation_left", "hip_flexion_left", "knee_joint_left",
            "knee_to_shin_left", "ankle_joint_left", "toe_joint_left",
            "hip_abduction_right", "hip_rotation_right", "hip_flexion_right", "knee_joint_right",
            "knee_to_shin_right", "ankle_joint_right", "toe_joint_right"};
        for (const auto& name : joint_names) {
            const auto jid = model_.getJointId(name);
            q_indices_.push_back(model_.idx_qs[jid]);   // 連續關節 (revolute unbounded) 用 cos / sin 兩個座標
            dq_indices_.push_back(model_.idx_vs[jid]);
        }
    }

    // q_raw / dq_raw：14 個關節；v_base / w_base：base frame 的線速度與角速度 (算腳速度用)
    std::array<Foot, 2> compute(const Eigen::VectorXd& q_raw, const Eigen::VectorXd& dq_raw,
                                const Eigen::Vector3d& v_base, const Eigen::Vector3d& w_base) {
        Eigen::VectorXd q = pinocchio::neutral(model_);
        Eigen::VectorXd dq = Eigen::VectorXd::Zero(model_.nv);
        for (size_t i = 0; i < q_indices_.size(); ++i) {
            q[q_indices_[i]] = std::cos(q_raw[i]);
            q[q_indices_[i] + 1] = std::sin(q_raw[i]);
            dq[dq_indices_[i]] = dq_raw[i];
        }
        dq.segment<3>(0) = v_base;  // free-flyer 的速度在 base 的 local frame
        dq.segment<3>(3) = w_base;

        pinocchio::forwardKinematics(model_, *data_, q, dq);
        pinocchio::computeJointJacobians(model_, *data_, q);
        pinocchio::updateFramePlacements(model_, *data_);
        const auto& oM_pelvis = data_->oMf[pelvis_id_];
        const Eigen::Matrix3d R_pelvis_T = oM_pelvis.rotation().transpose();

        std::array<Foot, 2> feet;
        for (int i = 0; i < 2; ++i) {
            const auto toe = toe_ids_[i];
            feet[i].position = oM_pelvis.actInv(data_->oMf[toe]).translation();
            feet[i].speed =
                pinocchio::getFrameVelocity(model_, *data_, toe, pinocchio::LOCAL_WORLD_ALIGNED).linear().norm();
            // 編碼器雜訊 → 腳位置雜訊：J_q diag(σ²) J_qᵀ (只取關節的 14 欄)
            Eigen::Matrix<double, 6, Eigen::Dynamic> J(6, model_.nv);
            J.setZero();
            pinocchio::getFrameJacobian(model_, *data_, toe, pinocchio::LOCAL_WORLD_ALIGNED, J);
            const Eigen::Matrix<double, 3, 14> J_body = R_pelvis_T * J.block(0, 6, 3, 14);
            feet[i].covariance = encoder_var_ * J_body * J_body.transpose() + Eigen::Matrix3d::Identity() * model_var_;
        }
        return feet;
    }

private:
    pinocchio::Model model_;
    std::unique_ptr<pinocchio::Data> data_;
    std::vector<int> q_indices_, dq_indices_;
    pinocchio::FrameIndex pelvis_id_;
    std::array<pinocchio::FrameIndex, 2> toe_ids_;
    double encoder_var_;
    double model_var_;
};
