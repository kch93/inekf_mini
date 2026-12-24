// Contact-Aided Proprioceptive Estimation

#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/imu.hpp>
#include <sensor_msgs/msg/joint_state.hpp>
#include <nav_msgs/msg/odometry.hpp>
#include <tf2_ros/transform_broadcaster.h>
#include <geometry_msgs/msg/transform_stamped.hpp>

#include "inekf_mini/robot_state.h"
#include "inekf_mini/correction.h"
#include "inekf_mini/math/welford.hpp"

#include <pinocchio/parsers/urdf.hpp>
#include <pinocchio/algorithm/kinematics.hpp>
#include <pinocchio/algorithm/frames.hpp>

#include "inEKF_mini/cassie_kinematics_block.h"

class InEKFNode : public rclcpp::Node {
public:
    InEKFNode() : Node("inekf_estimator_node") {
        // 1. 初始化設定與狀態
        inekf::RobotStateConfig config;
        config.bias_estimate_enable = true;
        config.rot_init_std = 0.01;
        config.vel_init_std = 0.1;
        config.pos_init_std = 0.01;
        
        // 採用 World Frame 與 Right-Invariant，適合人形機器人底盤估測
        state_ = std::make_shared<inekf::RobotState>(config, inekf::FrameType::World, inekf::ErrorType::RightInvariant);
        // 2. 註冊修正塊
        std::string urdf_path = "src/inEKF_mini/cassie_description/urdf/cassie.urdf";
        cassie_block_ = registry_.addBlock<CassieKinematicsCorrection>(urdf_path);

        // 3. ROS 通訊介面
        imu_sub_ = this->create_subscription<sensor_msgs::msg::Imu>(
            "/imu/data", 1000, std::bind(&InEKFNode::imu_callback, this, std::placeholders::_1));
        
        joint_sub_ = this->create_subscription<sensor_msgs::msg::JointState>(
            "/joint_states", 100, std::bind(&InEKFNode::joint_callback, this, std::placeholders::_1));

        odom_pub_ = this->create_publisher<nav_msgs::msg::Odometry>("/inekf/odometry", 10);
        tf_broadcaster_ = std::make_unique<tf2_ros::TransformBroadcaster>(*this);

        RCLCPP_INFO(this->get_logger(), "InEKF Humanoid Estimator Initialized.");
    }

private:
    rclcpp::Subscription<sensor_msgs::msg::Imu>::SharedPtr imu_sub_;
    rclcpp::Subscription<sensor_msgs::msg::JointState>::SharedPtr joint_sub_;
    rclcpp::Publisher<nav_msgs::msg::Odometry>::SharedPtr odom_pub_;
    std::unique_ptr<tf2_ros::TransformBroadcaster> tf_broadcaster_;
    

    /* inekf */
    std::shared_ptr<inekf::RobotState> state_;
    inekf::CorrectionRegistry registry_;
    // propagation
    rclcpp::Time last_imu_time_;
    bool is_calibrated_ = false;
    inekf::Welford<3> w_welford_; // angular_velocity
    inekf::Welford<3> a_welford_; // linear_acceleration
    double imu_time_const = 0.1; // 100ms 的特徵時間
    // correction blocks
    std::shared_ptr<CassieKinematicsCorrection> cassie_block_;

    Eigen::VectorXd latest_q_raw_ = Eigen::VectorXd::Zero(14);
    Eigen::Vector2i latest_contact_ = Eigen::Vector2i::Zero();
    bool has_new_joint_data_ = false;

    Eigen::Vector2i get_contact_status() {
        // 實務上之後要在這裡接動量觀測器(MO)
        // 目前先暫時寫死雙腳著地(1, 1)，確保 filter 能直接跑
        return Eigen::Vector2i(1, 1);
    }

    void welford_imu_calibration(const Eigen::Vector3d& w_raw, const Eigen::Vector3d& a_raw) {
        if (w_welford_.count() < 500) {
            w_welford_.update(w_raw);
            a_welford_.update(a_raw);
        } else {
            state_->reset(w_welford_.mean(), a_welford_.mean(), w_welford_.variance(), a_welford_.variance());
            is_calibrated_ = true;
            Eigen::Vector3d wb = w_welford_.mean();  Eigen::Vector3d w_var = w_welford_.variance();
            Eigen::Vector3d ab = a_welford_.mean();  Eigen::Vector3d a_var = a_welford_.variance();
            RCLCPP_INFO(this->get_logger(), "--- InEKF Calibration Complete ---");
            RCLCPP_INFO(this->get_logger(), "Gyro  Bias: [%.4f, %.4f, %.4f]", wb.x(), wb.y(), wb.z());
            RCLCPP_INFO(this->get_logger(), "Gyro  Var : [%.4f, %.4f, %.4f]", w_var.x(), w_var.y(), w_var.z());
            RCLCPP_INFO(this->get_logger(), "Accel Mean: [%.4f, %.4f, %.4f] (Gravity included)", ab.x(), ab.y(), ab.z());
            RCLCPP_INFO(this->get_logger(), "Accel Var : [%.4f, %.4f, %.4f]", a_var.x(), a_var.y(), a_var.z());
        }            
    }

    void imu_callback(const sensor_msgs::msg::Imu::SharedPtr msg) {
        rclcpp::Time current_time = msg->header.stamp;
        Eigen::Vector3d w_raw(msg->angular_velocity.x, msg->angular_velocity.y, msg->angular_velocity.z);
        Eigen::Vector3d a_raw(msg->linear_acceleration.x, msg->linear_acceleration.y, msg->linear_acceleration.z);

        double dt = (current_time - last_imu_time_).seconds();
        last_imu_time_ = current_time;
        if (dt <= 0 || dt > 0.1) return;
        // welford dynamic noise estimation
        if (!is_calibrated_) { welford_imu_calibration(w_raw, a_raw); return;}
        double adaptive_alpha = std::min(dt / imu_time_const, 1.0);
        w_welford_.update_weighted(w_raw, adaptive_alpha);
        a_welford_.update_weighted(a_raw, adaptive_alpha);

        // Propagation
        state_->set_Q_imu(w_welford_.variance(), a_welford_.variance());
        state_->propagate(w_raw, a_raw, dt);

        // 2. 【分頻核心】檢查這段期間內，有沒有低頻的關節更新進來？
        if (has_new_joint_data_) {
            cassie_block_->set_measurements(latest_q_raw_, latest_contact_);
            cassie_block_->correct(*state_);
            has_new_joint_data_ = false; // 清除旗標
        }

        publish_state(current_time);
    }

    void joint_callback(const sensor_msgs::msg::JointState::SharedPtr msg) {
        if (!is_calibrated_) return;

        // 【極快】只做資料對齊與快取，不做任何矩陣或濾波運算
        for (size_t i = 0; i < 14; ++i) {
            latest_q_raw_[i] = msg->position[i]; // 實務上要加前面提過的 Name Mapping
        }
        // 假設從別處或閾值拿到 contact
        latest_contact_ = get_contact_status(); 
        
        has_new_joint_data_ = true; // 舉起標記旗標
    }

    void publish_state(const rclcpp::Time& stamp) {
        Eigen::Matrix3d R = state_->get_rotation();
        Eigen::Vector3d p = state_->get_position();
        Eigen::Vector3d v = state_->get_velocity();
        Eigen::Quaterniond q(R);

        // Publish Odometry
        auto odom = nav_msgs::msg::Odometry();
        odom.header.stamp = stamp;
        odom.header.frame_id = "world";
        odom.child_frame_id = "base_link";

        odom.pose.pose.position.x = p.x();
        odom.pose.pose.position.y = p.y();
        odom.pose.pose.position.z = p.z();
        odom.pose.pose.orientation.w = q.w();
        odom.pose.pose.orientation.x = q.x();
        odom.pose.pose.orientation.y = q.y();
        odom.pose.pose.orientation.z = q.z();

        odom.twist.twist.linear.x = v.x();
        odom.twist.twist.linear.y = v.y();
        odom.twist.twist.linear.z = v.z();

        odom_pub_->publish(odom);

        // Publish TF
        geometry_msgs::msg::TransformStamped t;
        t.header.stamp = stamp;
        t.header.frame_id = "world";
        t.child_frame_id = "base_link";
        t.transform.translation.x = p.x();
        t.transform.translation.y = p.y();
        t.transform.translation.z = p.z();
        t.transform.rotation.w = q.w();
        t.transform.rotation.x = q.x();
        t.transform.rotation.y = q.y();
        t.transform.rotation.z = q.z();
        
        tf_broadcaster_->sendTransform(t);
    }
};

int main(int argc, char **argv) {
    rclcpp::init(argc, argv);
    auto node = std::make_shared<InEKFNode>();
    rclcpp::spin(node); 
    rclcpp::shutdown();
    return 0;
}