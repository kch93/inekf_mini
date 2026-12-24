#include "inekf_mini/contact_aided_inekf.h"

#include <stdexcept>
#include <string>

#include "inekf_mini/math/lie_group.hpp"

namespace inekf {
namespace {
// 接觸點量測：data = R_wbᵀ (d − p) (base frame)，b = [0 0 1 −1]
class ContactBlock : public DynamicCorrectionBlock {
public:
    ContactBlock(int n, double velocity_std, bool use_leaving) {
        b << 0.0, 0.0, 1.0, -1.0;
        frame_type = FrameType::Body;
        process_noise = Eigen::Matrix3d::Identity() * velocity_std * velocity_std;
        use_leaving_obs = use_leaving;
        obs.resize(n);
    }
};
}  // namespace

ContactAidedInEKF::ContactAidedInEKF(int num_contacts, const Config& config)
    : config_(config), state_(config.state, config.frame, config.error) {
    if (num_contacts < 0) throw std::invalid_argument("ContactAidedInEKF: num_contacts 不能是負的");
    contacts_ = registry_.addBlock<ContactBlock>(num_contacts, config.contact_velocity_std,
                                                 config.correct_on_contact_release);
}

void ContactAidedInEKF::setState(const Eigen::Matrix3d& R_world_base, const Eigen::Vector3d& v_world,
                                 const Eigen::Vector3d& p_world) {
    state_.set_world_state(R_world_base, v_world, p_world);
}

void ContactAidedInEKF::initializeFromStaticImu(const Eigen::Vector3d& mean_gyro, const Eigen::Vector3d& mean_acc) {
    state_.initialize_from_static_imu(mean_gyro, mean_acc);
}

void ContactAidedInEKF::clearContacts() {
    for (auto& ob : contacts_->obs) ob.is_active = false;
    state_.update_structure(registry_.blocks);
}

void ContactAidedInEKF::propagate(const Eigen::Vector3d& gyro, const Eigen::Vector3d& accel, double dt) {
    if (diverged_) return;
    state_.propagate(gyro, accel, dt);
    checkFinite();
}

void ContactAidedInEKF::correctContacts(const std::vector<ContactMeasurement>& contacts) {
    if (diverged_) return;
    if (static_cast<int>(contacts.size()) != numContacts())
        throw std::invalid_argument("ContactAidedInEKF::correctContacts: 需要 " + std::to_string(numContacts()) +
                                    " 個接觸量測，收到 " + std::to_string(contacts.size()));
    for (int i = 0; i < numContacts(); ++i) {
        auto& ob = contacts_->obs[i];
        ob.is_active = contacts[i].active;
        ob.data = contacts[i].position;
        ob.noise = contacts[i].covariance;
    }
    contacts_->correct(state_);
    const Eigen::Matrix3d q_default =
        Eigen::Matrix3d::Identity() * config_.contact_velocity_std * config_.contact_velocity_std;
    for (int i = 0; i < numContacts(); ++i) {
        const int col = *contacts_->obs[i].index_ptr;
        if (col != -1) state_.set_Q_vec(col, contacts[i].velocity_covariance.value_or(q_default));
    }
    checkFinite();
}

void ContactAidedInEKF::correctPosition(const Eigen::Vector3d& p_world, const Eigen::Matrix3d& cov_world) {
    if (diverged_) return;
    CorrectionBlock blk;
    blk.frame_type = FrameType::World;
    blk.b << 0, 0, 1;  // world 狀態：y = p (left)；body 狀態：y = −R_bᵀ p_b (right)
    blk.obs.resize(1);
    blk.obs[0].data = p_world;
    blk.obs[0].noise = cov_world;
    blk.correct(state_);
    checkFinite();
}

void ContactAidedInEKF::correctBodyVelocity(const Eigen::Vector3d& v_base, const Eigen::Matrix3d& cov_base) {
    if (diverged_) return;
    CorrectionBlock blk;
    blk.frame_type = FrameType::Body;
    blk.b << 0, -1, 0;  // world 狀態：y = Rᵀ v (right)；body 狀態：y = −v_b (left)
    blk.obs.resize(1);
    blk.obs[0].data = v_base;
    blk.obs[0].noise = cov_base;
    blk.correct(state_);
    checkFinite();
}

bool ContactAidedInEKF::contactInState(int i) const {
    return *contacts_->obs.at(i).index_ptr != -1;
}

Eigen::Vector3d ContactAidedInEKF::contactPosition(int i) const {
    const int col = *contacts_->obs.at(i).index_ptr;
    if (col == -1) throw std::out_of_range("ContactAidedInEKF::contactPosition: 接觸點 " + std::to_string(i) + " 不在狀態裡");
    return state_.world_vector(col);
}

Eigen::MatrixXd ContactAidedInEKF::covarianceWorldRI() const {
    // 此設定的 [δθ; ξ] → World-RI 的 [δθ; ξ_R]
    //   World-LI: ξ_R = Ad(X_w) ξ_L     Body-LI: ξ_R = −ξ     Body-RI: ξ_R = −Ad(X_w) ξ
    const Eigen::MatrixXd& P = state_.get_P();
    const bool world = state_.frame_type() == FrameType::World;
    const bool ri = state_.error_type() == ErrorType::RightInvariant;
    if (world && ri) return P;
    const int n = state_.dim_P(), nt = state_.dim_theta();
    Eigen::MatrixXd T = Eigen::MatrixXd::Identity(n, n);
    if (ri == world) {
        T.bottomRightCorner(n - nt, n - nt) *= -1.0;  // Body-LI
    } else {
        T.bottomRightCorner(n - nt, n - nt) = SEk3::adjoint(state_.world_X()) * (world ? 1.0 : -1.0);
    }
    return T * P * T.transpose();
}

Eigen::Matrix3d ContactAidedInEKF::rotationCovariance() const {
    const int i = state_.P_Xidx(0);
    return covarianceWorldRI().block<3, 3>(i, i);
}

// RI 誤差：t = Exp(ξ) t̂ ≈ t̂ + ξ_R × t̂ + ξ_t → δt = ξ_t − [t̂]× ξ_R
Eigen::Matrix3d ContactAidedInEKF::velocityCovariance() const {
    const Eigen::MatrixXd P = covarianceWorldRI();
    const int iR = state_.P_Xidx(0), it = state_.P_Xidx(3);
    Eigen::Matrix<double, 3, 6> J;
    J << -SO3::hat(velocity()), Eigen::Matrix3d::Identity();
    Eigen::Matrix<double, 6, 6> Psub;
    Psub << P.block<3, 3>(iR, iR), P.block<3, 3>(iR, it), P.block<3, 3>(it, iR), P.block<3, 3>(it, it);
    return J * Psub * J.transpose();
}

Eigen::Matrix3d ContactAidedInEKF::positionCovariance() const {
    const Eigen::MatrixXd P = covarianceWorldRI();
    const int iR = state_.P_Xidx(0), it = state_.P_Xidx(6);
    Eigen::Matrix<double, 3, 6> J;
    J << -SO3::hat(position()), Eigen::Matrix3d::Identity();
    Eigen::Matrix<double, 6, 6> Psub;
    Psub << P.block<3, 3>(iR, iR), P.block<3, 3>(iR, it), P.block<3, 3>(it, iR), P.block<3, 3>(it, it);
    return J * Psub * J.transpose();
}

void ContactAidedInEKF::checkFinite() {
    if (!state_.get_X().allFinite() || !state_.get_P().allFinite() || !state_.get_theta().allFinite()) diverged_ = true;
}

}  // namespace inekf
