// test_contact_aided_inekf.cpp —— 高階 API 的行為與統計一致性
//
// 一致性 (NEES)：如果 P 是真的誤差共變異數，e_kᵀ P_k⁻¹ e_k 的期望值 = 狀態維度。
// 模擬：真值用跟濾波器相同的零階保持模型產生 (IMU 雜訊、bias 隨機遊走、腳交替接觸)，
// 初值從初始共變異數抽樣，四種 frame / error 組合都跑。
#include <gtest/gtest.h>

#include <cmath>

#include "inekf_mini/contact_aided_inekf.h"
#include "test_helpers.hpp"

using namespace inekf_test;
using inekf::ContactAidedInEKF;
using inekf::ContactMeasurement;
using inekf::ErrorType;
using inekf::FrameType;

namespace {

const Vector3d kG(0, 0, -9.80665);

struct Sim {
    // 真值
    Matrix3d R = Matrix3d::Identity();
    Vector3d v = Vector3d::Zero(), p = Vector3d(0, 0, 0.3);
    Vector3d bg = Vector3d::Zero(), ba = Vector3d::Zero();
    std::vector<Vector3d> feet;
    std::vector<bool> stance;
};

ContactAidedInEKF::Config makeConfig(FrameType f, ErrorType e, std::mt19937& rng) {
    ContactAidedInEKF::Config c;
    c.frame = f;
    c.error = e;
    c.state.R_imu_in_base = randomRotation(rng);
    c.state.p_imu_in_base = Vector3d(0.05, -0.02, 0.03);
    c.state.gyro_noise_std = 2e-3;
    c.state.accel_noise_std = 2e-2;
    c.state.gyro_bias_std = 1e-4;
    c.state.accel_bias_std = 1e-3;
    c.state.rot_init_std = 0.02;
    c.state.vel_init_std = 0.05;
    c.state.pos_init_std = 0.02;
    c.state.bg_init_std = 5e-3;
    c.state.ba_init_std = 5e-2;
    c.contact_velocity_std = 1e-3;
    return c;
}

// 一個 run：回傳每一步 base 狀態 [δθ; ξ_R; ξ_v; ξ_p] (World-RI 座標) 的 NEES 平均
double runNees(FrameType f, ErrorType e, unsigned seed, int steps, double* final_pos_err = nullptr) {
    std::mt19937 rng(seed);
    const auto cfg = makeConfig(f, e, rng);
    ContactAidedInEKF filt(4, cfg);
    const double dt = 0.005;
    std::normal_distribution<double> nd(0.0, 1.0);
    // 回傳型別一定要寫 Vector3d：用 auto 會回傳參照到暫存物件的 Eigen 運算式 (懸空)
    auto nvec = [&](double s) -> Vector3d { return Vector3d(nd(rng), nd(rng), nd(rng)) * s; };

    Sim sim;
    sim.R = inekf::SO3::Exp(Vector3d(0.05, -0.03, 0.4));
    sim.bg = nvec(cfg.state.bg_init_std);
    sim.ba = nvec(cfg.state.ba_init_std);
    const double hx = 0.2, hy = 0.12;
    for (int i = 0; i < 4; ++i) {
        const Vector3d off((i < 2 ? hx : -hx), (i % 2 == 0 ? hy : -hy), -0.3);
        sim.feet.push_back(sim.p + sim.R * off);
        sim.stance.push_back(true);
    }

    // 初值 = 真值 + 從初始 P 抽樣 (用 World-RI 座標的 P 抽，再轉成濾波器自己的誤差)
    filt.setState(sim.R, sim.v, sim.p);
    {
        inekf::RobotState& s = filt.state();
        VectorXd th(6);
        th << sim.bg, sim.ba;
        s.set_theta(th);
        const MatrixXd P = filt.covarianceWorldRI();
        Eigen::LLT<MatrixXd> L(P);
        VectorXd z(P.rows());
        for (int i = 0; i < z.size(); ++i) z(i) = nd(rng);
        const VectorXd eRI = L.matrixL() * z;
        // World-RI 擾動：X_est = Exp(−ξ) X_true，θ_est = θ_true − δθ
        MatrixXd Xw = s.world_X();
        Xw = inekf::SEk3::Exp(-eRI.tail(9)) * Xw;
        s.set_world_state(Xw.block<3, 3>(0, 0), Xw.col(3).head<3>(), Xw.col(4).head<3>());
        s.set_theta(th - eRI.head(6));
    }

    const Matrix3d& Rib = cfg.state.R_imu_in_base;
    const Vector3d& r = cfg.state.p_imu_in_base;
    const double sg = cfg.state.gyro_noise_std / std::sqrt(dt), sa = cfg.state.accel_noise_std / std::sqrt(dt);
    const double meas_std = 0.005;
    double nees_sum = 0;
    int nees_n = 0;
    for (int k = 0; k < steps; ++k) {
        const double t = k * dt;
        // base frame 的角速度與加速度 (平滑的晃動 + 前進)
        const Vector3d w(0.8 * std::sin(2.1 * t), 0.6 * std::cos(1.7 * t), 0.5 * std::sin(0.9 * t));
        const Vector3d a_world_des(0.4 * std::cos(1.3 * t) - 0.5 * sim.v.x(), 0.3 * std::sin(1.1 * t) - 0.5 * sim.v.y(),
                                   0.2 * std::sin(2.3 * t) - 2.0 * (sim.p.z() - 0.3) - 1.0 * sim.v.z());
        const Vector3d a = sim.R.transpose() * (a_world_des - kG);  // 比力 (base frame)
        // 原始 IMU
        const Vector3d w_raw = Rib.transpose() * w + sim.bg + nvec(sg);
        const Vector3d a_raw = Rib.transpose() * (a + w.cross(w.cross(r))) + sim.ba + nvec(sa);
        // 真值傳播 (跟濾波器同一個零階保持模型)
        const Vector3d phi = w * dt;
        const Matrix3d R0 = sim.R;
        sim.p += sim.v * dt + (R0 * inekf::GammaSO3(phi, 2) * a + 0.5 * kG) * dt * dt;
        sim.v += (R0 * inekf::GammaSO3(phi, 1) * a + kG) * dt;
        sim.R = R0 * inekf::GammaSO3(phi, 0);
        sim.bg += nvec(cfg.state.gyro_bias_std * std::sqrt(dt));
        sim.ba += nvec(cfg.state.accel_bias_std * std::sqrt(dt));

        filt.propagate(w_raw, a_raw, dt);

        // 接觸：兩組對角腳輪流擺動 (擺動 0.25 s、雙支撐 0.15 s)，落地點重新放在身體下方
        const double phase = std::fmod(t, 0.8);
        for (int i = 0; i < 4; ++i) {
            const bool group_a = (i == 0 || i == 3);
            const bool swing = group_a ? (phase > 0.15 && phase < 0.4) : (phase > 0.55);
            if (!swing && !sim.stance[i]) {
                const Vector3d off((i < 2 ? hx : -hx), (i % 2 == 0 ? hy : -hy), 0.0);
                Vector3d foot = sim.p + sim.R * off;
                foot.z() = sim.p.z() - 0.3;
                sim.feet[i] = foot;
            }
            sim.stance[i] = !swing;
        }
        std::vector<ContactMeasurement> cm(4);
        for (int i = 0; i < 4; ++i) {
            cm[i].active = sim.stance[i];
            cm[i].position = sim.R.transpose() * (sim.feet[i] - sim.p) + nvec(meas_std);
            cm[i].covariance = Matrix3d::Identity() * meas_std * meas_std;
        }
        filt.correctContacts(cm);
        EXPECT_FALSE(filt.diverged());

        // NEES (base 狀態)
        const MatrixXd P = filt.covarianceWorldRI().topLeftCorner(15, 15);
        MatrixXd Xt = MatrixXd::Identity(5, 5), Xe = MatrixXd::Identity(5, 5);
        Xt.block<3, 3>(0, 0) = sim.R;
        Xt.col(3).head<3>() = sim.v;
        Xt.col(4).head<3>() = sim.p;
        Xe.block<3, 3>(0, 0) = filt.rotation();
        Xe.col(3).head<3>() = filt.velocity();
        Xe.col(4).head<3>() = filt.position();
        VectorXd err(15);
        err.head<3>() = sim.bg - filt.gyroBias();
        err.segment<3>(3) = sim.ba - filt.accelBias();
        err.tail(9) = inekf::SEk3::Log(Xt * inekf::SEk3::inverse(Xe));
        const double nk = err.dot(P.ldlt().solve(err));
        nees_sum += nk;
        ++nees_n;
    }
    if (final_pos_err) *final_pos_err = (filt.position() - sim.p).norm();
    return nees_sum / nees_n;
}

}  // namespace

class NeesTest : public ::testing::TestWithParam<int> {};

TEST_P(NeesTest, FilterIsConsistent) {
    const FrameType f = (GetParam() / 2 == 0) ? FrameType::World : FrameType::Body;
    const ErrorType e = (GetParam() % 2 == 0) ? ErrorType::RightInvariant : ErrorType::LeftInvariant;
    const int runs = 16;
    double mean = 0, worst_pos = 0;
    for (int k = 0; k < runs; ++k) {
        double pos_err = 0;
        mean += runNees(f, e, 1000 + k, 1200, &pos_err) / runs;
        worst_pos = std::max(worst_pos, pos_err);
    }
    // 15 維：16 個 run 的平均 NEES 落在 [0.7, 1.4] × 15 之間 (樣本變異 + 線性化誤差的餘裕)
    EXPECT_GT(mean, 0.7 * 15) << "過度保守";
    EXPECT_LT(mean, 1.4 * 15) << "過度自信";
    EXPECT_LT(worst_pos, 0.15);
    std::cout << "[ NEES ] frame=" << (f == FrameType::World ? "World" : "Body")
              << " error=" << (e == ErrorType::RightInvariant ? "RI" : "LI") << "  mean NEES = " << mean
              << " (期望 15)  最大位置誤差 = " << worst_pos << " m" << std::endl;
}

INSTANTIATE_TEST_SUITE_P(AllConfigs, NeesTest, ::testing::Values(0, 1, 2, 3));

TEST(ContactAidedInEKF, StaticInitializationRecoversTilt) {
    std::mt19937 rng(7);
    for (int trial = 0; trial < 20; ++trial) {
        for (FrameType f : {FrameType::World, FrameType::Body}) {
            ContactAidedInEKF::Config c;
            c.frame = f;
            c.state.R_imu_in_base = randomRotation(rng);
            ContactAidedInEKF filt(0, c);
            const Matrix3d R_true = randomRotation(rng, 1.0);
            const Vector3d bg = randomVec(rng, 0.01);
            const Vector3d f_imu = c.state.R_imu_in_base.transpose() * R_true.transpose() * (-kG) * 1.002;
            filt.initializeFromStaticImu(bg, f_imu);
            // 重力方向 (roll / pitch) 要對；yaw 不可觀
            EXPECT_LT((filt.rotation().row(2) - R_true.row(2)).norm(), 1e-9);
            EXPECT_LT((filt.gyroBias() - bg).norm(), 1e-12);
            // 比力多出來的 0.2% 歸給加速度計 bias
            EXPECT_NEAR(filt.accelBias().norm(), 0.002 * 9.80665, 1e-9);
            EXPECT_LT(filt.velocity().norm(), 1e-12);
            // 用初始化後的狀態傳播靜止的 IMU：速度要維持 0
            for (int k = 0; k < 100; ++k) filt.propagate(bg, f_imu, 0.01);
            EXPECT_LT(filt.velocity().norm(), 1e-9);
        }
    }
}

TEST(ContactAidedInEKF, ContactLifecycle) {
    for (FrameType f : {FrameType::World, FrameType::Body}) {
        ContactAidedInEKF::Config c;
        c.frame = f;
        ContactAidedInEKF filt(2, c);
        const Matrix3d R = inekf::SO3::Exp(Vector3d(0.1, -0.2, 0.7));
        const Vector3d p(1, 2, 0.5);
        filt.setState(R, Vector3d::Zero(), p);
        const Vector3d foot_w(1.2, 1.9, 0.0);
        std::vector<ContactMeasurement> cm(2);
        cm[0].active = true;
        cm[0].position = R.transpose() * (foot_w - p);
        filt.correctContacts(cm);
        EXPECT_TRUE(filt.contactInState(0));
        EXPECT_FALSE(filt.contactInState(1));
        EXPECT_LT((filt.contactPosition(0) - foot_w).norm(), 1e-12);
        EXPECT_THROW(filt.contactPosition(1), std::out_of_range);
        EXPECT_THROW(filt.correctContacts(std::vector<ContactMeasurement>(3)), std::invalid_argument);
        // 第二步用同一個量測修正：狀態不變
        filt.correctContacts(cm);
        EXPECT_LT((filt.position() - p).norm(), 1e-9);
        cm[0].active = false;
        filt.correctContacts(cm);
        EXPECT_FALSE(filt.contactInState(0));
        EXPECT_EQ(filt.state().dim_X(), 5);
        cm[1].active = true;
        filt.correctContacts(cm);
        EXPECT_TRUE(filt.contactInState(1));
        filt.clearContacts();
        EXPECT_FALSE(filt.contactInState(1));
        EXPECT_EQ(filt.state().dim_P(), 15);
    }
}

TEST(ContactAidedInEKF, WorksWithoutBiasEstimation) {
    ContactAidedInEKF::Config c;
    c.state.bias_estimate_enable = false;
    ContactAidedInEKF filt(1, c);
    filt.initializeFromStaticImu(Vector3d::Zero(), Vector3d(0, 0, 9.80665));
    EXPECT_EQ(filt.state().dim_P(), 9);
    EXPECT_EQ(filt.gyroBias(), Vector3d::Zero());
    EXPECT_LT((filt.angularVelocity(Vector3d(1, 2, 3)) - Vector3d(1, 2, 3)).norm(), 1e-12);
    std::vector<ContactMeasurement> cm(1);
    cm[0].active = true;
    cm[0].position = Vector3d(0.1, 0, -0.3);
    for (int k = 0; k < 50; ++k) {
        filt.propagate(Vector3d::Zero(), Vector3d(0, 0, 9.80665), 0.002);
        filt.correctContacts(cm);
    }
    EXPECT_LT(filt.velocity().norm(), 1e-6);
    EXPECT_FALSE(filt.diverged());
}

TEST(ContactAidedInEKF, PositionAndVelocityMeasurements) {
    for (int cfg = 0; cfg < 4; ++cfg) {
        ContactAidedInEKF::Config c;
        c.frame = cfg / 2 ? FrameType::Body : FrameType::World;
        c.error = cfg % 2 ? ErrorType::LeftInvariant : ErrorType::RightInvariant;
        ContactAidedInEKF filt(0, c);
        const Matrix3d R = inekf::SO3::Exp(Vector3d(0.3, 0.1, -1.0));
        filt.setState(R, Vector3d(0.5, 0, 0), Vector3d(1, 1, 1));
        const Matrix3d Pp0 = filt.positionCovariance();
        filt.correctPosition(Vector3d(1.01, 1.0, 1.0), Matrix3d::Identity() * 1e-4);
        EXPECT_GT(filt.position().x(), 1.0);
        EXPECT_LT(filt.positionCovariance().trace(), Pp0.trace());
        const Matrix3d Pv0 = filt.velocityCovariance();
        filt.correctBodyVelocity(R.transpose() * Vector3d(0.6, 0, 0), Matrix3d::Identity() * 1e-4);
        EXPECT_GT(filt.velocity().x(), 0.55);
        EXPECT_LT(filt.velocityCovariance().trace(), Pv0.trace());
    }
}

// 濾波器可以複製：複製後兩份各自跑同樣的輸入，結果要一樣；改其中一份不影響另一份
TEST(ContactAidedInEKF, CopyIsIndependent) {
    ContactAidedInEKF a(2);
    a.setState(Matrix3d::Identity(), Vector3d::Zero(), Vector3d(0, 0, 0.5));
    std::vector<ContactMeasurement> cm(2);
    cm[0].active = cm[1].active = true;
    cm[0].position = Vector3d(0.1, 0.1, -0.5);
    cm[1].position = Vector3d(0.1, -0.1, -0.5);
    a.propagate(Vector3d(0.01, 0, 0), Vector3d(0, 0, 9.8), 0.002);
    a.correctContacts(cm);
    ContactAidedInEKF b = a;
    for (int k = 0; k < 20; ++k) {
        for (auto* f : {&a, &b}) {
            f->propagate(Vector3d(0.01, 0.02, 0), Vector3d(0.1, 0, 9.8), 0.002);
            f->correctContacts(cm);
        }
    }
    EXPECT_EQ(a.state().get_X(), b.state().get_X());
    EXPECT_EQ(a.state().get_P(), b.state().get_P());
    cm[0].active = false;
    b.correctContacts(cm);
    EXPECT_TRUE(a.contactInState(0));
    EXPECT_FALSE(b.contactInState(0));
}

// slot handle：移除後失效，重用同一個 index 時舊 handle 也不會誤認
TEST(RobotStateSlots, StaleHandleIsRejected) {
    inekf::RobotState s(inekf::RobotStateConfig(), FrameType::World, ErrorType::RightInvariant);
    inekf::LinearizedRow row;
    row.terms.push_back({inekf::HTerm::Target::Position, inekf::Slot(), Matrix3d::Identity()});
    row.terms.push_back({inekf::HTerm::Target::New, inekf::Slot(), -Matrix3d::Identity()});
    row.N = Matrix3d::Identity() * 1e-4;
    const auto s1 = s.augment(Vector3d(1, 0, 0), row, ErrorType::RightInvariant, Matrix3d::Zero());
    const auto s2 = s.augment(Vector3d(2, 0, 0), row, ErrorType::RightInvariant, Matrix3d::Zero());
    EXPECT_EQ(s.column(s1), 5);
    EXPECT_EQ(s.column(s2), 6);
    s.remove(s1);
    EXPECT_FALSE(s.contains(s1));
    EXPECT_EQ(s.column(s2), 5);                       // 最後一欄搬進空位
    EXPECT_EQ(s.get_vector(5), Vector3d(2, 0, 0));
    const auto s3 = s.augment(Vector3d(3, 0, 0), row, ErrorType::RightInvariant, Matrix3d::Zero());
    EXPECT_EQ(s3.index, s1.index);                    // index 重用
    EXPECT_FALSE(s.contains(s1));                     // 但舊 handle 的 generation 不同
    EXPECT_THROW(s.column(s1), std::out_of_range);
    EXPECT_EQ(s.num_vectors(), 2);
}
