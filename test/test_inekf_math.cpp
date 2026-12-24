// test_inekf_math.cpp —— inekf_mini 的數學驗證
//
// 每一項都拿解析式跟「直接擾動非線性函式」的數值結果比：
//   1. Lie 群工具：Γ_m、Exp、Adjoint 對照級數 / 矩陣指數
//   2. 傳播的均值：World 對照 RK4 積分；Body 對照 World (X_body = X_world⁻¹)
//   3. 傳播的 Φ：四種 (World/Body × RI/LI) 組合都用有限差分重建 Φ
//   4. 修正：四種組合從同一個先驗出發做同一個修正，結果要一樣；World-RI 再對照數值 H 的 EKF
//   5. 狀態擴增 (新接觸點)：F、G 用有限差分重建
//   6. 狀態縮減：移除接觸點後剩下的 P 必須是原本 P 的子矩陣
#include <gtest/gtest.h>

#include <map>
#include <memory>

#include "inekf_mini/correction.h"
#include "test_helpers.hpp"

using namespace inekf_test;
using inekf::ErrorType;
using inekf::FrameType;
using inekf::RobotState;

namespace {

const Vector3d kGravity(0, 0, -9.80665);

// 腿部運動學觀測：y = R_wᵀ (d_w − p_w) (body frame)，可以選 b3 測一般的 b 向量
struct LegBlock : inekf::DynamicCorrectionBlock {
    explicit LegBlock(int n, double scale = 1.0) {
        b << 0.0, 0.0, scale, -scale;  // y = scale · Rᵀ(d − p)
        frame_type = FrameType::Body;
        process_noise = Matrix3d::Identity() * 1e-4;
        obs.resize(n);
    }
};

// 觀測對應的 d 在 X 的欄位 (-1 = 不在狀態裡)
int colOf(const RobotState& s, const inekf::DynamicCorrectionBlock::Observation& ob) {
    return s.contains(ob.slot) ? s.column(ob.slot) : -1;
}

struct Rig {
    std::unique_ptr<RobotState> s;
    std::shared_ptr<LegBlock> leg;
};

inekf::RobotStateConfig makeConfig(std::mt19937& rng, bool lever_arm) {
    inekf::RobotStateConfig c;
    c.bias_estimate_enable = true;
    c.R_imu_in_base = randomRotation(rng);
    c.p_imu_in_base = lever_arm ? randomVec(rng, 0.2) : Vector3d::Zero();
    return c;
}

const char* name(FrameType f, ErrorType e) {
    if (f == FrameType::World) return e == ErrorType::RightInvariant ? "World-RI" : "World-LI";
    return e == ErrorType::RightInvariant ? "Body-RI" : "Body-LI";
}

const std::vector<std::pair<FrameType, ErrorType>> kAllConfigs = {
    {FrameType::World, ErrorType::RightInvariant},
    {FrameType::World, ErrorType::LeftInvariant},
    {FrameType::Body, ErrorType::RightInvariant},
    {FrameType::Body, ErrorType::LeftInvariant},
};

// 世界座標的 (R, v, p, d_i) → 依 frame 寫回狀態
void setWorldState(RobotState& s, const Matrix3d& R, const Vector3d& v, const Vector3d& p,
                   const std::vector<Vector3d>& d = {}) {
    MatrixXd X = MatrixXd::Identity(s.dim_X(), s.dim_X());
    X.block<3, 3>(0, 0) = R;
    X.col(3).head<3>() = v;
    X.col(4).head<3>() = p;
    for (size_t i = 0; i < d.size(); ++i) X.col(5 + i).head<3>() = d[i];
    s.set_X(s.frame_type() == FrameType::World ? X : inekf::SEk3::inverse(X));
}

// 把接觸點加進狀態 (透過 DynamicCorrectionBlock 的正常流程)
void addContacts(Rig& rig, const std::vector<Vector3d>& d_world, double scale = 1.0) {
    const MatrixXd Xw = worldX(*rig.s);
    const Matrix3d R = Xw.block<3, 3>(0, 0);
    const Vector3d p = Xw.col(4).head<3>();
    for (size_t i = 0; i < d_world.size(); ++i) {
        auto& ob = rig.leg->obs[i];
        ob.is_active = true;
        ob.data = scale * R.transpose() * (d_world[i] - p);
        ob.noise = Matrix3d::Identity() * 1e-4;
    }
    rig.leg->correct(*rig.s);
}

std::unique_ptr<Rig> makeRig(const inekf::RobotStateConfig& c, FrameType f, ErrorType e, int n_legs,
                             double scale = 1.0) {
    auto rig = std::make_unique<Rig>();
    rig->s = std::make_unique<RobotState>(c, f, e);
    rig->leg = std::make_shared<LegBlock>(n_legs, scale);
    return rig;
}

// 隨機的對稱正定矩陣，標準差大約 sigma
MatrixXd randomSPD(std::mt19937& rng, int n, double sigma) {
    std::normal_distribution<double> nd(0.0, 1.0);
    MatrixXd A(n, n);
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j) A(i, j) = nd(rng);
    return sigma * sigma * (A * A.transpose() / n + MatrixXd::Identity(n, n));
}

// 誤差座標轉換：此設定的 [δθ; ξ] → World-RI 的 [δθ; ξ_R]
//   World-LI: ξ_R = Ad(X_w) ξ_L        Body-LI: X̂_b⁻¹X_b = Exp(−ξ_R) → ξ_R = −ξ
//   Body-RI : X_b X̂_b⁻¹ = Exp(−ξ_L) → ξ_R = −Ad(X_w) ξ
MatrixXd toWorldRI(const RobotState& s) {
    const int n = s.dim_P(), nt = s.dim_theta();
    MatrixXd T = MatrixXd::Identity(n, n);
    const MatrixXd Ad = inekf::SEk3::adjoint(worldX(s));
    MatrixXd M = MatrixXd::Identity(n - nt, n - nt);
    const bool world = s.frame_type() == FrameType::World;
    const bool ri = s.error_type() == ErrorType::RightInvariant;
    if (world && !ri) M = Ad;
    if (!world && !ri) M = -M;
    if (!world && ri) M = -Ad;
    T.bottomRightCorner(n - nt, n - nt) = M;
    return T;
}

}  // namespace

// ---------------------------------------------------------------------------
// 1. Lie 群工具
// ---------------------------------------------------------------------------
TEST(LieGroup, GammaMatchesSeries) {
    std::mt19937 rng(1);
    for (double th : {0.0, 1e-9, 1e-7, 1e-6, 2e-6, 1e-5, 1e-4, 1e-3, 1e-2, 0.3, 1.0, 3.0}) {
        const Vector3d w = randomVec(rng).normalized() * th;
        const Matrix3d A = inekf::SO3::hat(w);
        for (int m = 0; m <= 4; ++m) {
            // Γ_m(φ) = Σ_n Aⁿ / (n+m)!
            Matrix3d S = Matrix3d::Zero(), Ak = Matrix3d::Identity();
            double fact = 1.0;
            for (int k = 1; k <= m; ++k) fact *= k;
            for (int n = 0; n < 60; ++n) {
                S += Ak / fact;
                Ak = (Ak * A).eval();
                fact *= (n + m + 1);
            }
            const double err = (inekf::GammaSO3(w, m) - S).norm();
            EXPECT_LT(err, 1e-12) << "theta=" << th << " m=" << m;
        }
    }
}

TEST(LieGroup, ExpAdjointInverse) {
    std::mt19937 rng(2);
    for (int k = 2; k <= 4; ++k) {
        VectorXd xi(3 * (k + 1));
        for (int i = 0; i < xi.size(); ++i) xi(i) = std::normal_distribution<double>(0, 0.7)(rng);
        MatrixXd hat = MatrixXd::Zero(3 + k, 3 + k);
        hat.block<3, 3>(0, 0) = inekf::SO3::hat(xi.head<3>());
        for (int i = 0; i < k; ++i) hat.block<3, 1>(0, 3 + i) = xi.segment<3>(3 + 3 * i);
        const MatrixXd X = inekf::SEk3::Exp(xi);
        EXPECT_LT((X - MatrixXd(hat.exp())).norm(), 1e-12);
        EXPECT_LT((LogSE(X) - xi).norm(), 1e-10);
        EXPECT_LT((inekf::SEk3::Log(X) - xi).norm(), 1e-10);
        const VectorXd small = xi * 1e-7;
        EXPECT_LT((inekf::SEk3::Log(inekf::SEk3::Exp(small)) - small).norm(), 1e-18);
        EXPECT_LT((inekf::SEk3::inverse(X) * X - MatrixXd::Identity(3 + k, 3 + k)).norm(), 1e-12);
        // Ad(X) ξ = (X ξ^ X⁻¹)^∨
        VectorXd eta(xi.size());
        for (int i = 0; i < eta.size(); ++i) eta(i) = std::normal_distribution<double>(0, 1)(rng);
        MatrixXd eh = MatrixXd::Zero(3 + k, 3 + k);
        eh.block<3, 3>(0, 0) = inekf::SO3::hat(eta.head<3>());
        for (int i = 0; i < k; ++i) eh.block<3, 1>(0, 3 + i) = eta.segment<3>(3 + 3 * i);
        const MatrixXd C = X * eh * inekf::SEk3::inverse(X);
        VectorXd vee(eta.size());
        vee << C(2, 1), C(0, 2), C(1, 0);
        for (int i = 0; i < k; ++i) vee.segment<3>(3 + 3 * i) = C.block<3, 1>(0, 3 + i);
        EXPECT_LT((inekf::SEk3::adjoint(X) * eta - vee).norm(), 1e-12);
        EXPECT_LT((inekf::SEk3::adjoint_inv(X) * inekf::SEk3::adjoint(X) -
                   MatrixXd::Identity(eta.size(), eta.size())).norm(), 1e-12);
    }
}

// ---------------------------------------------------------------------------
// 2. 傳播的均值
// ---------------------------------------------------------------------------
TEST(Propagation, WorldMeanMatchesRK4) {
    std::mt19937 rng(3);
    auto c = makeConfig(rng, true);
    RobotState s(c, FrameType::World, ErrorType::RightInvariant);
    const Matrix3d R0 = randomRotation(rng);
    const Vector3d v0 = randomVec(rng), p0 = randomVec(rng);
    setWorldState(s, R0, v0, p0);
    s.set_theta((VectorXd(6) << randomVec(rng, 0.01), randomVec(rng, 0.1)).finished());
    const Vector3d w_raw = randomVec(rng, 2.0), a_raw = randomVec(rng, 5.0);
    const double dt = 0.02;
    // base frame 的輸入 (bias 修正、外參、槓桿臂的向心項)
    const Vector3d w = c.R_imu_in_base * (w_raw - s.get_bg());
    const Vector3d a = c.R_imu_in_base * (a_raw - s.get_ba()) - w.cross(w.cross(c.p_imu_in_base));
    s.propagate(w_raw, a_raw, dt);

    // RK4：Ṙ = R[w]×, v̇ = R a + g, ṗ = v (R 用 Exp 積分避免離開 SO(3))
    Matrix3d R = R0;
    Vector3d v = v0, p = p0;
    const int N = 2000;
    const double h = dt / N;
    for (int i = 0; i < N; ++i) {
        const Matrix3d Rm = R * inekf::SO3::Exp(w * h / 2), Re = R * inekf::SO3::Exp(w * h);
        const Vector3d k1v = R * a + kGravity, k2v = Rm * a + kGravity, k4v = Re * a + kGravity;
        const Vector3d k1p = v, k2p = v + h / 2 * k1v, k3p = v + h / 2 * k2v, k4p = v + h * k2v;
        p += h / 6 * (k1p + 2 * k2p + 2 * k3p + k4p);
        v += h / 6 * (k1v + 4 * k2v + k4v);
        R = Re;
    }
    EXPECT_LT((s.get_rotation() - R).norm(), 1e-10);
    EXPECT_LT((s.get_velocity() - v).norm(), 1e-9);
    EXPECT_LT((s.get_position() - p).norm(), 1e-9);
}

TEST(Propagation, BodyMeanMatchesWorld) {
    std::mt19937 rng(4);
    auto c = makeConfig(rng, true);
    auto w_rig = makeRig(c, FrameType::World, ErrorType::RightInvariant, 2);
    auto b_rig = makeRig(c, FrameType::Body, ErrorType::LeftInvariant, 2);
    const Matrix3d R0 = randomRotation(rng);
    const Vector3d v0 = randomVec(rng), p0 = randomVec(rng);
    const std::vector<Vector3d> d = {randomVec(rng), randomVec(rng)};
    const VectorXd th = (VectorXd(6) << randomVec(rng, 0.01), randomVec(rng, 0.1)).finished();
    for (auto* rig : {w_rig.get(), b_rig.get()}) {
        setWorldState(*rig->s, R0, v0, p0);
        addContacts(*rig, d);
        setWorldState(*rig->s, R0, v0, p0, d);
        rig->s->set_theta(th);
    }
    for (int k = 0; k < 20; ++k) {
        const Vector3d w_raw = randomVec(rng, 2.0), a_raw = randomVec(rng, 5.0);
        w_rig->s->propagate(w_raw, a_raw, 0.01);
        b_rig->s->propagate(w_raw, a_raw, 0.01);
    }
    EXPECT_LT((worldX(*w_rig->s) - worldX(*b_rig->s)).norm(), 1e-10)
        << "world:\n" << worldX(*w_rig->s) << "\nbody→world:\n" << worldX(*b_rig->s);
}

// ---------------------------------------------------------------------------
// 3. 傳播的 Φ (有限差分)
// ---------------------------------------------------------------------------
namespace {
MatrixXd numericPhi(const RobotState& s0, const Vector3d& w_raw, const Vector3d& a_raw, double dt) {
    RobotState nom = s0;
    nom.propagate(w_raw, a_raw, dt);
    const int n = s0.dim_P();
    MatrixXd Phi(n, n);
    const double eps = 1e-6;
    for (int j = 0; j < n; ++j) {
        RobotState sp = s0, sm = s0;
        VectorXd e = VectorXd::Zero(n);
        e(j) = eps;
        perturb(sp, e);
        perturb(sm, -e);
        sp.propagate(w_raw, a_raw, dt);
        sm.propagate(w_raw, a_raw, dt);
        Phi.col(j) = (stateError(sp, nom) - stateError(sm, nom)) / (2 * eps);
    }
    return Phi;
}

// 從 propagate() 反推它用的 Φ：P⁺ = Φ P Φᵀ + Q̄ dt，取 P = 0 得 Q̄dt，再用 P = e_j e_jᵀ 系列解出 Φ。
// 這裡改用更直接的方式：P = I 時 P⁺ − Q̄dt = Φ Φᵀ 無法唯一決定 Φ，所以用 P = (I + εE_j)
// 太麻煩 —— 直接比較 Φ P Φᵀ：用隨機 P 比較 propagate 的 P⁺ 與 Φ_num P Φ_numᵀ + Q̄dt。
MatrixXd propagatedP(RobotState s, const MatrixXd& P, const Vector3d& w_raw, const Vector3d& a_raw,
                     double dt) {
    s.set_P(P);
    s.propagate(w_raw, a_raw, dt);
    return s.get_P();
}
}  // namespace

class PhiTest : public ::testing::TestWithParam<std::tuple<int, bool, double>> {};

TEST_P(PhiTest, MatchesFiniteDifference) {
    const auto [cfg_idx, lever_arm, omega] = GetParam();
    const auto [f, e] = kAllConfigs[cfg_idx];
    std::mt19937 rng(10 + cfg_idx);
    auto c = makeConfig(rng, lever_arm);
    auto rig = makeRig(c, f, e, 2);
    const Matrix3d R0 = randomRotation(rng);
    const Vector3d v0 = randomVec(rng), p0 = randomVec(rng);
    const std::vector<Vector3d> d = {randomVec(rng), randomVec(rng)};
    setWorldState(*rig->s, R0, v0, p0);
    addContacts(*rig, d);
    setWorldState(*rig->s, R0, v0, p0, d);
    rig->s->set_theta((VectorXd(6) << randomVec(rng, 0.01), randomVec(rng, 0.1)).finished());

    // w_raw 讓扣掉 bias、轉到 base 之後的角速度大小 = omega
    const Vector3d w_base = randomVec(rng).normalized() * omega;
    const Vector3d w_raw = c.R_imu_in_base.transpose() * w_base + rig->s->get_bg();
    const Vector3d a_raw = randomVec(rng, 5.0);
    const double dt = omega > 10 ? 0.05 : 0.01;  // |w|·dt 最大到 1 rad

    const MatrixXd Phi_num = numericPhi(*rig->s, w_raw, a_raw, dt);
    const int n = rig->s->dim_P();
    const MatrixXd Q0 = propagatedP(*rig->s, MatrixXd::Zero(n, n), w_raw, a_raw, dt);
    const MatrixXd P = randomSPD(rng, n, 1.0);
    const MatrixXd P_code = propagatedP(*rig->s, P, w_raw, a_raw, dt) - Q0;
    const MatrixXd P_num = Phi_num * P * Phi_num.transpose();
    const double rel = (P_code - P_num).norm() / P_num.norm();
    EXPECT_LT(rel, 1e-6) << name(f, e) << " lever=" << lever_arm << " |w|=" << omega
                         << "\nΦ_num:\n" << Phi_num.topRows(15);
}

INSTANTIATE_TEST_SUITE_P(AllConfigs, PhiTest,
                         ::testing::Combine(::testing::Values(0, 1, 2, 3), ::testing::Bool(),
                                            ::testing::Values(20.0, 2.0, 1e-2, 1e-3, 1e-4, 2e-5, 0.0)));

// 很多接觸點 (5 個)：傳播用到「擴增向量的區塊結構」，用有限差分的 Φ 檢查，四種組合 × 有無槓桿臂
TEST(Propagation, ManyContactsMatchFiniteDifference) {
    for (int cfg_idx = 0; cfg_idx < 4; ++cfg_idx) {
        for (bool lever : {false, true}) {
            const auto [f, e] = kAllConfigs[cfg_idx];
            std::mt19937 rng(70 + cfg_idx);
            auto c = makeConfig(rng, lever);
            auto rig = makeRig(c, f, e, 5);
            const Matrix3d R0 = randomRotation(rng);
            const Vector3d v0 = randomVec(rng), p0 = randomVec(rng);
            std::vector<Vector3d> d;
            for (int i = 0; i < 5; ++i) d.push_back(randomVec(rng));
            setWorldState(*rig->s, R0, v0, p0);
            addContacts(*rig, d);
            setWorldState(*rig->s, R0, v0, p0, d);
            rig->s->set_theta((VectorXd(6) << randomVec(rng, 0.01), randomVec(rng, 0.1)).finished());
            ASSERT_EQ(rig->s->dim_P(), 6 + 9 + 15);
            const Vector3d w_raw = randomVec(rng, 2.0), a_raw = randomVec(rng, 5.0);
            const double dt = 0.01;
            const MatrixXd Phi_num = numericPhi(*rig->s, w_raw, a_raw, dt);
            const int n = rig->s->dim_P();
            const MatrixXd Q0 = propagatedP(*rig->s, MatrixXd::Zero(n, n), w_raw, a_raw, dt);
            const MatrixXd P = randomSPD(rng, n, 1.0);
            const MatrixXd P_code = propagatedP(*rig->s, P, w_raw, a_raw, dt) - Q0;
            const MatrixXd P_num = Phi_num * P * Phi_num.transpose();
            EXPECT_LT((P_code - P_num).norm() / P_num.norm(), 1e-6) << name(f, e) << " lever=" << lever;
        }
    }
}

// 過程噪聲：IMU frame 的噪聲轉到 base frame，World-RI 要再乘 Ad_X
TEST(Propagation, ProcessNoiseRotatesWithImuExtrinsics) {
    std::mt19937 rng(20);
    for (const auto& [f, e] : kAllConfigs) {
        auto c = makeConfig(rng, false);
        RobotState s(c, f, e);
        s.set_Q_imu(Vector3d(1e-2, 2e-2, 3e-2), Vector3d(1e-1, 2e-1, 3e-1));  // 非等向
        setWorldState(s, randomRotation(rng), randomVec(rng), randomVec(rng));
        const int n = s.dim_P();
        s.set_P(MatrixXd::Zero(n, n));
        const double dt = 1e-3;
        RobotState s2 = s;
        s2.propagate(Vector3d::Zero() + s.get_bg(), Vector3d::Zero() + s.get_ba(), dt);  // 零輸入
        // 期望：world-RI 的噪聲 = Ad_X diag(R_ib Qg R_ibᵀ, R_ib Qa R_ibᵀ, 0) Ad_Xᵀ dt (一階)
        MatrixXd Qb = MatrixXd::Zero(9, 9);
        Qb.block<3, 3>(0, 0) = c.R_imu_in_base * Vector3d(1e-2, 2e-2, 3e-2).asDiagonal() *
                               c.R_imu_in_base.transpose();
        Qb.block<3, 3>(3, 3) = c.R_imu_in_base * Vector3d(1e-1, 2e-1, 3e-1).asDiagonal() *
                               c.R_imu_in_base.transpose();
        const MatrixXd T = toWorldRI(s2);
        const MatrixXd Pw = (T * s2.get_P() * T.transpose()).bottomRightCorner(9, 9) / dt;
        const MatrixXd Ad = inekf::SEk3::adjoint(worldX(s2));
        const MatrixXd expect = Ad * Qb * Ad.transpose();
        EXPECT_LT((Pw.topLeftCorner(6, 6) - expect.topLeftCorner(6, 6)).norm() / expect.norm(), 1e-2)
            << name(f, e) << "\ncode:\n" << Pw.topLeftCorner(6, 6) << "\nexpect:\n" << expect.topLeftCorner(6, 6);
    }
}

// ---------------------------------------------------------------------------
// 4. 修正
// ---------------------------------------------------------------------------
namespace {
struct Measurement {
    enum Kind { Leg, Gps, BodyVel, Mag } kind;
    std::vector<Vector3d> y;  // Leg: 每個接觸點一個
    Matrix3d N = Matrix3d::Identity() * 4e-6;
};

// 把同一個量測套到某個設定的狀態上
void applyMeasurement(Rig& rig, const Measurement& m, const Vector3d& mag_ref) {
    RobotState& s = *rig.s;
    if (m.kind == Measurement::Leg) {
        for (size_t i = 0; i < m.y.size(); ++i) {
            rig.leg->obs[i].data = m.y[i];
            rig.leg->obs[i].noise = m.N;
        }
        rig.leg->correct(s);
        return;
    }
    inekf::CorrectionBlock blk;
    blk.obs.resize(1);
    blk.obs[0].data = m.y[0];
    blk.obs[0].noise = m.N;
    if (m.kind == Measurement::Gps) {  // y = p_w
        blk.setModel(FrameType::World, 0, 0, 1);
    } else if (m.kind == Measurement::BodyVel) {  // y = R_wᵀ v_w
        blk.setModel(FrameType::Body, 0, 1, 0);
    } else {  // y = R_wᵀ m
        blk.setModel(FrameType::Body, 1, 0, 0);
        blk.obs[0].outer_ref = mag_ref;
    }
    blk.correct(s);
}

// 量測函式 (world 量)
VectorXd hWorld(const MatrixXd& Xw, const Measurement& m, const Vector3d& mag_ref, int n_legs) {
    const Matrix3d R = Xw.block<3, 3>(0, 0);
    const Vector3d v = Xw.col(3).head<3>(), p = Xw.col(4).head<3>();
    if (m.kind == Measurement::Leg) {
        VectorXd y(3 * n_legs);
        for (int i = 0; i < n_legs; ++i) y.segment<3>(3 * i) = R.transpose() * (Xw.col(5 + i).head<3>() - p);
        return y;
    }
    if (m.kind == Measurement::Gps) return p;
    if (m.kind == Measurement::BodyVel) return R.transpose() * v;
    return R.transpose() * mag_ref;
}
}  // namespace

class CorrectionTest : public ::testing::TestWithParam<int> {};

TEST_P(CorrectionTest, AllConfigsAgreeAndMatchNumericEkf) {
    const auto kind = static_cast<Measurement::Kind>(GetParam());
    std::mt19937 rng(30 + GetParam());
    auto c = makeConfig(rng, false);
    const Matrix3d R0 = randomRotation(rng);
    const Vector3d v0 = randomVec(rng), p0 = randomVec(rng);
    const std::vector<Vector3d> d = {randomVec(rng), randomVec(rng)};
    const VectorXd th = (VectorXd(6) << randomVec(rng, 0.01), randomVec(rng, 0.1)).finished();
    const Vector3d mag_ref = randomVec(rng).normalized();
    const double sigma = 1e-3;

    // World-RI 的先驗
    std::vector<std::unique_ptr<Rig>> rigs;
    for (const auto& [f, e] : kAllConfigs) {
        auto rig = makeRig(c, f, e, 2);
        setWorldState(*rig->s, R0, v0, p0);
        addContacts(*rig, d);
        setWorldState(*rig->s, R0, v0, p0, d);
        rig->s->set_theta(th);
        rigs.push_back(std::move(rig));
    }
    const int n = rigs[0]->s->dim_P();
    const MatrixXd P_ri = randomSPD(rng, n, sigma);
    for (auto& rig : rigs) {
        const MatrixXd Ti = toWorldRI(*rig->s).inverse();
        rig->s->set_P(Ti * P_ri * Ti.transpose());
    }

    // 量測：真值 = 先驗均值附近抽一個樣本
    RobotState truth = *rigs[0]->s;
    {
        Eigen::LLT<MatrixXd> L(P_ri);
        VectorXd z(n);
        for (int i = 0; i < n; ++i) z(i) = std::normal_distribution<double>(0, 1)(rng);
        perturb(truth, L.matrixL() * z);
    }
    Measurement m;
    m.kind = kind;
    const VectorXd y_true = hWorld(worldX(truth), m, mag_ref, 2);
    for (int i = 0; i < y_true.size() / 3; ++i) m.y.push_back(y_true.segment<3>(3 * i) + randomVec(rng, 2e-3));

    // 數值 H 的 EKF (World-RI 座標)
    MatrixXd Xw_post_ref;
    MatrixXd P_post_ref;
    VectorXd th_post_ref;
    {
        const RobotState& s = *rigs[0]->s;
        const VectorXd h0 = hWorld(worldX(s), m, mag_ref, 2);
        MatrixXd H(h0.size(), n);
        for (int j = 0; j < n; ++j) {
            RobotState sp = s, sm = s;
            VectorXd e = VectorXd::Zero(n);
            e(j) = 1e-6;
            perturb(sp, e);
            perturb(sm, -e);
            H.col(j) = (hWorld(worldX(sp), m, mag_ref, 2) - hWorld(worldX(sm), m, mag_ref, 2)) / 2e-6;
        }
        MatrixXd Nbig = MatrixXd::Zero(h0.size(), h0.size());
        VectorXd y(h0.size());
        for (int i = 0; i < h0.size() / 3; ++i) {
            Nbig.block<3, 3>(3 * i, 3 * i) = m.N;
            y.segment<3>(3 * i) = m.y[i];
        }
        const MatrixXd S = H * P_ri * H.transpose() + Nbig;
        const MatrixXd K = P_ri * H.transpose() * S.inverse();
        RobotState post = s;
        perturb(post, K * (y - h0));
        Xw_post_ref = worldX(post);
        th_post_ref = post.get_theta();
        P_post_ref = (MatrixXd::Identity(n, n) - K * H) * P_ri;
    }

    for (size_t r = 0; r < rigs.size(); ++r) {
        applyMeasurement(*rigs[r], m, mag_ref);
        const RobotState& s = *rigs[r]->s;
        const auto label = name(s.frame_type(), s.error_type());
        const MatrixXd T = toWorldRI(s);
        const MatrixXd P_w = T * s.get_P() * T.transpose();
        // 不同誤差定義的線性化只差二階項：σ² ≈ 1e-6
        EXPECT_LT((worldX(s) - Xw_post_ref).norm(), 2e-5) << label;
        EXPECT_LT((s.get_theta() - th_post_ref).norm(), 2e-5) << label;
        EXPECT_LT((P_w - P_post_ref).norm() / P_post_ref.norm(), 2e-2) << label;
    }
}

INSTANTIATE_TEST_SUITE_P(Kinds, CorrectionTest, ::testing::Values(0, 1, 2, 3));

// ---------------------------------------------------------------------------
// 5. 狀態擴增：新接觸點 d = p + R y/scale 的 F、G
// ---------------------------------------------------------------------------
class AugmentTest : public ::testing::TestWithParam<std::tuple<int, double>> {};

TEST_P(AugmentTest, CovarianceMatchesFiniteDifference) {
    const auto [cfg_idx, scale] = GetParam();
    const auto [f, e] = kAllConfigs[cfg_idx];
    std::mt19937 rng(40 + cfg_idx);
    auto c = makeConfig(rng, false);
    auto rig = makeRig(c, f, e, 2, scale);
    const Matrix3d R0 = randomRotation(rng);
    const Vector3d v0 = randomVec(rng), p0 = randomVec(rng);
    const Vector3d d0 = randomVec(rng);
    // 先放一個接觸點 (測交叉項)，再給隨機的 P
    setWorldState(*rig->s, R0, v0, p0);
    rig->leg->obs[1].is_active = false;
    addContacts(*rig, {d0});
    setWorldState(*rig->s, R0, v0, p0, {d0});
    const int n = rig->s->dim_P();
    const MatrixXd P0 = randomSPD(rng, n, 0.1);
    rig->s->set_P(P0);
    const RobotState before = *rig->s;

    // 加第二個接觸點
    const Vector3d y = randomVec(rng);
    const Matrix3d N = randomSPD(rng, 3, 0.05);
    auto& ob = rig->leg->obs[1];
    ob.is_active = true;
    ob.data = y;
    ob.noise = N;
    rig->leg->obs[0].noise = Matrix3d::Identity() * 1e12;  // 讓舊接觸點的修正幾乎沒作用
    rig->leg->obs[0].data = scale * R0.transpose() * (d0 - p0);
    rig->leg->correct(*rig->s);
    ASSERT_EQ(rig->s->dim_P(), n + 3);
    const int col = colOf(*rig->s, ob);
    ASSERT_EQ(col, 6);

    // 新 d 的均值
    auto dNew = [&](const MatrixXd& Xw, const Vector3d& yy) -> Vector3d {
        return Xw.col(4).head<3>() + Xw.block<3, 3>(0, 0) * yy / scale;
    };
    const Vector3d d_hat = dNew(worldX(before), y);
    EXPECT_LT((worldX(*rig->s).col(6).head<3>() - d_hat).norm(), 1e-6) << name(f, e);

    // 數值 F、G：擾動基本狀態 / 量測，看新 d 的誤差
    auto augmentedError = [&](const RobotState& pert, const Vector3d& yy) -> Vector3d {
        RobotState t = *rig->s;  // 擴增後的維度
        const MatrixXd Xt = worldX(pert);
        // worldX 的欄位：0..4 基本、5 = d0、6 = 新 d
        MatrixXd Xw = MatrixXd::Identity(7, 7);
        Xw.topLeftCorner(3, 6) = Xt.topLeftCorner(3, 6);
        Xw.col(6).head<3>() = dNew(Xt, yy);
        t.set_X(f == FrameType::World ? Xw : MatrixXd(inekf::SEk3::inverse(Xw)));
        t.set_theta(pert.get_theta());
        const RobotState& h = *rig->s;
        const VectorXd err = stateError(t, h);
        return err.segment<3>(err.size() - 3);
    };
    MatrixXd F(3, n), G(3, 3);
    for (int j = 0; j < n; ++j) {
        RobotState sp = before, sm = before;
        VectorXd dd = VectorXd::Zero(n);
        dd(j) = 1e-6;
        perturb(sp, dd);
        perturb(sm, -dd);
        F.col(j) = (augmentedError(sp, y) - augmentedError(sm, y)) / 2e-6;
    }
    for (int j = 0; j < 3; ++j) {
        Vector3d dy = Vector3d::Zero();
        dy(j) = 1e-6;
        G.col(j) = (augmentedError(before, y + dy) - augmentedError(before, y - dy)) / 2e-6;
    }
    MatrixXd P_expect(n + 3, n + 3);
    P_expect << P0, P0 * F.transpose(), F * P0, F * P0 * F.transpose() + G * N * G.transpose();
    const MatrixXd& P_code = rig->s->get_P();
    EXPECT_LT((P_code - P_expect).norm() / P_expect.norm(), 1e-5)
        << name(f, e) << " scale=" << scale << "\ncode (new rows):\n"
        << P_code.bottomRows(3) << "\nexpect:\n" << P_expect.bottomRows(3);
}

INSTANTIATE_TEST_SUITE_P(AllConfigs, AugmentTest,
                         ::testing::Combine(::testing::Values(0, 1, 2, 3), ::testing::Values(1.0, 2.0)));

// 5b. 一般的 b 向量：b0 + outer_ref、b1、b3 正負號、兩種 block frame、同一步加入兩個接觸點。
//     參考答案只用「物理」量測模型 (world 量)，跟函式庫的推導無關：
//       Body  block：data = Rᵀ (b0·o − b1·v − b2·p − b3·d)   →  d = (b0·o − R·data − b1·v − b2·p) / b3
//       World block：data = b0·R·o + b1·v + b2·p + b3·d      →  d = (data − b0·R·o − b1·v − b2·p) / b3
//     (不管狀態存 World 還是 Body，同一個 block 的物理意義都一樣)
namespace {
struct GenBlock : inekf::DynamicCorrectionBlock {
    GenBlock(const Eigen::Vector4d& bb, FrameType ft, int n) {
        b = bb;
        frame_type = ft;
        process_noise = Matrix3d::Identity() * 1e-4;
        obs.resize(n);
    }
};
const std::vector<Eigen::Vector4d> kGeneralB = {
    Eigen::Vector4d(0, 0, 1, -1),     // 腳的接觸點 (標準寫法)
    Eigen::Vector4d(0, 0, -1, 1),     // 同一個量測反號寫
    Eigen::Vector4d(0, 0, 2, -2),
    Eigen::Vector4d(0, 0, 1, 0.5),    // b3 跟 b2 不綁在一起
    Eigen::Vector4d(0.7, 0.3, 1, -1.5),
    Eigen::Vector4d(1, 0, 0, 1),      // 只跟 R、d 有關 (含 outer_ref)
    Eigen::Vector4d(0, 1, 0, -1),     // 跟 v、d 有關
};
}  // namespace

class GeneralAugmentTest : public ::testing::TestWithParam<std::tuple<int, int, bool>> {};

TEST_P(GeneralAugmentTest, CovarianceMatchesFiniteDifference) {
    const auto [cfg_idx, b_idx, world_block] = GetParam();
    const auto [f, e] = kAllConfigs[cfg_idx];
    const Eigen::Vector4d bb = kGeneralB[b_idx];
    const FrameType bf = world_block ? FrameType::World : FrameType::Body;
    std::mt19937 rng(60 + 10 * cfg_idx + b_idx);
    auto c = makeConfig(rng, false);
    RobotState s(c, f, e);
    auto blk = std::make_shared<GenBlock>(bb, bf, 2);

    const Matrix3d R0 = randomRotation(rng);
    const Vector3d v0 = randomVec(rng), p0 = randomVec(rng);
    setWorldState(s, R0, v0, p0);
    s.set_theta((VectorXd(6) << randomVec(rng, 0.01), randomVec(rng, 0.1)).finished());
    const int n = s.dim_P();
    const MatrixXd P0 = randomSPD(rng, n, 0.1);
    s.set_P(P0);
    const RobotState before = s;

    std::vector<Vector3d> y = {randomVec(rng), randomVec(rng)}, o = {randomVec(rng), randomVec(rng)};
    std::vector<Matrix3d> N = {randomSPD(rng, 3, 0.05), randomSPD(rng, 3, 0.05)};
    for (int i = 0; i < 2; ++i) {
        blk->obs[i].is_active = true;
        blk->obs[i].data = y[i];
        blk->obs[i].outer_ref = o[i];
        blk->obs[i].noise = N[i];
    }
    blk->correct(s);  // 沒有已在狀態裡的觀測 → 只做擴增
    ASSERT_EQ(s.dim_P(), n + 6);
    ASSERT_EQ(colOf(s, blk->obs[0]), 5);
    ASSERT_EQ(colOf(s, blk->obs[1]), 6);

    auto dNew = [&](const MatrixXd& Xw, const Vector3d& yy, const Vector3d& oo) -> Vector3d {
        const Matrix3d R = Xw.block<3, 3>(0, 0);
        const Vector3d v = Xw.col(3).head<3>(), p = Xw.col(4).head<3>();
        const Vector3d rhs = world_block ? Vector3d(yy - bb[0] * R * oo) : Vector3d(bb[0] * oo - R * yy);
        return (rhs - bb[1] * v - bb[2] * p) / bb[3];
    };
    for (int i = 0; i < 2; ++i)
        EXPECT_LT((worldX(s).col(5 + i).head<3>() - dNew(worldX(before), y[i], o[i])).norm(), 1e-9)
            << name(f, e) << " 均值 i=" << i;

    // 擴增後兩個新 d 的誤差 (6 維)
    auto augErr = [&](const RobotState& pert, const std::vector<Vector3d>& yy) -> VectorXd {
        RobotState t = s;
        const MatrixXd Xt = worldX(pert);
        MatrixXd Xw = MatrixXd::Identity(7, 7);
        Xw.topLeftCorner(3, 5) = Xt.topLeftCorner(3, 5);
        for (int i = 0; i < 2; ++i) Xw.col(5 + i).head<3>() = dNew(Xt, yy[i], o[i]);
        t.set_X(f == FrameType::World ? Xw : MatrixXd(inekf::SEk3::inverse(Xw)));
        t.set_theta(pert.get_theta());
        return stateError(t, s).tail(6);
    };
    MatrixXd F(6, n), G(6, 6);
    for (int j = 0; j < n; ++j) {
        RobotState sp = before, sm = before;
        VectorXd dd = VectorXd::Zero(n);
        dd(j) = 1e-6;
        perturb(sp, dd);
        perturb(sm, -dd);
        F.col(j) = (augErr(sp, y) - augErr(sm, y)) / 2e-6;
    }
    for (int j = 0; j < 6; ++j) {
        auto yp = y, ym = y;
        yp[j / 3](j % 3) += 1e-6;
        ym[j / 3](j % 3) -= 1e-6;
        G.col(j) = (augErr(before, yp) - augErr(before, ym)) / 2e-6;
    }
    MatrixXd Nb = MatrixXd::Zero(6, 6);
    Nb.topLeftCorner(3, 3) = N[0];
    Nb.bottomRightCorner(3, 3) = N[1];
    MatrixXd P_expect(n + 6, n + 6);
    P_expect << P0, P0 * F.transpose(), F * P0, F * P0 * F.transpose() + G * Nb * G.transpose();
    EXPECT_LT((s.get_P() - P_expect).norm() / P_expect.norm(), 1e-5)
        << name(f, e) << " b=" << bb.transpose() << " block=" << (world_block ? "World" : "Body");
}

INSTANTIATE_TEST_SUITE_P(AllConfigs, GeneralAugmentTest,
                         ::testing::Combine(::testing::Values(0, 1, 2, 3), ::testing::Range(0, 7), ::testing::Bool()));

// setModel 是 b 的直觀寫法：係數 = 量測式本身。跟手填的 b 等價 (World 不變號、Body 的 v / p / d 反號)
TEST(Correction, SetModelMatchesRawB) {
    inekf::CorrectionBlock pos, vel, dir;
    pos.setModel(FrameType::World, 0, 0, 1);
    vel.setModel(FrameType::Body, 0, 1, 0);
    dir.setModel(FrameType::Body, 1, 0, 0);
    EXPECT_EQ(pos.b, Vector3d(0, 0, 1));
    EXPECT_EQ(vel.b, Vector3d(0, -1, 0));
    EXPECT_EQ(dir.b, Vector3d(1, 0, 0));
    inekf::DynamicCorrectionBlock leg;
    leg.setModel(FrameType::Body, 0, 0, -1, 1);
    EXPECT_EQ(leg.b, Eigen::Vector4d(0, 0, 1, -1));
    EXPECT_EQ(leg.frame_type, FrameType::Body);
}

// set_X / set_P / set_theta 的維度不對就丟例外 (以前在 Release 下是無聲的記憶體錯誤)
TEST(Structure, SettersCheckDimensions) {
    RobotState s(inekf::RobotStateConfig(), FrameType::World, ErrorType::RightInvariant);
    EXPECT_THROW(s.set_X(MatrixXd::Identity(6, 6)), std::invalid_argument);
    EXPECT_THROW(s.set_P(MatrixXd::Identity(18, 18)), std::invalid_argument);
    EXPECT_THROW(s.set_theta(VectorXd::Zero(3)), std::invalid_argument);
    EXPECT_NO_THROW(s.set_X(MatrixXd::Identity(5, 5)));
    EXPECT_NO_THROW(s.set_P(MatrixXd::Identity(15, 15)));
}

// ---------------------------------------------------------------------------
// 6. 狀態縮減
// ---------------------------------------------------------------------------
TEST(Structure, RemovingContactKeepsSubmatrix) {
    std::mt19937 rng(50);
    for (const auto& [f, e] : kAllConfigs) {
        auto c = makeConfig(rng, false);
        auto rig = makeRig(c, f, e, 3);
        const Matrix3d R0 = randomRotation(rng);
        const Vector3d v0 = randomVec(rng), p0 = randomVec(rng);
        const std::vector<Vector3d> d = {randomVec(rng), randomVec(rng), randomVec(rng)};
        setWorldState(*rig->s, R0, v0, p0);
        addContacts(*rig, d);
        setWorldState(*rig->s, R0, v0, p0, d);
        const int n = rig->s->dim_P();
        ASSERT_EQ(n, 6 + 9 + 9);
        const MatrixXd P0 = randomSPD(rng, n, 0.1);
        rig->s->set_P(P0);
        // 拿掉中間的接觸點 (修正的雜訊放很大，讓修正本身不影響比較)
        for (auto& ob : rig->leg->obs) ob.noise = Matrix3d::Identity() * 1e14;
        for (int i = 0; i < 3; ++i) rig->leg->obs[i].data = R0.transpose() * (d[i] - p0);
        rig->leg->obs[1].is_active = false;
        rig->leg->correct(*rig->s);
        ASSERT_EQ(rig->s->dim_P(), n - 3);
        // 保留：θ、R v p、d0、d2
        std::vector<int> keep;
        for (int i = 0; i < 15 + 3; ++i) keep.push_back(i);
        for (int i = 21; i < 24; ++i) keep.push_back(i);
        MatrixXd P_sub(keep.size(), keep.size());
        for (size_t i = 0; i < keep.size(); ++i)
            for (size_t j = 0; j < keep.size(); ++j) P_sub(i, j) = P0(keep[i], keep[j]);
        EXPECT_LT((rig->s->get_P() - P_sub).norm() / P_sub.norm(), 1e-6) << name(f, e);
        // d2 的欄位要搬到 5 + 1 = 6
        EXPECT_EQ(colOf(*rig->s, rig->leg->obs[2]), 6);
        EXPECT_EQ(colOf(*rig->s, rig->leg->obs[1]), -1);
        EXPECT_LT((worldX(*rig->s).col(6).head<3>() - d[2]).norm(), 1e-6) << name(f, e);
    }
}
