// propagation.cpp —— IMU 傳播 (均值 + 共變異數)
//
// 假設一個 dt 內 base frame 的角速度 w 與加速度 a 為常數 (零階保持)，這時均值的離散式是精確的：
//   R⁺ = R Γ0(w dt),  v⁺ = v + (R Γ1 a + g) dt,  p⁺ = p + v dt + (R Γ2 a + g/2) dt²
// 共變異數用誤差動態的精確離散轉移矩陣 Φ (Hartley et al. 2020, IJRR, "Contact-aided invariant EKF")。
// 致謝：Lie 群基礎與傳播式的寫法參考自 University of Michigan 的 DRIFT (MIT License)。
//
// Body frame 的狀態是 X_world⁻¹，所以：
//   Body-LI 的誤差 = −(World-RI 的誤差)，Body-RI 的誤差 = −(World-LI 的誤差)
// Φ 的 ξ–ξ 區塊相同，ξ–θ (bias) 區塊差一個負號。這裡一律用 world 的量算 Φ，再依 frame 處理。
#include "inekf_mini/robot_state.h"
#include "inekf_mini/math/lie_group.hpp"

namespace {
using inekf::GammaSO3;
using inekf::SO3::skew;

struct PropagationTerms {
    Eigen::Matrix3d G0, G1, G2;     // Γ_m(w dt)
    Eigen::Matrix3d G0t, G1t;
    Eigen::Matrix3d Psi1, Psi2;     // bias 耦合項
};

// Ψ1 = ∫₀^dt (Γ0(ws) a)^ Γ1(ws) s ds,   Ψ2 = ∫₀^dt (dt − s) (Γ0(ws) a)^ Γ1(ws) s ds
// (推導：v 對 b_g 的敏感度 = −[v⁺]× R Γ1 dt + R Ψ1，Ψ2 是 Ψ1 再積一次)。
// 被積函數是解析函數：|w|·dt < 0.2 (一般 IMU 頻率) 用 4 點 Gauss-Legendre (相對誤差 ~1e-10)，
// 否則 8 點 (|w|·dt ≤ 1 時 < 1e-12)；
// 舊版的閉式解要除以 |w|⁷，|w| 很小 (幾乎靜止) 時會相消。
void computeBiasTerms(const Eigen::Vector3d& w, const Eigen::Vector3d& a, double dt, PropagationTerms& G) {
    static const double x[8] = {-0.9602898564975363, -0.7966664774136267, -0.5255324099163290, -0.1834346424956498,
                                 0.1834346424956498,  0.5255324099163290,  0.7966664774136267,  0.9602898564975363};
    static const double wt[8] = {0.1012285362903763, 0.2223810344533745, 0.3137066458778873, 0.3626837833783620,
                                 0.3626837833783620, 0.3137066458778873, 0.2223810344533745, 0.1012285362903763};
    static const double x4[4] = {-0.8611363115940526, -0.3399810435848563, 0.3399810435848563, 0.8611363115940526};
    static const double wt4[4] = {0.3478548451374538, 0.6521451548625461, 0.6521451548625461, 0.3478548451374538};
    const bool small = w.norm() * dt < 0.2;
    const int n = small ? 4 : 8;
    const double* xs = small ? x4 : x;
    const double* ww = small ? wt4 : wt;
    G.Psi1.setZero();
    G.Psi2.setZero();
    for (int i = 0; i < n; ++i) {
        const double s = 0.5 * dt * (xs[i] + 1.0);
        const double ws = 0.5 * dt * ww[i];
        const Eigen::Vector3d phi = w * s;
        const Eigen::Matrix3d f = skew(GammaSO3(phi, 0) * a) * GammaSO3(phi, 1) * s;
        G.Psi1 += ws * f;
        G.Psi2 += ws * (dt - s) * f;
    }
}

void computePropagationTerms(const Eigen::Vector3d& w, const Eigen::Vector3d& a, double dt, bool bias,
                             PropagationTerms& G) {
    const Eigen::Vector3d phi = w * dt;
    G.G0 = GammaSO3(phi, 0);
    G.G1 = GammaSO3(phi, 1);
    G.G2 = GammaSO3(phi, 2);
    G.G0t = G.G0.transpose();
    G.G1t = G.G1.transpose();
    if (bias) computeBiasTerms(w, a, dt, G);
}
}  // namespace

void inekf::RobotState::propagate(const Eigen::Vector3d& w_raw, const Eigen::Vector3d& a_raw, double dt) {
  if (!(dt > 0.0)) return;
  const bool bias = bias_estimate_enabled();
  const bool body = (frame_internal == FrameType::Body);

  // 座標系轉換：將 IMU 數據轉到 Base Frame (槓桿臂：a_base = a_imu − w×(w×r)，忽略角加速度項)
  const Eigen::Vector3d& r = p_imu_in_base;
  const Eigen::Vector3d w = R_imu_in_base * (w_raw - get_bg());
  const Eigen::Vector3d a = R_imu_in_base * (a_raw - get_ba()) - w.cross(w.cross(r));

  PropagationTerms G;
  computePropagationTerms(w, a, dt, bias, G);
  const double dt2 = dt * dt;

  // ---- 均值：一律在 world 算 ----
  Eigen::MatrixXd Xw = world_X();
  const Eigen::Matrix3d R = Xw.block<3, 3>(0, 0);   // 傳播前
  const Eigen::Vector3d v = Xw.block<3, 1>(0, 3);
  const Eigen::Vector3d p = Xw.block<3, 1>(0, 4);
  Xw.block<3, 3>(0, 0) = R * G.G0;
  Xw.block<3, 1>(0, 3) = v + (R * G.G1 * a + g) * dt;
  Xw.block<3, 1>(0, 4) = p + v * dt + (R * G.G2 * a + 0.5 * g) * dt2;
  X_ = body ? SEk3::inverse(Xw) : Xw;              // 擴增向量 (接觸點) 在 world 裡不動

  // ---- 共變異數 ----
  // 等價的 world 誤差：World-RI / Body-LI → right；World-LI / Body-RI → left
  const bool right = (frame_internal == FrameType::World) == (error_internal == ErrorType::RightInvariant);
  const int dim_xi = dim_P() - DIM_THETA;
  Eigen::MatrixXd Phi = Eigen::MatrixXd::Identity(dim_P(), dim_P());
  if (right) {
    // Gamma_A0
    const Eigen::Matrix3d gx = skew(g);
    Phi.block<3, 3>(DIM_THETA + 3, DIM_THETA) = gx * dt;
    Phi.block<3, 3>(DIM_THETA + 6, DIM_THETA) = 0.5 * gx * dt2;
    Phi.block<3, 3>(DIM_THETA + 6, DIM_THETA + 3) = Eigen::Matrix3d::Identity() * dt;
    // Gamma_A1 (假設 w = w_raw − b_g、a = a_raw − b_a；外參與槓桿臂在下面補)
    if (bias) {
      const Eigen::Matrix3d RG1dt = R * G.G1 * dt;
      Phi.block<3, 3>(DIM_THETA, 0) = -RG1dt;                                                   // Phi_15
      Phi.block<3, 3>(DIM_THETA + 3, 0) = -skew(Xw.block<3, 1>(0, 3)) * RG1dt + R * G.Psi1;     // Phi_25
      Phi.block<3, 3>(DIM_THETA + 6, 0) = -skew(Xw.block<3, 1>(0, 4)) * RG1dt + R * G.Psi2;     // Phi_35
      for (int i = BASE_DIM_X; i < dim_X(); ++i) {
        Phi.block<3, 3>(P_Xvecidx(i), 0) = -skew(Xw.block<3, 1>(0, i)) * RG1dt;                 // Phi_(3+i)5
      }
      Phi.block<3, 3>(DIM_THETA + 3, 3) = -RG1dt;                                               // Phi_26
      Phi.block<3, 3>(DIM_THETA + 6, 3) = -R * G.G2 * dt2;                                      // Phi_36
    }
  } else {
    // Gamma_A0
    Phi.block<3, 3>(DIM_THETA, DIM_THETA) = G.G0t;              // Phi_11
    Phi.block<3, 3>(DIM_THETA + 3, DIM_THETA + 3) = G.G0t;      // Phi_22
    Phi.block<3, 3>(DIM_THETA + 6, DIM_THETA + 6) = G.G0t;      // Phi_33
    for (int i = BASE_DIM_X; i < dim_X(); ++i) {
      Phi.block<3, 3>(P_Xvecidx(i), P_Xvecidx(i)) = G.G0t;      // Phi_(3+i)(3+i)
    }
    Phi.block<3, 3>(DIM_THETA + 3, DIM_THETA) = -G.G0t * skew(G.G1 * a) * dt;     // Phi_21
    Phi.block<3, 3>(DIM_THETA + 6, DIM_THETA) = -G.G0t * skew(G.G2 * a) * dt2;    // Phi_31
    Phi.block<3, 3>(DIM_THETA + 6, DIM_THETA + 3) = G.G0t * dt;                   // Phi_32
    // Gamma_A1
    if (bias) {
      Phi.block<3, 3>(DIM_THETA, 0) = -G.G1t * dt;              // Phi_15
      Phi.block<3, 3>(DIM_THETA + 3, 0) = G.G0t * G.Psi1;       // Phi_25
      Phi.block<3, 3>(DIM_THETA + 6, 0) = G.G0t * G.Psi2;       // Phi_35
      Phi.block<3, 3>(DIM_THETA + 3, 3) = -G.G1t * dt;          // Phi_26
      Phi.block<3, 3>(DIM_THETA + 6, 3) = -G.G0t * G.G2 * dt2;  // Phi_36
    }
  }
  if (bias) {
    // 上面的 bias 欄 C_g、C_a 是對「base frame 輸入 w、a 減少一單位」的敏感度。實際上
    //   w = R_ib (w_raw − b_g)，a = R_ib (a_raw − b_a) − w×(w×r)
    //   ∂x/∂b_g = C_g R_ib + C_a ([w×r]× + [w]×[r]×) R_ib,   ∂x/∂b_a = C_a R_ib
    // 舊版漏了 R_ib (Cassie 的 R_ib = diag(1,−1,−1)，y、z 兩軸的 bias Jacobian 正負號是反的)。
    const Eigen::MatrixXd Cg = Phi.block(DIM_THETA, 0, dim_xi, 3);
    const Eigen::MatrixXd Ca = Phi.block(DIM_THETA, 3, dim_xi, 3);
    const Eigen::Matrix3d L = skew(w.cross(r)) + skew(w) * skew(r);
    const double sgn = body ? -1.0 : 1.0;  // Body frame 的誤差差一個負號
    Phi.block(DIM_THETA, 0, dim_xi, 3) = sgn * (Cg * R_imu_in_base + Ca * L * R_imu_in_base);
    Phi.block(DIM_THETA, 3, dim_xi, 3) = sgn * (Ca * R_imu_in_base);
  }

  // ---- 過程噪聲：IMU frame → base frame；right 誤差再乘 Ad_X ----
  Eigen::MatrixXd Q_bar = Q_;
  Q_bar.block<3, 3>(DIM_THETA, DIM_THETA) = R_imu_in_base * Q_.block<3, 3>(DIM_THETA, DIM_THETA) * R_imu_in_base.transpose();
  Q_bar.block<3, 3>(DIM_THETA + 3, DIM_THETA + 3) =
      R_imu_in_base * Q_.block<3, 3>(DIM_THETA + 3, DIM_THETA + 3) * R_imu_in_base.transpose();
  if (right) {
    const Eigen::MatrixXd Adj_X = SEk3::adjoint(Xw);  // Body-LI：Ad_{X_b⁻¹} = Ad_{X_w}
    Q_bar.block(DIM_THETA, DIM_THETA, dim_xi, dim_xi) = Adj_X * Q_bar.block(DIM_THETA, DIM_THETA, dim_xi, dim_xi) * Adj_X.transpose();
  }

  // discrete-time covariance update
  P_ = Phi * P_ * Phi.transpose() + Q_bar * dt;
  P_ = 0.5 * (P_ + P_.transpose()).eval(); // Ensure symmetry
}
