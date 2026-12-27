// IMU 傳播，假設一個 dt 內 w、a 為常數：
// R⁺ = R Γ0,  v⁺ = v + (R Γ1 a + g) dt,  p⁺ = p + v dt + (R Γ2 a + g/2) dt²
// Φ：Hartley et al. 2020 (IJRR)；寫法參考 DRIFT (University of Michigan, MIT License)
#include <vector>

#include "inekf_mini/robot_state.h"
#include "inekf_mini/math/lie_group.hpp"

namespace {
using inekf::SO3::Gamma;
using inekf::SO3::skew;

struct PropagationTerms {
    Eigen::Matrix3d G0, G1, G2;     // Γ_m(w dt)
    Eigen::Matrix3d G0t, G1t;
    Eigen::Matrix3d Psi1, Psi2;     // bias 耦合項
};

// Ψ1 = ∫₀^dt [Γ0(w s) a]× Γ1(w s) s ds，Ψ2 同式多乘 (dt − s)；Gauss-Legendre 積分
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
        const Eigen::Matrix3d f = skew(Gamma(phi, 0) * a) * Gamma(phi, 1) * s;
        G.Psi1 += ws * f;
        G.Psi2 += ws * (dt - s) * f;
    }
}

void computePropagationTerms(const Eigen::Vector3d& w, const Eigen::Vector3d& a, double dt, bool bias,
                             PropagationTerms& G) {
    const Eigen::Vector3d phi = w * dt;
    G.G0 = Gamma(phi, 0);
    G.G1 = Gamma(phi, 1);
    G.G2 = Gamma(phi, 2);
    G.G0t = G.G0.transpose();
    G.G1t = G.G1.transpose();
    if (bias) computeBiasTerms(w, a, dt, G);
}
}  // namespace

void inekf::RobotState::propagate(const Eigen::Vector3d& w_raw, const Eigen::Vector3d& a_raw, double dt) {
  if (!(dt > 0.0)) return;
  const bool bias = bias_estimate_enabled();
  const bool body = (frame_internal == FrameType::Body);

  // IMU → base frame (忽略角加速度項)
  const Eigen::Vector3d& r = p_imu_in_base;
  const Eigen::Vector3d w = R_imu_in_base * (w_raw - get_bg());
  const Eigen::Vector3d a = R_imu_in_base * (a_raw - get_ba()) - w.cross(w.cross(r));

  PropagationTerms G;
  computePropagationTerms(w, a, dt, bias, G);
  const double dt2 = dt * dt;

  // 均值 (在 world 算)
  Eigen::MatrixXd Xw = world_X();
  const Eigen::Matrix3d R = Xw.block<3, 3>(0, 0);  // 傳播前
  const Eigen::Vector3d v = Xw.block<3, 1>(0, 3);
  const Eigen::Vector3d p = Xw.block<3, 1>(0, 4);
  Xw.block<3, 3>(0, 0) = R * G.G0;
  Xw.block<3, 1>(0, 3) = v + (R * G.G1 * a + g) * dt;
  Xw.block<3, 1>(0, 4) = p + v * dt + (R * G.G2 * a + 0.5 * g) * dt2;
  X_ = body ? SEk3::inverse(Xw) : Xw;

  // Φ：Body-LI 誤差 = −(World-RI)，Body-RI 誤差 = −(World-LI)，所以都用 world 的量算
  const bool right = (frame_internal == FrameType::World) == (error_internal == ErrorType::RightInvariant);
  const int dim_xi = dim_P() - DIM_THETA;
  Eigen::MatrixXd Phi = Eigen::MatrixXd::Identity(dim_P(), dim_P());
  if (right) {
    // Gamma_A0
    const Eigen::Matrix3d gx = skew(g);
    Phi.block<3, 3>(DIM_THETA + 3, DIM_THETA) = gx * dt;
    Phi.block<3, 3>(DIM_THETA + 6, DIM_THETA) = 0.5 * gx * dt2;
    Phi.block<3, 3>(DIM_THETA + 6, DIM_THETA + 3) = Eigen::Matrix3d::Identity() * dt;
    // Gamma_A1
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
    // 補上外參與槓桿臂：w = R_ib (w_raw − b_g)，a = R_ib (a_raw − b_a) − w×(w×r)
    const Eigen::MatrixXd Cg = Phi.block(DIM_THETA, 0, dim_xi, 3);
    const Eigen::MatrixXd Ca = Phi.block(DIM_THETA, 3, dim_xi, 3);
    const Eigen::Matrix3d L = skew(w.cross(r)) + skew(w) * skew(r);
    const double sgn = body ? -1.0 : 1.0;
    Phi.block(DIM_THETA, 0, dim_xi, 3) = sgn * (Cg * R_imu_in_base + Ca * L * R_imu_in_base);
    Phi.block(DIM_THETA, 3, dim_xi, 3) = sgn * (Ca * R_imu_in_base);
  }

  // 過程噪聲：IMU → base，right 再算 Ad Q Adᵀ (Q 是區塊對角，直接展開)
  Eigen::MatrixXd Q_bar = Q_;
  Q_bar.block<3, 3>(DIM_THETA, DIM_THETA) = R_imu_in_base * Q_.block<3, 3>(DIM_THETA, DIM_THETA) * R_imu_in_base.transpose();
  Q_bar.block<3, 3>(DIM_THETA + 3, DIM_THETA + 3) =
      R_imu_in_base * Q_.block<3, 3>(DIM_THETA + 3, DIM_THETA + 3) * R_imu_in_base.transpose();
  if (right) {
    const Eigen::Matrix3d Rw = Xw.block<3, 3>(0, 0);
    const int K = dim_X() - 3;  // 向量欄數 (v、p、d…)
    const Eigen::Matrix3d S0 = Rw * Q_bar.block<3, 3>(DIM_THETA, DIM_THETA) * Rw.transpose();
    std::vector<Eigen::Matrix3d> T(K + 1), TS0(K + 1), Qj(K + 1);
    for (int j = 1; j <= K; ++j) {
      T[j] = skew(Xw.block<3, 1>(0, 2 + j));
      TS0[j] = T[j] * S0;
      const int ij = DIM_THETA + 3 * j;
      Qj[j] = Rw * Q_bar.block<3, 3>(ij, ij) * Rw.transpose();
    }
    Q_bar.block<3, 3>(DIM_THETA, DIM_THETA) = S0;
    for (int j = 1; j <= K; ++j) {
      const int ij = DIM_THETA + 3 * j;
      Q_bar.block<3, 3>(ij, DIM_THETA) = TS0[j];
      Q_bar.block<3, 3>(DIM_THETA, ij) = TS0[j].transpose();
      for (int k = 1; k <= j; ++k) {
        const int ik = DIM_THETA + 3 * k;
        Eigen::Matrix3d M = TS0[j] * T[k].transpose();
        if (j == k) M += Qj[j];
        Q_bar.block<3, 3>(ij, ik) = M;
        Q_bar.block<3, 3>(ik, ij) = M.transpose();
      }
    }
  }

  // P⁺ = Φ P Φᵀ + Q̄ dt，分塊計算：Φ = [Φ_bb 0; Φ_db Φ_dd]，Φ_db 只有 bias 欄，Φ_dd 區塊對角
  const int nb = BASE_DIM_P, nd = dim_P() - nb, nt = DIM_THETA;
  const auto Phi_bb = Phi.topLeftCorner(nb, nb);
  const auto Phi_dt = Phi.block(nb, 0, nd, nt);
  const auto Pbb = P_.topLeftCorner(nb, nb);
  const auto Pbd = P_.topRightCorner(nb, nd);
  const auto Pdd = P_.bottomRightCorner(nd, nd);
  // A = Φ P
  const Eigen::MatrixXd A_bb = Phi_bb * Pbb;
  const Eigen::MatrixXd A_bd = Phi_bb * Pbd;
  Eigen::MatrixXd A_db(nd, nb), A_dd(nd, nd);
  for (int i = 0; i < nd / 3; ++i) {
    const Eigen::Matrix3d Fi = Phi.block<3, 3>(nb + 3 * i, nb + 3 * i);
    A_db.middleRows<3>(3 * i).noalias() = Fi * Pbd.middleCols<3>(3 * i).transpose();
    A_dd.middleRows<3>(3 * i).noalias() = Fi * Pdd.middleRows<3>(3 * i);
  }
  if (nt > 0 && nd > 0) {
    A_db.noalias() += Phi_dt * Pbb.topRows(nt);
    A_dd.noalias() += Phi_dt * Pbd.topRows(nt);
  }
  // P⁺ = A Φᵀ
  Eigen::MatrixXd Pn(dim_P(), dim_P());
  Pn.topLeftCorner(nb, nb).noalias() = A_bb * Phi_bb.transpose();
  if (nd > 0) {
    Eigen::MatrixXd Pn_bd(nb, nd), Pn_dd(nd, nd);
    for (int i = 0; i < nd / 3; ++i) {
      const Eigen::Matrix3d Fit = Phi.block<3, 3>(nb + 3 * i, nb + 3 * i).transpose();
      Pn_bd.middleCols<3>(3 * i).noalias() = A_bd.middleCols<3>(3 * i) * Fit;
      Pn_dd.middleCols<3>(3 * i).noalias() = A_dd.middleCols<3>(3 * i) * Fit;
    }
    if (nt > 0) {
      Pn_bd.noalias() += A_bb.leftCols(nt) * Phi_dt.transpose();
      Pn_dd.noalias() += A_db.leftCols(nt) * Phi_dt.transpose();
    }
    Pn.topRightCorner(nb, nd) = Pn_bd;
    Pn.bottomLeftCorner(nd, nb) = Pn_bd.transpose();
    Pn.bottomRightCorner(nd, nd) = Pn_dd;
  }
  Pn += Q_bar * dt;
  P_ = 0.5 * (Pn + Pn.transpose());
}