// test_helpers.hpp —— inekf_mini 數值驗證用的共用工具
//
// 核心想法：濾波器裡的每一個解析式 (Φ、H、擴增的 F/G、座標轉換) 都可以用
// 「直接擾動非線性函式再看結果」的有限差分重建出來。兩者對不上就是推導或程式有錯。
#pragma once

#include <random>

#include <Eigen/Dense>
#include <unsupported/Eigen/MatrixFunctions>

#include "inekf_mini/math/lie_group.hpp"
#include "inekf_mini/robot_state.h"

namespace inekf_test {

using Eigen::Matrix3d;
using Eigen::MatrixXd;
using Eigen::Vector3d;
using Eigen::VectorXd;

inline Matrix3d randomRotation(std::mt19937& rng, double scale = 3.0) {
    std::normal_distribution<double> n(0.0, 1.0);
    Vector3d w(n(rng), n(rng), n(rng));
    return inekf::SO3::Exp(w.normalized() * scale * std::uniform_real_distribution<double>(0, 1)(rng));
}

inline Vector3d randomVec(std::mt19937& rng, double scale = 1.0) {
    std::normal_distribution<double> n(0.0, scale);
    return Vector3d(n(rng), n(rng), n(rng));
}

// SE_K(3) 的 log：用通用矩陣對數，再取出 [φ; t_1; ...; t_K]
inline VectorXd LogSE(const MatrixXd& X) {
    const int k = X.cols() - 3;
    const MatrixXd L = X.log();
    VectorXd xi(3 * (k + 1));
    xi << L(2, 1), L(0, 2), L(1, 0);
    for (int i = 0; i < k; ++i) xi.segment<3>(3 + 3 * i) = L.block<3, 1>(0, 3 + i);
    return xi;
}

// 用狀態自己的誤差定義 (RI: X = Exp(ξ) X̂；LI: X = X̂ Exp(ξ)) 計算 [δθ; ξ]
inline VectorXd stateError(const inekf::RobotState& truth, const inekf::RobotState& est) {
    const MatrixXd Xt = truth.get_X(), Xe = est.get_X();
    const MatrixXd E = (est.error_type() == inekf::ErrorType::RightInvariant)
                           ? MatrixXd(Xt * inekf::SEk3::inverse(Xe))
                           : MatrixXd(inekf::SEk3::inverse(Xe) * Xt);
    VectorXd e(est.dim_P());
    e.head(est.dim_theta()) = truth.get_theta() - est.get_theta();
    e.tail(est.dim_P() - est.dim_theta()) = LogSE(E);
    return e;
}

// 依狀態自己的誤差定義施加擾動 δ = [δθ; ξ]
inline void perturb(inekf::RobotState& s, const VectorXd& delta) {
    const int nt = s.dim_theta();
    if (nt > 0) s.set_theta(s.get_theta() + delta.head(nt));
    const MatrixXd dX = inekf::SEk3::Exp(delta.tail(s.dim_P() - nt));
    s.set_X(s.error_type() == inekf::ErrorType::RightInvariant ? MatrixXd(dX * s.get_X())
                                                                : MatrixXd(s.get_X() * dX));
}

// 世界座標的 X (Body frame 存的是 X_world⁻¹)
inline MatrixXd worldX(const inekf::RobotState& s) {
    return s.frame_type() == inekf::FrameType::World ? s.get_X() : inekf::SEk3::inverse(s.get_X());
}

}  // namespace inekf_test
