#ifndef LIE_GROUP_HPP
#define LIE_GROUP_HPP

#include <cassert>

#include <Eigen/Dense>

namespace inekf {
// Γ_m(φ) = Σ_{n≥0} (φ^)ⁿ / (n+m)!
//   Γ_0 = Exp (SO(3) 指數映射)、Γ_1 = 左 Jacobian J_l、Γ_2、Γ_3 用在 IMU 離散傳播。
// 小角度用級數、大角度用遞迴的閉式解，任何 m、任何角度都不會有相消誤差。
Eigen::Matrix3d GammaSO3(const Eigen::Vector3d& w, int m);

namespace SO3 {
    inline Eigen::Matrix3d hat(const Eigen::Vector3d& v) {
        Eigen::Matrix3d m;
        m(0,0)=0;      m(0,1)=-v(2);  m(0,2)=v(1);
        m(1,0)=v(2);   m(1,1)=0;      m(1,2)=-v(0);
        m(2,0)=-v(1);  m(2,1)=v(0);   m(2,2)=0;
        return m;
    }
    inline Eigen::Matrix3d skew(const Eigen::Vector3d& v) {
        return hat(v);
    }
    inline Eigen::Matrix3d Exp(const Eigen::Vector3d& w) { return GammaSO3(w, 0); }
    inline Eigen::Matrix3d leftJacobian(const Eigen::Vector3d& w) { return GammaSO3(w, 1); }
    inline Eigen::Matrix3d rightJacobian(const Eigen::Vector3d& w) { return GammaSO3(-w, 1); }
    // SO(3) 的對數映射 (角度 ∈ [0, π])
    Eigen::Vector3d Log(const Eigen::Matrix3d& R);
    // 左 Jacobian 的反矩陣
    Eigen::Matrix3d leftJacobianInverse(const Eigen::Vector3d& w);
}

// SE_K(3)：X = [R  t_1 … t_K; 0  I]，切空間座標 ξ = [φ; ξ_1; …; ξ_K] (旋轉在前)
namespace SEk3{
    inline Eigen::MatrixXd inverse(const Eigen::MatrixXd& X) {
        int k = X.cols() - 3;
        Eigen::MatrixXd invX = Eigen::MatrixXd::Identity(3 + k, 3 + k);
        Eigen::Matrix3d Rt = X.block<3, 3>(0, 0).transpose();
        invX.block<3, 3>(0, 0) = Rt;
        if (k > 0) {
            invX.block(0, 3, 3, k).noalias() = -Rt * X.block(0, 3, 3, k);
        }
        return invX;
    }

    // Ad_X ξ = (X ξ^ X⁻¹)^∨
    inline Eigen::MatrixXd adjoint(const Eigen::MatrixXd& X) {
        int dim_xi = 3 * (X.cols() - 2);
        Eigen::MatrixXd AdjX = Eigen::MatrixXd::Zero(dim_xi, dim_xi);
        Eigen::Matrix3d R = X.block<3, 3>(0, 0);
        AdjX.block<3, 3>(0, 0) = R;
        for (int i = 1; i <= X.cols()-3; ++i) {
            AdjX.block<3, 3>(3 * i, 3 * i) = R;
            AdjX.block<3, 3>(3 * i, 0).noalias() = SO3::hat(X.block<3, 1>(0, i + 2)) * R;
        }
        return AdjX;
    }

    // Ad_{X⁻¹} = (Ad_X)⁻¹
    inline Eigen::MatrixXd adjoint_inv(const Eigen::MatrixXd& X) {
        int dim_xi = 3 * (X.cols() - 2);
        Eigen::MatrixXd AdjX = Eigen::MatrixXd::Zero(dim_xi, dim_xi);
        Eigen::Matrix3d Rt = X.block<3, 3>(0, 0).transpose();
        AdjX.block<3, 3>(0, 0) = Rt;
        for (int i = 1; i <= X.cols()-3; ++i) {
            AdjX.block<3, 3>(3 * i, 3 * i) = Rt;
            AdjX.block<3, 3>(3 * i, 0).noalias() = -Rt * SO3::hat(X.block<3, 1>(0, i + 2));
        }
        return AdjX;
    }

    inline Eigen::MatrixXd Exp(const Eigen::VectorXd& xi) {
        assert(xi.size() >= 3 && xi.size() % 3 == 0);

        int k = xi.size() / 3 - 1;
        Eigen::MatrixXd X = Eigen::MatrixXd::Identity(3 + k, 3 + k);

        Eigen::Vector3d phi = xi.head<3>();
        X.block<3, 3>(0, 0) = SO3::Exp(phi);
        Eigen::Matrix3d lJ = SO3::leftJacobian(phi);
        if (k > 0) {
            Eigen::Map<const Eigen::MatrixXd> V(xi.data() + 3, 3, k);
            X.block(0, 3, 3, k).noalias() = lJ * V;
        }
        return X;
    }

    inline Eigen::VectorXd Log(const Eigen::MatrixXd& X) {
        const int k = X.cols() - 3;
        Eigen::VectorXd xi(3 * (k + 1));
        const Eigen::Vector3d phi = SO3::Log(X.block<3, 3>(0, 0));
        xi.head<3>() = phi;
        if (k > 0) {
            const Eigen::Matrix3d Jinv = SO3::leftJacobianInverse(phi);
            for (int i = 0; i < k; ++i) xi.segment<3>(3 + 3 * i) = Jinv * X.block<3, 1>(0, 3 + i);
        }
        return xi;
    }
}
} // namespace inekf

#endif // LIE_GROUP_HPP
