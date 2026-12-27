#ifndef LIE_GROUP_HPP
#define LIE_GROUP_HPP

#include <cassert>

#include <Eigen/Dense>

namespace inekf {
namespace SO3 {
    inline Eigen::Matrix3d skew(const Eigen::Vector3d& v) {
        Eigen::Matrix3d m;
        m(0,0)=0;      m(0,1)=-v(2);  m(0,2)=v(1);
        m(1,0)=v(2);   m(1,1)=0;      m(1,2)=-v(0);
        m(2,0)=-v(1);  m(2,1)=v(0);   m(2,2)=0;
        return m;
    }
    inline Eigen::Matrix3d Gamma(const Eigen::Vector3d& w, int m) {
        assert(m >= 0);
        const double theta2 = w.squaredNorm();
        const double theta = std::sqrt(theta2);
        const Eigen::Matrix3d A = skew(w);

        double inv_mfact = 1.0;  // 1/m!
        for (int k = 2; k <= m; ++k) inv_mfact /= k;

        double b = 0.0, c = 0.0;
        if (theta < 1.0) {
            // 級數：第 k 項 (−θ²)ᵏ/(2k+1+m)!，k ≤ 14 時截斷誤差 < 1/31! (可忽略)
            double tb = inv_mfact / (m + 1);
            double tc = tb / (m + 2);
            for (int k = 0; k < 15; ++k) {
                b += tb;
                c += tc;
                tb *= -theta2 / ((2 * k + 2 + m) * (2 * k + 3 + m));
                tc *= -theta2 / ((2 * k + 3 + m) * (2 * k + 4 + m));
                if (std::abs(tb) < 1e-18 && std::abs(tc) < 1e-18) break;  // 後面的項已經在捨入誤差以下
            }
        } else {
            b = std::sin(theta) / theta;
            c = (1.0 - std::cos(theta)) / theta2;
            double inv_jfact = 1.0;  // 1/j!
            for (int j = 0; j < m; ++j) {
                inv_jfact /= (j + 1);  // 1/(j+1)!
                const double nb = c;
                const double nc = (inv_jfact - b) / theta2;
                b = nb;
                c = nc;
            }
        }
        return inv_mfact * Eigen::Matrix3d::Identity() + b * A + c * (A * A);
    }
    
    // 指數 / 對數映射
    inline Eigen::Matrix3d Exp(const Eigen::Vector3d& w) { return Gamma(w, 0); }
    inline Eigen::Vector3d Log(const Eigen::Matrix3d& R) {  // 角度 ∈ [0, π]
        const Eigen::AngleAxisd aa(R);
        return aa.angle() * aa.axis();
    }
    // 左 / 右 Jacobian：J_r(φ) = J_l(−φ)
    inline Eigen::Matrix3d leftJacobian(const Eigen::Vector3d& w) { return Gamma(w, 1); }
    inline Eigen::Matrix3d rightJacobian(const Eigen::Vector3d& w) { return Gamma(-w, 1); }
    // J_l⁻¹(φ) = I − ½A + c A²，c = 1/θ² − cot(θ/2)/(2θ)，小角度用級數
    inline Eigen::Matrix3d leftJacobianInverse(const Eigen::Vector3d& w) {
        const double theta2 = w.squaredNorm();
        const double theta = std::sqrt(theta2);
        const Eigen::Matrix3d A = skew(w);
        const double c = (theta < 1e-2)
            ? 1.0 / 12.0 + theta2 / 720.0 + theta2 * theta2 / 30240.0
            : 1.0 / theta2 - 1.0 / (2.0 * theta * std::tan(0.5 * theta));
        return Eigen::Matrix3d::Identity() - 0.5 * A + c * (A * A);
    }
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
            AdjX.block<3, 3>(3 * i, 0).noalias() = SO3::skew(X.block<3, 1>(0, i + 2)) * R;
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
            AdjX.block<3, 3>(3 * i, 0).noalias() = -Rt * SO3::skew(X.block<3, 1>(0, i + 2));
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
