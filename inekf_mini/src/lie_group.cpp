#include "inekf_mini/math/lie_group.hpp"

#include <cmath>

namespace inekf {

// Γ_m(φ) = Σ_{n≥0} Aⁿ/(n+m)!，A = φ^。因為 A³ = −θ²A，可以寫成
//   Γ_m = I/m! + b_m A + c_m A²,  b_m = Σ_k (−θ²)ᵏ/(2k+1+m)!,  c_m = Σ_k (−θ²)ᵏ/(2k+2+m)!
// 大角度用 m = 0 的閉式解加上遞迴：b_{m+1} = c_m,  c_{m+1} = (1/(m+1)! − b_m)/θ²
// 舊版對 m ≥ 2 直接用閉式解，θ 落在 1e-6 ~ 1e-2 時分子相消，Γ_3 的誤差可以大到 1e2
// (IMU 幾乎不轉的時候，φ = ω·dt 正好落在這個區間)。
Eigen::Matrix3d GammaSO3(const Eigen::Vector3d& w, int m) {
    assert(m >= 0);
    const double theta2 = w.squaredNorm();
    const double theta = std::sqrt(theta2);
    const Eigen::Matrix3d A = SO3::hat(w);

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

namespace SO3 {

Eigen::Vector3d Log(const Eigen::Matrix3d& R) {
    const Eigen::AngleAxisd aa(R);
    return aa.angle() * aa.axis();
}

// J_l⁻¹(φ) = I − ½A + (1/θ² − cot(θ/2)/(2θ)) A²
Eigen::Matrix3d leftJacobianInverse(const Eigen::Vector3d& w) {
    const double theta2 = w.squaredNorm();
    const double theta = std::sqrt(theta2);
    const Eigen::Matrix3d A = hat(w);
    double c;
    if (theta < 1e-2) {
        c = 1.0 / 12.0 + theta2 / 720.0 + theta2 * theta2 / 30240.0;
    } else {
        c = 1.0 / theta2 - 1.0 / (2.0 * theta * std::tan(0.5 * theta));
    }
    return Eigen::Matrix3d::Identity() - 0.5 * A + c * (A * A);
}

}  // namespace SO3
}  // namespace inekf
