#ifndef TYPES_H
#define TYPES_H

#include <cstdint>
#include <memory>
#include <vector>

#include <Eigen/Dense>

namespace inekf {
    enum class FrameType { World, Body };
    enum class ErrorType { LeftInvariant, RightInvariant };

    // 擴增向量 (例如接觸點 d) 的 handle。由 RobotState::augment 發出，欄位搬動時 handle 不變；
    // remove 之後 generation 會變，舊的 handle 就失效 (RobotState::contains 回傳 false)。
    struct Slot {
        int index = -1;
        std::uint32_t generation = 0;
        bool valid() const { return index >= 0; }
    };

    // 量測在誤差座標下的線性化 (稀疏)：z ≈ Σ_j H_j ξ_j + 雜訊，雜訊共變異數 N 已經在誤差座標。
    // 每一項只指向一個 3 維的誤差區塊，所以 PHᵀ 與 S 只需要 P 的幾個欄塊。
    struct HTerm {
        enum class Target { Rotation, Velocity, Position, Vector, New };
        Target target;
        Slot slot;                 // target == Vector 時：哪一個擴增向量
        Eigen::Matrix3d H;
    };
    struct LinearizedRow {
        Eigen::Vector3d z = Eigen::Vector3d::Zero();   // 創新量 (Target::New 的擴增用不到)
        std::vector<HTerm> terms;
        Eigen::Matrix3d N = Eigen::Matrix3d::Zero();
    };
    struct Linearization {
        ErrorType error;           // 這個線性化成立的誤差定義 (left 觀測 ↔ LI，right 觀測 ↔ RI)
        std::vector<LinearizedRow> rows;
    };
} // namespace inekf

#endif // TYPES_H
