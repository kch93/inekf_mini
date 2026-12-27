#ifndef CORRECTION_H
#define CORRECTION_H

#include <vector>

#include "inekf_mini/robot_state.h"

namespace inekf {

// 不變量觀測，o = outer_ref，noise 是 data 的共變異數 (R、v、p、d 是狀態存的量)
//   量測 frame = 狀態 frame (Y = X b)  ：data = bR·R·o + bv·v + bp·p + bd·d
//   量測 frame ≠ 狀態 frame (Y = X⁻¹ b)：data = Rᵀ (bR·o − bv·v − bp·p − bd·d)
//
//   例 (狀態存 World 或 Body 都一樣)   frame   b
//     位置 p                           World   [0  0  1]
//     base 速度 Rᵀv                    Body    [0 −1  0]
//     方向向量 Rᵀm (o = m)             Body    [1  0  0]
//     接觸點 Rᵀ(d − p)                 Body    [0  0  1 −1]
struct Observation {
    const char* name = nullptr;
    Eigen::Vector3d outer_ref = Eigen::Vector3d::Zero();
    Eigen::Vector3d data = Eigen::Vector3d::Zero();
    Eigen::Matrix3d noise = Eigen::Matrix3d::Zero();
};

struct DynamicObservation : Observation {
    bool is_active = false;
    Slot slot;   // 由 correct() 管理
};

// 固定維度的量測
class CorrectionBlock {
public:
    FrameType frame_type = FrameType::World;
    Eigen::Vector3d b = Eigen::Vector3d::Zero();   // [bR bv bp]
    std::vector<Observation> obs;

    void correct(RobotState& state) const;
};

// 會增減狀態的量測 (例如接觸點)，bd 不能是 0
class DynamicCorrectionBlock {
public:
    FrameType frame_type = FrameType::Body;
    Eigen::Vector4d b = Eigen::Vector4d::Zero();   // [bR bv bp bd]
    Eigen::Matrix3d process_noise = Eigen::Matrix3d::Zero();
    bool use_leaving_obs = true;                   // 離開的那一步要不要再修正一次
    std::vector<DynamicObservation> obs;

    void correct(RobotState& state);               // 修正 → 移出 → 加入 (下一步才開始修正)
};
} // namespace inekf

#endif // CORRECTION_H