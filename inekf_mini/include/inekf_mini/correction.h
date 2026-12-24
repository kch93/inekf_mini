#ifndef CORRECTION_H
#define CORRECTION_H

#include "inekf_mini/types.h"

namespace inekf {
class RobotState;

// 量測模型 (o = outer_ref，b 是 block 的係數)：
//   量測 frame = 狀態 frame (left-invariant 觀測 Y = X b)：data = b0·R·o + b1·v + b2·p (+ b3·d)
//   量測 frame ≠ 狀態 frame (right-invariant 觀測 Y = X⁻¹ b)：data = Rᵀ (b0·o − b1·v − b2·p − b3·d)
// noise 是 data 的共變異數 (data 所在的 frame)。
// 常見的例子 (World 狀態)：
//   GPS / mocap 位置 p_w           ：frame World，b = [0 0 1]
//   base frame 的速度 Rᵀv           ：frame Body ，b = [0 −1 0]
//   base frame 的方向向量 Rᵀm       ：frame Body ，b = [1 0 0]，outer_ref = m
//   接觸點相對位置 Rᵀ(d − p)        ：frame Body ，b = [0 0 1 −1] (DynamicCorrectionBlock)
//
// 這兩個 block 只負責把 b 形式的量測轉成 Linearization；真正的修正 / 擴增在 RobotState。
// 不是 b 形式的量測可以自己組 Linearization，直接呼叫 RobotState::update / augment。

// b 形式的單一量測線性化。d_slot：已在狀態裡的擴增向量；is_new：要擴增的新向量 (Target::New)。
LinearizedRow linearizeB(const RobotState& state, FrameType frame_type, const Eigen::Vector4d& b,
                         const Eigen::Vector3d& outer_ref, const Eigen::Vector3d& data, const Eigen::Matrix3d& noise,
                         Slot d_slot = Slot(), bool is_new = false);
// b 形式量測需要的誤差定義
ErrorType requiredError(const RobotState& state, FrameType frame_type);

// --- 固定維度的量測 ---
class CorrectionBlock {
public:
    virtual ~CorrectionBlock() = default;
    FrameType frame_type = FrameType::World;
    Eigen::Vector3d b = Eigen::Vector3d::Zero(); // correction model [R v p] => [bR bv bp]
    struct Observation {
        Eigen::Vector3d outer_ref = Eigen::Vector3d::Zero();
        const char* name = nullptr;
        Eigen::Vector3d data = Eigen::Vector3d::Zero();
        Eigen::Matrix3d noise = Eigen::Matrix3d::Zero();

        Observation() = default;
        Observation(const char* n) : name(n) {}
    };
    std::vector<Observation> obs;

    void correct(RobotState& state) const;
};

// --- 會增減狀態的量測 (例如接觸點)：每個觀測自己記得它的 d 在狀態裡的 slot ---
class DynamicCorrectionBlock {
public:
    virtual ~DynamicCorrectionBlock() = default;
    FrameType frame_type = FrameType::Body;
    Eigen::Vector4d b = Eigen::Vector4d::Zero(); // correction model [R v p d] => [bR bv bp bd]
    Eigen::Matrix3d process_noise = Eigen::Matrix3d::Zero(); // process noise for the new d state
    // is_active 剛變成 false、但還在狀態裡的觀測要不要用這一步的資料再修正一次。
    // 離地 / 開始滑動的那一步資料通常不可信，設成 false 就只是把它從狀態拿掉。
    bool use_leaving_obs = true;
    struct Observation {
        Eigen::Vector3d outer_ref = Eigen::Vector3d::Zero();
        const char* name = nullptr;
        Eigen::Vector3d data = Eigen::Vector3d::Zero();
        Eigen::Matrix3d noise = Eigen::Matrix3d::Zero();
        bool is_active = false;
        Slot slot;   // 這個觀測的 d 在狀態裡的 handle (RobotState::contains 判斷是否還在)

        Observation() = default;
        Observation(const char* n) : name(n) {}
    };
    std::vector<Observation> obs;

    // 1. 用已在狀態裡的觀測修正  2. is_active = false 的移出狀態  3. 新的 is_active 加入狀態 (下一步才開始修正)
    void correct(RobotState& state);
    bool inState(const RobotState& state, int i) const;
};
} // namespace inekf

#endif // CORRECTION_H
