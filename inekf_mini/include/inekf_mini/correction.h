#ifndef CORRECTION_H
#define CORRECTION_H

#include "inekf_mini/types.h"
#include <type_traits>

namespace inekf {
class CorrectionRegistry;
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

// --- 修正塊基底類別 ---
class CorrectionBlock { // for non-dType observation, which does not change the structure of state and covariance
public:
    virtual ~CorrectionBlock() = default;
    FrameType frame_type = FrameType::World;
    Eigen::Vector3d b = Eigen::Vector3d::Zero(); // correction model [R v p] => [bR bv bp]
    struct Observation {
        Eigen::Vector3d outer_ref = Eigen::Vector3d::Zero();
        const char* name = nullptr;
        Eigen::Vector3d data = Eigen::Vector3d::Zero();
        Eigen::Matrix3d noise = Eigen::Matrix3d::Zero();

        // 支援obs.resize(n);預先置觀測數量，及動態生成
        Observation() = default;
        Observation(const char* n) : name(n) {}
    };
    std::vector<Observation> obs;

    void correct(RobotState& state);
};

class DynamicCorrectionBlock { // for dType observation, which may change the structure of state and covariance
protected:
    CorrectionRegistry* Registry_ = nullptr;
public:
    virtual ~DynamicCorrectionBlock() = default;
    void setRegistry(CorrectionRegistry* mgr) { Registry_ = mgr; }
    FrameType frame_type = FrameType::Body;
    Eigen::Vector4d b = Eigen::Vector4d::Zero(); // correction model [R v p d] => [bR bv bp bd]
    Eigen::Matrix3d process_noise = Eigen::Matrix3d::Zero(); // process noise for the new d state
    // is_active 剛變成 false、但還在矩陣裡的觀測要不要用這一步的資料再修正一次。
    // 離地 / 開始滑動的那一步資料通常不可信，設成 false 就只是把它從狀態拿掉。
    bool use_leaving_obs = true;
    struct Observation {
        Eigen::Vector3d outer_ref = Eigen::Vector3d::Zero();
        const char* name = nullptr;
        Eigen::Vector3d data = Eigen::Vector3d::Zero();
        Eigen::Matrix3d noise = Eigen::Matrix3d::Zero();
        bool is_active = false;
        // 這個觀測對應的 d 在 X 的第幾欄 (-1 = 不在狀態裡)，由 RobotState::update_structure 維護
        std::shared_ptr<int> index_ptr = std::make_shared<int>(-1);

        Observation() = default;
        Observation(const char* n) : name(n) {}
    };
    std::vector<Observation> obs;

    // 用「已經在狀態裡」的觀測修正，然後依 is_active 加入 / 移除 d (新加入的下一步才開始修正)
    void correct(RobotState& state);
};

class CorrectionRegistry {
public: // CorrectionBlock 純生成，DynamicCorrectionBlock 會掛載到 blocks(Registry) 後被 RobotState 查閱並調整矩陣結構
    std::vector<std::shared_ptr<DynamicCorrectionBlock>> blocks;
    template <typename T, typename... Args>
    std::shared_ptr<T> addBlock(Args&&... args) {
        auto new_block = std::make_shared<T>(std::forward<Args>(args)...);
        if constexpr (std::is_base_of_v<DynamicCorrectionBlock, std::decay_t<T>>) {
            new_block->setRegistry(this);
            blocks.push_back(new_block);
        }
        return new_block;
    }
};
} // namespace inekf

#endif // CORRECTION_H
