# inEKF_mini

足式機器人的不變量擴展卡爾曼濾波器 (Invariant EKF)：IMU 傳播 + 腿部運動學接觸修正。
核心函式庫 `inekf_mini` 只依賴 Eigen；`cassie_inekf_app` 用 Cassie 的離線資料驗證。

- 狀態：base 的姿態 / 速度 / 位置、IMU bias、每個靜止接觸點的位置 (接觸時才加進狀態)
- 支援 World / Body 兩種狀態座標 × Right / Left Invariant 兩種誤差定義，四種組合都經過數值驗證
- 量測模型是通用的 `Y = X b` / `Y = X⁻¹ b` 形式，接觸點、位置、速度、方向向量都可以用同一套程式碼

## 快速開始 (高階 API)

```cpp
#include "inekf_mini/contact_aided_inekf.h"

inekf::ContactAidedInEKF::Config cfg;
cfg.state.R_imu_in_base = R_ib;          // v_base = R_ib · v_imu
cfg.state.p_imu_in_base = p_ib;          // IMU 原點在 base frame 的位置
cfg.state.gyro_noise_std  = 1e-3;        // 雜訊「密度」[rad/s/√Hz]，每個取樣 σ = 密度/√dt
cfg.state.accel_noise_std = 1e-2;        // [m/s²/√Hz]
inekf::ContactAidedInEKF filter(4, cfg); // 4 個接觸槽 (例如四隻腳)

filter.initializeFromStaticImu(mean_gyro, mean_acc);  // 靜止時的平均：對齊重力、估 bias
// 或 filter.setState(R_world_base, v_world, p_world);

while (running) {
    filter.propagate(gyro, acc, dt);                  // IMU frame 的原始量測 (acc 靜止時 ≈ +g)
    std::vector<inekf::ContactMeasurement> c(4);
    for (int i = 0; i < 4; ++i) {
        c[i].active = foot_is_stationary[i];          // 只有「點不動」的接觸可以用
        c[i].position = foot_in_base[i];              // 腳相對 base 的位置 (base frame，正運動學)
        c[i].covariance = foot_cov[i];
    }
    filter.correctContacts(c);

    filter.position(); filter.velocity(); filter.orientation();   // world
    filter.bodyVelocity(); filter.angularVelocity(gyro);          // base frame
    filter.velocityCovariance();                                  // world frame 的 3×3
}
```

其他量測：`correctPosition(p_world, cov)` (mocap / GNSS)、`correctBodyVelocity(v_base, cov)`。
輸出一律是 world / base frame 的量，跟內部用哪種 frame / error 組合無關。

在其他 ROS 2 package 使用：

```cmake
find_package(inEKF_mini REQUIRED)
target_link_libraries(my_node inEKF_mini::inekf_mini)
```

## 慣例

| 項目 | 定義 |
|---|---|
| World frame 狀態 | `X = [R v p d₁ …]`，R = R_wb (base → world)，其餘向量都在 world |
| Body frame 狀態 | `X_body = X_world⁻¹` |
| Right-Invariant 誤差 | `X = Exp(ξ) X̂` |
| Left-Invariant 誤差 | `X = X̂ Exp(ξ)` |
| bias | `θ = [b_g; b_a]`，IMU frame，誤差 `θ = θ̂ + δθ` |
| P 的排列 | `[δθ (有估 bias 才有 6 維); ξ_R; ξ_v; ξ_p; ξ_d1; …]` |
| IMU 雜訊 | `RobotStateConfig::*_std` 是連續時間的密度 (不是每個取樣的標準差) |

## 低階 API

分兩層，核心只有 `RobotState`：

| | 負責 |
|---|---|
| `RobotState` | 狀態、傳播、**通用修正** `update(Linearization)`、**擴增 / 移除** `augment()` / `remove()` (用 `Slot` handle 管理擴增向量) |
| `Linearization` | 量測在誤差座標下的稀疏線性化：每列是幾個 `{目標 (R / v / p / 某個 Slot / 新向量), 3×3 H}` + 創新量 + 雜訊 |
| `CorrectionBlock` / `DynamicCorrectionBlock` | 把 b 形式的量測轉成 `Linearization` (`linearizeB`)；後者每個觀測自己記得它的 `Slot` |

設計上的兩個重點：

- **擴增跟修正共用同一個線性化**：新向量的共變異數直接由 `0 = H_base ξ + H_new ξ_new + 雜訊` 解出
  (`ξ_new = −H_new⁻¹(H_base ξ + 雜訊)`)，不另外推導。不是 b 形式的量測，自己組 `Linearization` 就能修正和擴增。
- **沒有 registry、沒有指標**：擴增向量的欄位由 `RobotState` 的 slot 表管理，欄位搬動時 handle 不變，
  移除後舊 handle 失效 (generation)。所以 block 互相獨立，`RobotState` 與 `ContactAidedInEKF` 都可以複製。

量測模型 (`o` = `outer_ref`，`b` = block 的係數)：

| 量測 frame 跟狀態 frame | 觀測形式 | data |
|---|---|---|
| 相同 (left-invariant 觀測) | `Y = X b` | `b0·R·o + b1·v + b2·p + b3·d` |
| 不同 (right-invariant 觀測) | `Y = X⁻¹ b` | `Rᵀ (b0·o − b1·v − b2·p − b3·d)` |

常見例子 (World 狀態)：位置 `p` → frame World、`b = [0 0 1]`；base 速度 `Rᵀv` → frame Body、`b = [0 −1 0]`；
方向向量 `Rᵀm` → frame Body、`b = [1 0 0]`、`o = m`；接觸點 `Rᵀ(d − p)` → frame Body、`b = [0 0 1 −1]`。

## 驗證

```bash
colcon build --base-paths src --packages-select inEKF_mini
./build/inEKF_mini/test_inekf_math          # 數學：解析式 vs. 有限差分
./build/inEKF_mini/test_contact_aided_inekf # API 行為 + Monte Carlo 一致性
```

`test_inekf_math`：
- Γ_m (m = 0…4，θ 從 0 到 3) 對照級數；SE_K(3) 的 Exp / Log / Adjoint 對照矩陣指數
- 傳播的均值：World 對照 RK4 積分；Body 對照 World
- 傳播的 Φ：**四種組合 × 有無槓桿臂 × |ω| 從 0 到 20 rad/s**，用有限差分重建，跟 `propagate()` 的 P 比較 (相對誤差 < 1e-6)
- 修正：位置、速度、方向向量、接觸點四種量測，四種組合從同一個先驗出發結果要一致，並對照數值 H 的 EKF
- 接觸點加入狀態時的均值與共變異數：7 種 b 係數 (含反號、b0 + outer_ref、b3 不等於 −b2) × 兩種 block frame × 四種組合，同一步加入兩個點，F、G 用有限差分重建；移除接觸點後 P 是原本的子矩陣

`test_contact_aided_inekf`：模擬帶 IMU 雜訊、bias 隨機遊走、對角步態接觸的軌跡，四種組合各跑 16 次，
base 狀態 (15 維) 的平均 NEES ≈ 13.3 (期望 15，略保守是因為濾波器假設接觸點會微滑)。

### 速度

World-RI、`-O2`，4 個接觸 (P 是 27×27)：propagate 8.0 µs、correct 7.5 µs (檢驗前的原始版本一步合計約 20 µs)。
傳播利用 InEKF 的結構 (四種組合都成立)：擴增向量的 Φ 是 3×3 區塊對角、只透過 bias 欄跟基本狀態耦合；
Ad Q Adᵀ 用區塊閉式解。擴增向量越多省越多。

### Cassie 離線資料 (10 s，2 kHz)

```bash
ros2 run inEKF_mini cassie_inekf_app   # 在 workspace 根目錄執行
python3 src/inEKF_mini/src/plot.py
```

| | 傾角誤差 (平均) | 速度 RMSE x / y / z [m/s] | 位置 RMSE x / y / z [m] |
|---|---|---|---|
| 修正前 | 0.18° | 0.017 / 0.039 / 0.012 | 0.020 / 0.051 / 0.024 |
| 修正後 | 0.12° | 0.006 / 0.038 / 0.008 | 0.011 / 0.056 / 0.036 |

(yaw 與水平位置不可觀，長時間一定會漂；接觸由腳速度 < 0.65 m/s 判定)

## 2026-12 檢驗時修掉的問題

用上面的測試抓到的 (`test_inekf_math` 的 130 項，原本的程式碼有 119 項失敗)：

1. **IMU 外參沒進 bias Jacobian**：Φ 的 bias 欄假設 `w = w_raw − b_g`，實際是 `R_ib (w_raw − b_g)`。Cassie 的 `R_ib = diag(1, −1, −1)`，y、z 軸 bias 的修正方向是反的。槓桿臂的向心項對 b_g 的耦合也補上了。
2. **過程噪聲沒轉到 base frame** (各軸不同的雜訊會轉錯方向)。
3. **Γ₂、Γ₃ 小角度的相消誤差**：|φ| 在 1e-6 ~ 1e-2 之間 (機器人幾乎靜止時的 ω·dt) Γ₃ 誤差可以到 1e2。改成小角度用級數；bias 耦合項 Ψ 改用 Gauss-Legendre 積分 (舊的閉式解要除以 |ω|⁷)。
4. **Body frame 的位置傳播** dt² 項正負號錯；Body frame 的 Φ bias 欄少一個負號、Body-LI 用了 world 的量。現在一律用 world 量算再轉換。
5. **新接觸點的共變異數只在 b₃ = −1 時正確** (一般的 b 用錯的係數；`b0` 也漏乘)。改成在配對的誤差座標下推導，必要時轉換。
6. `reset()`：Body frame 姿態沒轉置、擴增狀態存在時 X 跟 P 維度會對不上、把取樣變異數當成雜訊密度 → 改成 `initialize_from_static_imu()`。
7. bias 關掉時 `base_ang_vel()` / `get_bg()` 讀到大小 0 的向量 (未定義行為)。
8. `RobotState` 的 `frame_type` / `error_type` 是參照成員，複製後會指向原物件 → 改成函式。
9. `correction.h` 沒有前置宣告 `RobotState`，單獨 include 會編不過。
10. Cassie 範例：腳位置的共變異數用了 toe frame 的 Jacobian 卻當成 pelvis frame。改正後垂直方向變得過度自信，所以加了明確的運動學模型誤差 (`model_error_std`，Cassie 的彈簧與閉鏈不在 URDF 裡)。

## 已知限制

- 槓桿臂只補向心項，忽略角加速度項 `ω̇ × r`。
- `DynamicCorrectionBlock::use_leaving_obs` 預設 true (保留舊行為：離地那一步仍用當下資料修正)；`ContactAidedInEKF` 預設不用。
- `src/main.cpp` (ROS 節點原型) 沒有編譯，用的是舊 API (`reset`、兩個參數的 `set_measurements`)。
- `colcon test` 的 flake8 / pep257 / uncrustify / xmllint 是既有的程式碼風格檢查，還沒處理。
