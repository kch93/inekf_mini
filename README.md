# inEKF_mini

足式機器人的不變量擴展卡爾曼濾波器 (Invariant EKF)：IMU 傳播 + 腿部運動學接觸修正。
核心函式庫 `inekf_mini` 只依賴 Eigen；`cassie_inekf_app` 用 Cassie 的離線資料驗證。

- 狀態：base 的姿態 / 速度 / 位置、IMU bias、每個靜止接觸點的位置 (接觸時才加進狀態)
- 支援 World / Body 兩種狀態座標 × Right / Left Invariant 兩種誤差定義，四種組合都經過數值驗證
- 量測模型是通用的 `Y = X b` / `Y = X⁻¹ b` 形式，接觸點、位置、速度、方向向量都可以用同一套程式碼

## 快速開始 (範例包裝 `ContactAidedInEKF`)

`ContactAidedInEKF` 是放在 `src/contact_aided/` 的**應用層範例** (接觸槽管理 + 發散檢查)，
不屬於 `inekf_mini` 核心，也不會安裝 / 匯出；要用就把這兩個檔案複製到自己的專案。
核心只提供 `RobotState` 與 `CorrectionBlock` / `DynamicCorrectionBlock`。

```cpp
#include "contact_aided_inekf.h"   // src/contact_aided/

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
| P 的排列 | `[δθ (有估 bias 才有 6 維); ξ_R; ξ_v; ξ_p; ξ_d1; …]` (見下) |
| IMU 雜訊 | `RobotStateConfig::*_noise_std` / `*_bias_std` 是**連續時間的密度** [單位/√Hz]，不是每個取樣的標準差：σ_取樣 = 密度 / √dt |

P 的排列 (bias 在最前面) 是刻意的：擴增向量 (接觸點) 永遠接在尾端，加入 / 移除都只動最後幾列欄，
bias 與基本狀態的索引固定不變。DRIFT 等實作把 bias 放最後，每次擴增都要把 bias 的列欄往後搬。

```
         θ (6)    ξ_R  ξ_v  ξ_p    ξ_d1  ξ_d2 …        X (World)          X (Body) = X_world⁻¹
P =  [  b_g b_a | R    v    p   |  d1    d2   … ]      [R  v  p  d1 …]    [Rᵀ  −Rᵀv  −Rᵀp  −Rᵀd1 …]
         固定       固定 (基本)    ← 擴增向量，接在尾端    [0  I          ]    [0    I               ]
```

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

量測模型用 `setModel(frame, ref, v, p, d)` 設定，係數就是量測式本身 (v、p、d 都是 world 的量，`o` = `outer_ref`)：

```
data = 在 frame 下表示的 ( ref·o + v·v + p·p + d·d )
  frame = World：data 就是括號裡的 world 向量，o 是固定在機身上的向量 (以 R·o 出現)
  frame = Body ：data = Rᵀ(括號)，o 是固定在 world 的向量
```

| 量測 | 寫法 |
|---|---|
| 位置 `p` (mocap / GNSS) | `setModel(World, 0, 0, 1)` |
| base frame 的速度 `Rᵀv` | `setModel(Body, 0, 1, 0)` |
| base frame 的方向向量 `Rᵀm` (磁力計) | `setModel(Body, 1, 0, 0)`，`obs.outer_ref = m` |
| 接觸點相對位置 `Rᵀ(d − p)` | `setModel(Body, 0, 0, -1, 1)` (DynamicCorrectionBlock) |

不管狀態存 World 還是 Body，同一個設定的物理意義都一樣。內部的 `b` 係數是不變量觀測的原始形式
(`Y = X b` 或 `Y = X⁻¹ b`；Body 量測的 v、p、d 係數跟 setModel 差一個負號)，直接填 `b` 也還可以用。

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
3. **Γ₂、Γ₃ 小角度的相消誤差**：|φ| 在 1e-6 ~ 1e-2 之間 Γ₃ 誤差可以到 1e2。改成小角度用級數；bias 耦合項 Ψ 改用 Gauss-Legendre 積分 (舊的閉式解要除以 |ω|⁷)。
   **實際影響比 Γ₃ 本身小很多**：Γ₃ 只出現在 Ψ₂ = [a]× Γ₃ᵀ dt³，被 dt³ 壓掉。1 kHz、真實 IMU 雜訊下幾乎看不出來；
   要到 |ω| ≈ 1e-5 ~ 1e-6 rad/s (例如沒有雜訊的模擬、機器人靜止) P 才會明顯錯 (見下方跟 DRIFT 的比較)。
4. **Body frame 的位置傳播** dt² 項正負號錯；Body frame 的 Φ bias 欄少一個負號、Body-LI 用了 world 的量。現在一律用 world 量算再轉換。
5. **新接觸點的共變異數只在 b₃ = −1 時正確** (一般的 b 用錯的係數；`b0` 也漏乘)。改成在配對的誤差座標下推導，必要時轉換。
6. `reset()`：Body frame 姿態沒轉置、擴增狀態存在時 X 跟 P 維度會對不上、把取樣變異數當成雜訊密度 → 改成 `initialize_from_static_imu()`。
7. bias 關掉時 `base_ang_vel()` / `get_bg()` 讀到大小 0 的向量 (未定義行為)。
8. `RobotState` 的 `frame_type` / `error_type` 是參照成員，複製後會指向原物件 → 改成函式。
9. `correction.h` 沒有前置宣告 `RobotState`，單獨 include 會編不過。
10. Cassie 範例：腳位置的共變異數用了 toe frame 的 Jacobian 卻當成 pelvis frame。改正後垂直方向變得過度自信，所以加了明確的運動學模型誤差 (`model_error_std`，Cassie 的彈簧與閉鏈不在 URDF 裡)。

## 跟 DRIFT 比較 (2026-12-24)

DRIFT (UMich，`src/ASV_localization`，船用分支，沒有腿部接觸修正) 是同一套 Hartley 2020 數學的另一個實作。
同樣的狀態 (World-RI、4 個擴增向量、P 27×27)、同樣的 IMU、過程噪聲設 0 (P⁺ = Φ P Φᵀ)，比較傳播一步：

| \|ω\| [rad/s] (dt = 1 ms) | 2 | 1e-2 | 1e-3 | 1e-4 | 1e-5 | 1e-6 | 1e-7 |
|---|---|---|---|---|---|---|---|
| P 相對差 (DRIFT vs inekf_mini) | 3e-6 | 3e-6 | 3e-6 | 6e-6 | **0.06** | **0.92** | 4e-6 |

- 正常角速度下兩者一致 (inekf_mini 的 Φ 經有限差分驗證)。
- DRIFT 的 Γ₃ 用跟舊版相同的閉式解、小角度門檻 1e-10，所以 |ω| ≈ 1e-5 ~ 1e-6 rad/s 時 P 錯 6% ~ 92%；
  更小時切到小角度分支又正常。真實 IMU 扣掉 bias 後的雜訊約 1e-3 rad/s，很少落在這區；沒有雜訊的模擬靜止時會。
- DRIFT 的 bias 定義在 body frame (先轉再扣)，所以它沒有舊版 inekf_mini 的「bias Jacobian 漏 R_ib」問題。
- DRIFT 的重力常數是 9.80 (標準重力 9.80665)，每步均值差 6.7e-6 m/s，會被加速度計 bias 吸收。
- **速度** (同機器、`-O2`、4 個擴增向量)：propagate inekf_mini 8.0 µs，DRIFT 20.8 µs (Φ P Φᵀ 與 (ΦG) Q (ΦG)ᵀ 都是稠密乘法)。

## 已知限制

- 槓桿臂只補向心項，忽略角加速度項 `ω̇ × r`。
- `DynamicCorrectionBlock::use_leaving_obs` 預設 true (保留舊行為：離地那一步仍用當下資料修正)；`ContactAidedInEKF` 預設不用。
- `src/main.cpp` (ROS 節點原型) 沒有編譯，用的是舊 API (`reset`、兩個參數的 `set_measurements`)。
- `colcon test` 的 flake8 / pep257 / uncrustify / xmllint 是既有的程式碼風格檢查，還沒處理。
