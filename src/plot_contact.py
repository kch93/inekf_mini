from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

# =================================================================================
# 1. 載入資料
# =================================================================================
root_dir = Path(__file__).parent.parent
data_dir = root_dir / 'data'

print("正在載入資料...")

try:
    zupt_df = pd.read_csv(Path(__file__).parent / 'zupt_result.csv')
except FileNotFoundError:
    print("錯誤：找不到 zupt_result.csv，請先執行修改後的 C++ 程序。")
    exit()

t           = zupt_df['t'].values
left_zupt   = zupt_df['left_zupt'].values.astype(bool)
right_zupt  = zupt_df['right_zupt'].values.astype(bool)
left_gt     = zupt_df['left_gt'].values.astype(bool)
right_gt    = zupt_df['right_gt'].values.astype(bool)
left_vel  = zupt_df['left_vel_norm'].values
right_vel = zupt_df['right_vel_norm'].values

# =================================================================================
# 2. 計算統計
# =================================================================================
def contact_stats(pred, gt, name):
    tp = np.sum(pred & gt)
    fp = np.sum(pred & ~gt)
    fn = np.sum(~pred & gt)
    tn = np.sum(~pred & ~gt)
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall    = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1        = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
    print(f"[{name}] Precision={precision:.3f}  Recall={recall:.3f}  F1={f1:.3f}  "
          f"TP={tp}  FP={fp}  FN={fn}  TN={tn}")
    return precision, recall, f1

# print("\n--- Threshold 掃描 ---")
# for thresh in [0.3, 0.4, 0.5, 0.6, 0.7, 0.8]:
#     pred = left_vel < thresh
#     tp = np.sum(pred & left_gt)
#     fp = np.sum(pred & ~left_gt)
#     fn = np.sum(~pred & left_gt)
#     precision = tp / (tp + fp) if (tp + fp) > 0 else 0
#     recall = tp / (tp + fn) if (tp + fn) > 0 else 0
#     f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
#     print(f"thresh={thresh:.1f}  P={precision:.3f}  R={recall:.3f}  F1={f1:.3f}")

# print("\n--- Threshold 掃描 ---")
# for thresh in [0.3, 0.4, 0.5, 0.6, 0.7, 0.8]:
#     pred = right_vel < thresh
#     tp = np.sum(pred & right_gt)
#     fp = np.sum(pred & ~right_gt)
#     fn = np.sum(~pred & right_gt)
#     precision = tp / (tp + fp) if (tp + fp) > 0 else 0
#     recall = tp / (tp + fn) if (tp + fn) > 0 else 0
#     f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
#     print(f"thresh={thresh:.1f}  P={precision:.3f}  R={recall:.3f}  F1={f1:.3f}")

print("\n--- 接觸偵測統計 ---")
contact_stats(left_zupt,  left_gt,  "Left  ZUPT vs GT")
contact_stats(right_zupt, right_gt, "Right ZUPT vs GT")

print("接觸相均值:", left_vel[left_gt].mean(), " std:", left_vel[left_gt].std())
print("非接觸相均值:", left_vel[~left_gt].mean(), " std:", left_vel[~left_gt].std())

# =================================================================================
# 3. 繪圖
# =================================================================================
def plot_contact_bar(ax, t, signal, color, alpha=0.6):
    """將 0/1 訊號畫成填色色塊"""
    ax.fill_between(t, 0, 1, where=signal.astype(bool),
                    color=color, alpha=alpha, step='post')

fig, axes = plt.subplots(4, 1, figsize=(18, 10), sharex=True)

# --- 左腳 ---
ax = axes[0]
plot_contact_bar(ax, t, left_gt,   color='steelblue', alpha=0.5)
plot_contact_bar(ax, t, left_zupt, color='tomato',    alpha=0.4)
ax.set_ylim(-0.1, 1.1)
ax.set_yticks([])
ax.set_ylabel("Left Foot", fontsize=11)
ax.set_title("Contact Detection: ZUPT vs Ground Truth", fontsize=13)
gt_patch   = mpatches.Patch(color='steelblue', alpha=0.5, label='GT Contact')
zupt_patch = mpatches.Patch(color='tomato',    alpha=0.4, label='ZUPT Detection')
ax.legend(handles=[gt_patch, zupt_patch], loc='upper right')

# --- 左腳 XOR（偵測錯誤區間） ---
ax = axes[1]
left_error = left_zupt ^ left_gt
plot_contact_bar(ax, t, left_error, color='orange', alpha=0.7)
ax.set_ylim(-0.1, 1.1)
ax.set_yticks([])
ax.set_ylabel("Left Error", fontsize=11)
err_patch = mpatches.Patch(color='orange', alpha=0.7, label='Mismatch (FP + FN)')
ax.legend(handles=[err_patch], loc='upper right')

# --- 右腳 ---
ax = axes[2]
plot_contact_bar(ax, t, right_gt,   color='steelblue', alpha=0.5)
plot_contact_bar(ax, t, right_zupt, color='tomato',    alpha=0.4)
ax.set_ylim(-0.1, 1.1)
ax.set_yticks([])
ax.set_ylabel("Right Foot", fontsize=11)
ax.legend(handles=[gt_patch, zupt_patch], loc='upper right')

# --- 右腳 XOR ---
ax = axes[3]
right_error = right_zupt ^ right_gt
plot_contact_bar(ax, t, right_error, color='orange', alpha=0.7)
ax.set_ylim(-0.1, 1.1)
ax.set_yticks([])
ax.set_ylabel("Right Error", fontsize=11)
ax.set_xlabel("Time (s)", fontsize=11)
ax.legend(handles=[err_patch], loc='upper right')

for ax in axes:
    ax.grid(True, axis='x', alpha=0.3)

fig2, axes2 = plt.subplots(2, 1, figsize=(18, 6), sharex=True)

for i, (vel, gt, name) in enumerate(zip(
        [left_vel, right_vel],
        [left_gt,  right_gt],
        ['Left', 'Right'])):

    ax = axes2[i]
    ax.plot(t, vel, color='gray', linewidth=0.5, label='Foot vel norm')
    # GT 接觸區間塗綠色底
    ax.fill_between(t, 0, vel.max(), where=gt,
                    color='steelblue', alpha=0.2, step='post', label='GT Contact')
    ax.axhline(0.65, color='tomato', linestyle='--', linewidth=1, label='threshold=0.65')
    ax.set_ylabel(f'{name} (m/s)', fontsize=11)
    ax.legend(loc='upper right')
    ax.grid(True, alpha=0.3)

axes2[0].set_title("Foot Velocity Norm vs GT Contact")
axes2[1].set_xlabel("Time (s)", fontsize=11)

plt.tight_layout()
# plt.savefig(Path(__file__).parent / 'contact_comparison.png', dpi=150)
# print("\n[INFO] 圖已存為 contact_comparison.png")
plt.show()