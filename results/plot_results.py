"""
生成报告中所需的各种图表：
1. 滑动窗口示意图（抽象绘制）
2. 预测值 vs 真实值散点图
3. 误差分布直方图
4. 某一典型区域的预测序列曲线（高流量区域 vs 低流量区域）
"""
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import mean_absolute_error
import joblib

# 设置中文字体（Windows）
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

RESULT_DIR = "."

# 加载预测结果和真实值
y_pred = np.load(f"{RESULT_DIR}/test_predictions.npy")      # (n_samples, 10, 20, 2)
y_true = np.load(f"{RESULT_DIR}/test_ground_truth.npy")     # (n_samples, 10, 20, 2)
scaler = joblib.load(f"{RESULT_DIR}/scaler.pkl")

# 合并所有区域、所有时间步
y_true_flat = y_true.reshape(-1, 2)
y_pred_flat = y_pred.reshape(-1, 2)

# ------------------------------------------------------------------
# 1. 滑动窗口示意图（直接绘制一个时间轴示意图）
def plot_sliding_window():
    fig, ax = plt.subplots(figsize=(10, 2))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 1)
    # 画出时间点
    for i in range(7):
        ax.axvline(i, ymin=0.2, ymax=0.8, color='gray', linestyle='--')
        if i < 6:
            ax.text(i + 0.1, 0.5, f't-{5-i}', ha='center')
        else:
            ax.text(i + 0.1, 0.5, f't+1 (预测)', ha='center', color='red')
    # 画窗口大括号
    ax.annotate('', xy=(0, 0.9), xytext=(6, 0.9), arrowprops=dict(arrowstyle='<->', color='blue'))
    ax.text(3, 0.95, '历史6个时间步', ha='center', color='blue', fontsize=12)
    ax.set_title('滑动窗口示意图（使用历史6个时间步预测未来1个时间步）')
    ax.axis('off')
    plt.tight_layout()
    plt.savefig(f"{RESULT_DIR}/sliding_window.png", dpi=150)
    plt.close()
    print("已保存: sliding_window.png")

# ------------------------------------------------------------------
# 2. 预测 vs 真实散点图（分别对入流量和出流量）
def plot_scatter():
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for i, name in enumerate(['入流量', '出流量']):
        ax = axes[i]
        ax.scatter(y_true_flat[:, i], y_pred_flat[:, i], s=1, alpha=0.5)
        max_val = max(y_true_flat[:, i].max(), y_pred_flat[:, i].max())
        ax.plot([0, max_val], [0, max_val], 'r--', label='理想预测')
        ax.set_xlabel('真实值')
        ax.set_ylabel('预测值')
        ax.set_title(f'{name} 散点图 (MAE={mean_absolute_error(y_true_flat[:, i], y_pred_flat[:, i]):.2f})')
        ax.legend()
    plt.tight_layout()
    plt.savefig(f"{RESULT_DIR}/scatter_plots.png", dpi=150)
    plt.close()
    print("已保存: scatter_plots.png")

# ------------------------------------------------------------------
# 3. 误差分布直方图
def plot_error_hist():
    errors = y_pred_flat - y_true_flat
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for i, name in enumerate(['入流量', '出流量']):
        ax = axes[i]
        sns.histplot(errors[:, i], bins=50, kde=True, ax=ax)
        ax.set_xlabel('预测误差')
        ax.set_title(f'{name} 误差分布')
    plt.tight_layout()
    plt.savefig(f"{RESULT_DIR}/error_hist.png", dpi=150)
    plt.close()
    print("已保存: error_hist.png")

# ------------------------------------------------------------------
# 4. 选取两个典型区域（高流量与低流量）画出时间序列预测对比
def plot_time_series():
    # 假设 test 样本对应的时间步从训练结束后的第一个时刻开始
    # 我们选取第一个测试样本的时间轴（连续多个预测样本）
    # 这里选择区域索引：高流量区域例如 (5,10)，低流量区域例如 (0,0)（可自行调整）
    high_region = (5, 10)   # 根据实际数据分布调整
    low_region = (0, 0)

    # 取前200个测试样本（即200个半小时，共100小时）
    n_show = 200
    y_true_high_in = y_true[:n_show, high_region[0], high_region[1], 0]
    y_pred_high_in = y_pred[:n_show, high_region[0], high_region[1], 0]
    y_true_low_in = y_true[:n_show, low_region[0], low_region[1], 0]
    y_pred_low_in = y_pred[:n_show, low_region[0], low_region[1], 0]

    fig, axes = plt.subplots(2, 1, figsize=(14, 8))
    axes[0].plot(y_true_high_in, label='真实值', alpha=0.7)
    axes[0].plot(y_pred_high_in, label='预测值', alpha=0.7)
    axes[0].set_title(f'高流量区域 (5,10) 入流量序列')
    axes[0].legend()
    axes[1].plot(y_true_low_in, label='真实值', alpha=0.7)
    axes[1].plot(y_pred_low_in, label='预测值', alpha=0.7)
    axes[1].set_title(f'低流量区域 (0,0) 入流量序列')
    axes[1].legend()
    plt.xlabel('时间步 (30分钟/步)')
    plt.tight_layout()
    plt.savefig(f"{RESULT_DIR}/time_series_regions.png", dpi=150)
    plt.close()
    print("已保存: time_series_regions.png")

if __name__ == "__main__":
    plot_sliding_window()
    plot_scatter()
    plot_error_hist()
    plot_time_series()