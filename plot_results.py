"""
Generate figures for the report:
1. Sliding window illustration
2. Scatter plots (predicted vs true)
3. Error histogram
4. Time series comparison for typical regions (high vs low traffic)
"""
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error
import joblib

# Use default sans-serif font (no Chinese)
plt.rcParams['font.sans-serif'] = ['DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

RESULT_DIR = "results"   # because we run from Taxi_prediction directory

# Load prediction results and ground truth
y_pred = np.load(f"{RESULT_DIR}/test_predictions.npy")      # (n_samples, 10, 20, 2)
y_true = np.load(f"{RESULT_DIR}/test_ground_truth.npy")     # (n_samples, 10, 20, 2)
scaler = joblib.load(f"{RESULT_DIR}/scaler.pkl")

# Flatten for overall metrics
y_true_flat = y_true.reshape(-1, 2)
y_pred_flat = y_pred.reshape(-1, 2)

def plot_sliding_window():
    fig, ax = plt.subplots(figsize=(10, 2))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 1)
    # Draw time points
    for i in range(7):
        ax.axvline(i, ymin=0.2, ymax=0.8, color='gray', linestyle='--')
        if i < 6:
            ax.text(i + 0.1, 0.5, f't-{5-i}', ha='center')
        else:
            ax.text(i + 0.1, 0.5, 't+1 (prediction)', ha='center', color='red')
    # Draw bracket for historical window
    ax.annotate('', xy=(0, 0.9), xytext=(6, 0.9), arrowprops=dict(arrowstyle='<->', color='blue'))
    ax.text(3, 0.95, '6 historical time steps', ha='center', color='blue', fontsize=12)
    ax.set_title('Sliding window: use 6 steps to predict next 1 step')
    ax.axis('off')
    plt.tight_layout()
    plt.savefig(f"{RESULT_DIR}/sliding_window.png", dpi=150)
    plt.close()
    print("Saved: sliding_window.png")

def plot_scatter():
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for i, name in enumerate(['Inflow', 'Outflow']):
        ax = axes[i]
        ax.scatter(y_true_flat[:, i], y_pred_flat[:, i], s=1, alpha=0.5)
        max_val = max(y_true_flat[:, i].max(), y_pred_flat[:, i].max())
        ax.plot([0, max_val], [0, max_val], 'r--', label='Ideal prediction')
        ax.set_xlabel('True value')
        ax.set_ylabel('Predicted value')
        mae = mean_absolute_error(y_true_flat[:, i], y_pred_flat[:, i])
        ax.set_title(f'{name} scatter plot (MAE={mae:.2f})')
        ax.legend()
    plt.tight_layout()
    plt.savefig(f"{RESULT_DIR}/scatter_plots.png", dpi=150)
    plt.close()
    print("Saved: scatter_plots.png")

def plot_error_hist():
    errors = y_pred_flat - y_true_flat
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for i, name in enumerate(['Inflow', 'Outflow']):
        ax = axes[i]
        ax.hist(errors[:, i], bins=50, density=True, alpha=0.7, color='steelblue', edgecolor='black')
        ax.set_xlabel('Prediction error')
        ax.set_ylabel('Density')
        ax.set_title(f'{name} error distribution')
        mean_err = np.mean(errors[:, i])
        ax.axvline(mean_err, color='red', linestyle='--', label=f'Mean = {mean_err:.2f}')
        ax.legend()
    plt.tight_layout()
    plt.savefig(f"{RESULT_DIR}/error_hist.png", dpi=150)
    plt.close()
    print("Saved: error_hist.png")

def plot_time_series():
    # Select a high-traffic region and a low-traffic region (adjust indices if needed)
    high_region = (5, 10)   # modify based on your data distribution
    low_region = (0, 0)
    n_show = 200
    y_true_high = y_true[:n_show, high_region[0], high_region[1], 0]   # inflow
    y_pred_high = y_pred[:n_show, high_region[0], high_region[1], 0]
    y_true_low = y_true[:n_show, low_region[0], low_region[1], 0]
    y_pred_low = y_pred[:n_show, low_region[0], low_region[1], 0]

    fig, axes = plt.subplots(2, 1, figsize=(14, 8))
    axes[0].plot(y_true_high, label='Ground truth', alpha=0.7)
    axes[0].plot(y_pred_high, label='Prediction', alpha=0.7)
    axes[0].set_title(f'High-traffic region (grid {high_region}) inflow series')
    axes[0].legend()
    axes[1].plot(y_true_low, label='Ground truth', alpha=0.7)
    axes[1].plot(y_pred_low, label='Prediction', alpha=0.7)
    axes[1].set_title(f'Low-traffic region (grid {low_region}) inflow series')
    axes[1].legend()
    axes[1].set_xlabel('Time step (30 min/step)')
    plt.tight_layout()
    plt.savefig(f"{RESULT_DIR}/time_series_regions.png", dpi=150)
    plt.close()
    print("Saved: time_series_regions.png")

if __name__ == "__main__":
    plot_sliding_window()
    plot_scatter()
    plot_error_hist()
    plot_time_series()