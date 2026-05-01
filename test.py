"""
出租车流量预测 - 测试脚本
功能：加载训练好的模型和归一化器，使用测试集评估并输出MAE和RMSE。
"""

import os
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error
import tensorflow as tf
import joblib
import warnings
warnings.filterwarnings('ignore')

# ------------------------------
# 1. 配置参数
# ------------------------------
DATA_DIR = "data"
TEST_PATH = os.path.join(DATA_DIR, "volume_test.npz")
RESULT_DIR = "results"
MODEL_PATH = os.path.join(RESULT_DIR, "model.h5")
SCALER_PATH = os.path.join(RESULT_DIR, "scaler.pkl")
TRAIN_NORM_PATH = os.path.join(RESULT_DIR, "train_norm.npy")
TEST_NORM_PATH = os.path.join(RESULT_DIR, "test_norm.npy")

HIST_STEPS = 6
PRED_STEPS = 1
HEIGHT = 10
WIDTH = 20
CHANNELS = 2

# ------------------------------
# 2. 加载归一化器与归一化数据
# ------------------------------
print("加载归一化器与预处理数据...")
scaler = joblib.load(SCALER_PATH)
train_norm = np.load(TRAIN_NORM_PATH)   # (1920,10,20,2)
test_norm = np.load(TEST_NORM_PATH)     # (960,10,20,2)

# ------------------------------
# 3. 滑动窗口生成（与训练时一致）
# ------------------------------
def create_sequences(data, hist_steps, pred_steps):
    X, y = [], []
    total_len = data.shape[0]
    for i in range(total_len - hist_steps - pred_steps + 1):
        X.append(data[i:i+hist_steps])
        y.append(data[i+hist_steps+pred_steps-1])
    return np.array(X), np.array(y)

# 重新构建窗口，确保测试集样本与训练时完全相同
full_norm = np.concatenate([train_norm, test_norm], axis=0)
X_all, y_all = create_sequences(full_norm, HIST_STEPS, PRED_STEPS)

# 训练集产生的样本数
train_samples = train_norm.shape[0] - HIST_STEPS - PRED_STEPS + 1
X_test = X_all[train_samples:]
y_test = y_all[train_samples:]
print(f"测试样本数: {X_test.shape[0]}")

# ------------------------------
# 4. 加载模型并预测
# ------------------------------
print("加载模型...")
model = tf.keras.models.load_model(MODEL_PATH)
print("开始预测...")
y_pred_norm = model.predict(X_test, verbose=1)

# ------------------------------
# 5. 反归一化
# ------------------------------
def inverse_transform(data):
    orig_shape = data.shape
    flat = data.reshape(-1, CHANNELS)
    inv_flat = scaler.inverse_transform(flat)
    return inv_flat.reshape(orig_shape)

y_pred = inverse_transform(y_pred_norm)
y_true = inverse_transform(y_test)

# ------------------------------
# 6. 计算指标
# ------------------------------
y_true_flat = y_true.reshape(-1, CHANNELS)
y_pred_flat = y_pred.reshape(-1, CHANNELS)

mae = mean_absolute_error(y_true_flat, y_pred_flat)
rmse = np.sqrt(mean_squared_error(y_true_flat, y_pred_flat))

print("\n" + "=" * 50)
print("测试集结果 (反归一化后)")
print(f"整体 MAE : {mae:.4f}")
print(f"整体 RMSE: {rmse:.4f}")

for i, name in enumerate(["入流量", "出流量"]):
    mae_ch = mean_absolute_error(y_true_flat[:, i], y_pred_flat[:, i])
    rmse_ch = np.sqrt(mean_squared_error(y_true_flat[:, i], y_pred_flat[:, i]))
    print(f"{name} - MAE: {mae_ch:.4f}, RMSE: {rmse_ch:.4f}")

# 保存预测结果（可选）
np.save(os.path.join(RESULT_DIR, "test_predictions.npy"), y_pred)
np.save(os.path.join(RESULT_DIR, "test_ground_truth.npy"), y_true)
print("预测结果已保存至 results/")