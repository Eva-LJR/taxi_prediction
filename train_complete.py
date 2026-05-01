"""
出租车流量预测 —— 题目二完整代码
数据集: 纽约出租车流量网格数据 (2015.01.01 - 2015.03.01)
任务: 用过去6个时间步(3小时)预测未来一个时间步(30分钟)的出入流量
"""

import os
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import ConvLSTM2D, BatchNormalization, Conv2D
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
import warnings
warnings.filterwarnings('ignore')

# ------------------------------
# 1. 配置参数
# ------------------------------
DATA_DIR = "data"
TRAIN_PATH = os.path.join(DATA_DIR, "volume_train.npz")
TEST_PATH = os.path.join(DATA_DIR, "volume_test.npz")
RESULT_DIR = "results"
os.makedirs(RESULT_DIR, exist_ok=True)

HIST_STEPS = 6          # 历史时间步
PRED_STEPS = 1          # 预测步长
HEIGHT = 10
WIDTH = 20
CHANNELS = 2            # 入流量 + 出流量
BATCH_SIZE = 32
EPOCHS = 100
LEARNING_RATE = 1e-3
VAL_SPLIT = 0.1         # 训练集中划分出一部分作为验证

# ------------------------------
# 2. 数据加载与归一化
# ------------------------------
print("=" * 50)
print("加载数据...")
train_data = np.load(TRAIN_PATH)["volume"]   # (1920, 10, 20, 2)
test_data = np.load(TEST_PATH)["volume"]     # (960, 10, 20, 2)  20天

print(f"训练集形状: {train_data.shape}")    # (1920, 10, 20, 2)
print(f"测试集形状: {test_data.shape}")      # (960, 10, 20, 2)

# 归一化：分别对两个通道拟合 scaler
# 将数据展平为 (时间步*10*20, 2) 用于全局归一化
scaler = MinMaxScaler()
train_flat = train_data.reshape(-1, CHANNELS)   # (1920*200, 2)
scaler.fit(train_flat)

# 归一化训练集
train_norm = scaler.transform(train_flat).reshape(train_data.shape)
# 归一化测试集（注意测试集未知量，仅使用训练集统计量）
test_flat = test_data.reshape(-1, CHANNELS)
test_norm = scaler.transform(test_flat).reshape(test_data.shape)

# ------------------------------
# 3. 构建滑动窗口
#   测试集需要前6个历史值，因此拼接训练集末尾和测试集，然后统一滑动
# ------------------------------
def create_sequences(data, hist_steps, pred_steps):
    """
    从时序数据中生成滑动窗口样本。
    data: (时间步, H, W, C)
    返回 X: (样本数, hist_steps, H, W, C)
         y: (样本数, H, W, C)
    """
    X, y = [], []
    total_len = data.shape[0]
    for i in range(total_len - hist_steps - pred_steps + 1):
        X.append(data[i:i+hist_steps])
        y.append(data[i+hist_steps+pred_steps-1])   # 预测的未来一个时间步
    return np.array(X), np.array(y)

# 将训练集和测试集沿时间轴拼接，以便为测试集生成包含历史窗口的样本
full_norm = np.concatenate([train_norm, test_norm], axis=0)   # (2880, 10, 20, 2)
print(f"拼接后数据形状: {full_norm.shape}")

X_all, y_all = create_sequences(full_norm, HIST_STEPS, PRED_STEPS)
print(f"总样本数: {X_all.shape[0]}")

# 划分训练/验证/测试
# 训练集时间步1920，所以其可生成的样本数 = 1920 - HIST_STEPS - PRED_STEPS + 1 = 1914
train_samples = train_data.shape[0] - HIST_STEPS - PRED_STEPS + 1
print(f"训练集窗口样本数: {train_samples}")

# 验证集从训练样本中划分
np.random.seed(42)
indices = np.arange(train_samples)
np.random.shuffle(indices)
val_size = int(train_samples * VAL_SPLIT)
val_indices = indices[:val_size]
train_indices = indices[val_size:]

X_train, y_train = X_all[train_indices], y_all[train_indices]
X_val, y_val = X_all[val_indices], y_all[val_indices]

# 测试样本：剩余的部分（属于原测试集时间范围的样本）
X_test = X_all[train_samples:]
y_test = y_all[train_samples:]

print(f"训练样本: {X_train.shape[0]}, 验证样本: {X_val.shape[0]}, 测试样本: {X_test.shape[0]}")

# ------------------------------
# 4. 模型构建 (ConvLSTM)
# ------------------------------
def build_model():
    model = Sequential([
        ConvLSTM2D(
            filters=64, kernel_size=(3, 3), padding='same',
            return_sequences=True, input_shape=(HIST_STEPS, HEIGHT, WIDTH, CHANNELS)
        ),
        BatchNormalization(),
        ConvLSTM2D(
            filters=64, kernel_size=(3, 3), padding='same',
            return_sequences=False
        ),
        BatchNormalization(),
        Conv2D(
            filters=CHANNELS, kernel_size=(3, 3),
            activation='linear', padding='same'
        )
    ])
    return model

model = build_model()
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE),
    loss='mse',
    metrics=['mae']
)
model.summary()

# ------------------------------
# 5. 回调函数与训练
# ------------------------------
early_stop = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)
reduce_lr = ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=5, min_lr=1e-6)

history = model.fit(
    X_train, y_train,
    batch_size=BATCH_SIZE,
    epochs=EPOCHS,
    validation_data=(X_val, y_val),
    callbacks=[early_stop, reduce_lr],
    shuffle=True,
    verbose=1
)

# 保存模型
model_path = os.path.join(RESULT_DIR, "model.h5")
model.save(model_path)
print(f"模型已保存至 {model_path}")

# ------------------------------
# 6. 测试与评估
# ------------------------------
y_pred_norm = model.predict(X_test, verbose=1)   # (测试样本数, 10, 20, 2)

# 反归一化：将预测值和真实值展平为 (N, 2) 后逆变换
def inverse_transform(data):
    """ data shape: (samples, 10, 20, 2) """
    orig_shape = data.shape
    flat = data.reshape(-1, CHANNELS)
    inv_flat = scaler.inverse_transform(flat)
    return inv_flat.reshape(orig_shape)

y_pred = inverse_transform(y_pred_norm)
y_true = inverse_transform(y_test)

# 计算指标 (展平计算整体 MAE 和 RMSE)
y_true_flat = y_true.reshape(-1, CHANNELS)
y_pred_flat = y_pred.reshape(-1, CHANNELS)

mae = mean_absolute_error(y_true_flat, y_pred_flat)
rmse = np.sqrt(mean_squared_error(y_true_flat, y_pred_flat))

print("\n" + "=" * 50)
print("测试集结果 (反归一化后)")
print(f"MAE : {mae:.4f}")
print(f"RMSE: {rmse:.4f}")

# 分别计算入流量与出流量的指标
for i, name in enumerate(["入流量", "出流量"]):
    mae_ch = mean_absolute_error(y_true_flat[:, i], y_pred_flat[:, i])
    rmse_ch = np.sqrt(mean_squared_error(y_true_flat[:, i], y_pred_flat[:, i]))
    print(f"{name} - MAE: {mae_ch:.4f}, RMSE: {rmse_ch:.4f}")

# 保存预测结果
np.save(os.path.join(RESULT_DIR, "predictions.npy"), y_pred)
np.save(os.path.join(RESULT_DIR, "ground_truth.npy"), y_true)
print(f"预测结果已保存至 {RESULT_DIR}/")

# ------------------------------
# 7. 训练曲线绘制（可选）
# ------------------------------
import matplotlib.pyplot as plt

plt.figure(figsize=(12, 4))
plt.subplot(1, 2, 1)
plt.plot(history.history['loss'], label='Train Loss')
plt.plot(history.history['val_loss'], label='Val Loss')
plt.title('Loss (MSE)')
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(history.history['mae'], label='Train MAE')
plt.plot(history.history['val_mae'], label='Val MAE')
plt.title('MAE')
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(RESULT_DIR, "training_curve.png"))
plt.show()