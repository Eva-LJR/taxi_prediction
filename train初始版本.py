"""
出租车流量预测 - 训练脚本
功能：加载数据、归一化、滑动窗口、训练ConvLSTM模型，保存模型与归一化器。
"""

import os
import numpy as np
from sklearn.preprocessing import MinMaxScaler
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import ConvLSTM2D, BatchNormalization, Conv2D
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
import joblib  # 用于保存归一化器
import warnings
warnings.filterwarnings('ignore')

# ------------------------------
# 1. 配置参数
# ------------------------------
DATA_DIR = "data"
TRAIN_PATH = os.path.join(DATA_DIR, "volume_train.npz")
TEST_PATH = os.path.join(DATA_DIR, "volume_test.npz")  # 仅用于拼接生成测试窗口
RESULT_DIR = "results"
os.makedirs(RESULT_DIR, exist_ok=True)

HIST_STEPS = 6
PRED_STEPS = 1
HEIGHT = 10
WIDTH = 20
CHANNELS = 2
BATCH_SIZE = 32
EPOCHS = 100
LEARNING_RATE = 1e-3
VAL_SPLIT = 0.1            # 从训练集划出验证集的比例
SEED = 42

# ------------------------------
# 2. 加载数据并归一化
# ------------------------------
print("=" * 50)
print("加载数据...")
train_data = np.load(TRAIN_PATH)["volume"]   # (1920, 10, 20, 2)
test_data = np.load(TEST_PATH)["volume"]     # (960, 10, 20, 2)
print(f"训练集形状: {train_data.shape}")
print(f"测试集形状: {test_data.shape}")

# 归一化
scaler = MinMaxScaler()
train_flat = train_data.reshape(-1, CHANNELS)
scaler.fit(train_flat)

train_norm = scaler.transform(train_flat).reshape(train_data.shape)
test_norm = scaler.transform(test_data.reshape(-1, CHANNELS)).reshape(test_data.shape)

# 保存归一化器（测试时需用）
joblib.dump(scaler, os.path.join(RESULT_DIR, "scaler.pkl"))
print("归一化器已保存。")

# ------------------------------
# 3. 滑动窗口生成函数
# ------------------------------
def create_sequences(data, hist_steps, pred_steps):
    X, y = [], []
    total_len = data.shape[0]
    for i in range(total_len - hist_steps - pred_steps + 1):
        X.append(data[i:i+hist_steps])
        y.append(data[i+hist_steps+pred_steps-1])
    return np.array(X), np.array(y)

# 拼接训练集和测试集以构建统一的滑动窗口
full_norm = np.concatenate([train_norm, test_norm], axis=0)
X_all, y_all = create_sequences(full_norm, HIST_STEPS, PRED_STEPS)

# 训练集所能产生的样本数
train_samples = train_data.shape[0] - HIST_STEPS - PRED_STEPS + 1
print(f"训练集窗口样本数: {train_samples}")

# 划分训练集和验证集（仅从训练集中划分）
np.random.seed(SEED)
indices = np.arange(train_samples)
np.random.shuffle(indices)
val_size = int(train_samples * VAL_SPLIT)
val_indices = indices[:val_size]
train_indices = indices[val_size:]

X_train, y_train = X_all[train_indices], y_all[train_indices]
X_val, y_val = X_all[val_indices], y_all[val_indices]

# 测试集部分留待 test.py 使用，这里只保存拼接后数据或直接保留原始 test_norm
# 为便于测试脚本直接使用，此处不划分测试集，而是保存归一化后的完整数据供 test.py 重构
np.save(os.path.join(RESULT_DIR, "train_norm.npy"), train_norm)
np.save(os.path.join(RESULT_DIR, "test_norm.npy"), test_norm)
print(f"训练样本: {X_train.shape[0]}, 验证样本: {X_val.shape[0]}")

# ------------------------------
# 4. 模型构建
# ------------------------------
def build_model():
    model = Sequential([
        ConvLSTM2D(filters=64, kernel_size=(3,3), padding='same',
                   return_sequences=True, input_shape=(HIST_STEPS, HEIGHT, WIDTH, CHANNELS)),
        BatchNormalization(),
        ConvLSTM2D(filters=64, kernel_size=(3,3), padding='same', return_sequences=False),
        BatchNormalization(),
        Conv2D(filters=CHANNELS, kernel_size=(3,3), activation='linear', padding='same')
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
# 5. 训练与保存
# ------------------------------
early_stop = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)
reduce_lr = ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=5, min_lr=1e-6)

history = model.fit(
    X_train, y_train,
    batch_size=BATCH_SIZE,
    epochs=EPOCHS,
    validation_data=(X_val, y_val),
    callbacks=[early_stop, reduce_lr],
    shuffle=False,
    verbose=1
)

# 保存模型
model.save(os.path.join(RESULT_DIR, "model.h5"))
print("模型已保存至 results/model.h5")

# 保存训练历史（可选）
import matplotlib.pyplot as plt
plt.figure(figsize=(12,4))
plt.subplot(1,2,1)
plt.plot(history.history['loss'], label='Train Loss')
plt.plot(history.history['val_loss'], label='Val Loss')
plt.title('Loss (MSE)')
plt.legend()
plt.subplot(1,2,2)
plt.plot(history.history['mae'], label='Train MAE')
plt.plot(history.history['val_mae'], label='Val MAE')
plt.title('MAE')
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(RESULT_DIR, "training_curve.png"))
plt.close()
print("训练曲线已保存。")