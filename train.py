"""
出租车流量预测 - 训练脚本（改进版）
改进点：
1. 验证集按时间顺序划分（训练集最后10%窗口）
2. 加深ConvLSTM至3层，使用LayerNorm与Dropout
3. 加入时空注意力机制（通道注意力+空间注意力）
4. 降低初始学习率，增强正则化
"""
from tensorflow.keras.models import Model  # 新增导入
from tensorflow.keras.layers import Input  # 如果尚未导入则添加
import os
import numpy as np
from sklearn.preprocessing import MinMaxScaler
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (ConvLSTM2D, LayerNormalization, Conv2D,
                                     Dropout, GlobalAveragePooling2D, Reshape,
                                     Dense, Multiply, Add, Lambda, MaxPooling2D,
                                     AveragePooling2D, Concatenate)
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras import regularizers
import joblib
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

# ------------------------------
# 1. 配置参数
# ------------------------------
DATA_DIR = "data"
TRAIN_PATH = os.path.join(DATA_DIR, "volume_train.npz")
TEST_PATH  = os.path.join(DATA_DIR, "volume_test.npz")   # 仅用于保存归一化后的测试数据
RESULT_DIR = "results"
os.makedirs(RESULT_DIR, exist_ok=True)

HIST_STEPS   = 6
PRED_STEPS   = 1
HEIGHT       = 10
WIDTH        = 20
CHANNELS     = 2
BATCH_SIZE   = 32
EPOCHS       = 100
LEARNING_RATE = 1e-4            # 降低初始学习率
VAL_SPLIT    = 0.1              # 取训练集最后10%窗口作为验证集
SEED         = 42

# ------------------------------
# 2. 注意力模块定义
# ------------------------------
def channel_attention(input_tensor, ratio=8, l2_reg=5e-5):
    """通道注意力（SE block）"""
    filters = input_tensor.shape[-1]
    # 全局平均池化
    avg_pool = GlobalAveragePooling2D()(input_tensor)
    # 全连接压缩+扩展
    dense1 = Dense(filters // ratio, activation='relu',
                   kernel_regularizer=regularizers.l2(l2_reg))(avg_pool)
    dense2 = Dense(filters, activation='sigmoid',
                   kernel_regularizer=regularizers.l2(l2_reg))(dense1)
    # 加权
    return Multiply()([input_tensor, Reshape((1, 1, filters))(dense2)])

def spatial_attention(input_tensor, l2_reg=1e-5):
    """空间注意力"""
    # 沿通道做平均和最大池化
    avg_pool = Lambda(lambda x: tf.reduce_mean(x, axis=-1, keepdims=True))(input_tensor)
    max_pool = Lambda(lambda x: tf.reduce_max(x, axis=-1, keepdims=True))(input_tensor)
    concat = Concatenate(axis=-1)([avg_pool, max_pool])   # (H, W, 2)
    # 7x7 卷积 + sigmoid
    attention_map = Conv2D(1, kernel_size=7, padding='same',
                           activation='sigmoid',
                           kernel_regularizer=regularizers.l2(l2_reg))(concat)
    return Multiply()([input_tensor, attention_map])

def spatiotemporal_attention_block(input_tensor):
    """
    先通道注意力，再空间注意力
    """
    x = channel_attention(input_tensor)
    x = spatial_attention(x)
    return x

# ------------------------------
# 3. 加载数据并归一化
# ------------------------------
print("=" * 50)
print("加载数据...")
train_data = np.load(TRAIN_PATH)["volume"]   # (1920, 10, 20, 2)
test_data  = np.load(TEST_PATH)["volume"]    # (960, 10, 20, 2)
print(f"训练集形状: {train_data.shape}")
print(f"测试集形状: {test_data.shape}")

# 归一化（仅用训练集拟合）
scaler = MinMaxScaler()
train_flat = train_data.reshape(-1, CHANNELS)
scaler.fit(train_flat)

train_norm = scaler.transform(train_flat).reshape(train_data.shape)
test_norm  = scaler.transform(test_data.reshape(-1, CHANNELS)).reshape(test_data.shape)

# 保存归一化器与归一化数据
joblib.dump(scaler, os.path.join(RESULT_DIR, "scaler.pkl"))
np.save(os.path.join(RESULT_DIR, "train_norm.npy"), train_norm)
np.save(os.path.join(RESULT_DIR, "test_norm.npy"), test_norm)
print("归一化器及数据已保存。")

# ------------------------------
# 4. 滑动窗口生成（仅针对训练集）
# ------------------------------
def create_sequences(data, hist_steps, pred_steps):
    X, y = [], []
    total_len = data.shape[0]
    for i in range(total_len - hist_steps - pred_steps + 1):
        X.append(data[i : i + hist_steps])
        y.append(data[i + hist_steps + pred_steps - 1])
    return np.array(X), np.array(y)

# 仅使用训练集生成所有窗口样本
X_train_full, y_train_full = create_sequences(train_norm, HIST_STEPS, PRED_STEPS)
total_windows = X_train_full.shape[0]
print(f"训练集总窗口样本数: {total_windows}")

# 按时间顺序划分训练集和验证集（最后10%作为验证）
val_size = int(total_windows * VAL_SPLIT)
train_idx = total_windows - val_size
X_train, y_train = X_train_full[:train_idx], y_train_full[:train_idx]
X_val, y_val     = X_train_full[train_idx:], y_train_full[train_idx:]
print(f"训练样本: {X_train.shape[0]}, 验证样本: {X_val.shape[0]} (时间顺序)")

# ------------------------------
# 5. 模型构建
# ------------------------------
def build_model():
    inputs = Input(shape=(HIST_STEPS, HEIGHT, WIDTH, CHANNELS))

    # 第1层 ConvLSTM
    x = ConvLSTM2D(filters=64, kernel_size=(3, 3), padding='same',
                   return_sequences=True)(inputs)
    x = LayerNormalization()(x)
    x = Dropout(0.3)(x)

    # 第2层 ConvLSTM
    x = ConvLSTM2D(filters=128, kernel_size=(3, 3), padding='same',
                   return_sequences=True)(x)
    x = LayerNormalization()(x)
    x = Dropout(0.3)(x)

    # 第3层 ConvLSTM（不返回序列）
    x = ConvLSTM2D(filters=128, kernel_size=(3, 3), padding='same',
                   return_sequences=False)(x)
    x = LayerNormalization()(x)

    # 时空注意力模块（直接作为函数调用）
    x = spatiotemporal_attention_block(x)

    # 输出层
    outputs = Conv2D(filters=CHANNELS, kernel_size=(3, 3),
                     activation='linear', padding='same',
                     kernel_regularizer=regularizers.l2(5e-5))(x)

    model = Model(inputs=inputs, outputs=outputs)
    return model

model = build_model()
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE),
    loss='mse',        # 亦可更换为 'mae' 或 huber
    metrics=['mae']
)
model.summary()

# ------------------------------
# 6. 训练与保存
# ------------------------------
early_stop = EarlyStopping(monitor='val_loss', patience=15,
                           restore_best_weights=True)
reduce_lr  = ReduceLROnPlateau(monitor='val_loss', factor=0.5,
                               patience=20, min_lr=1e-6)

history = model.fit(
    X_train, y_train,
    batch_size=BATCH_SIZE,
    epochs=EPOCHS,
    validation_data=(X_val, y_val),
    callbacks=[early_stop, reduce_lr],
    shuffle=True,           # 窗口间打乱是安全的
    verbose=1
)

# 保存模型
model.save(os.path.join(RESULT_DIR, "model.h5"))
print("模型已保存至 results/model.h5")

# 绘制训练曲线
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
plt.close()
print("训练曲线已保存。")