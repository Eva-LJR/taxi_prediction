import numpy as np
import matplotlib.pyplot as plt

train = np.load("data/volume_train.npz")["volume"]
test = np.load("data/volume_test.npz")["volume"]

# 1. 缺失值检查
print("训练集缺失值数量:", np.isnan(train).sum())
print("测试集缺失值数量:", np.isnan(test).sum())

# 2. 数值范围
print("训练集 - 最小值:", train.min(), "最大值:", train.max())
print("测试集 - 最小值:", test.min(), "最大值:", test.max())

# 3. 按时间统计（展示早晚高峰）
# 将时间片（0-47）对应的流量平均，画出日周期图
time_steps_per_day = 48
train_days = train.shape[0] // time_steps_per_day
# 只取前40天完整天
train_daily = train[:train_days*time_steps_per_day].reshape(train_days, time_steps_per_day, 10, 20, 2)
# 按时间步平均所有天、所有区域、入流量
hourly_inflow = train_daily[:, :, :, :, 0].mean(axis=(0,2,3))
hourly_outflow = train_daily[:, :, :, :, 1].mean(axis=(0,2,3))

plt.figure(figsize=(12,4))
plt.plot(hourly_inflow, label='Average Inflow')
plt.plot(hourly_outflow, label='Average Outflow')
plt.xlabel('Time step (30 min)')
plt.ylabel('Average flow')
plt.title('Daily Pattern (40 days average)')
plt.legend()
plt.savefig('results/daily_pattern.png')
plt.close()

# 4. 空间分布（某个高峰时刻的平均入流量热力图）
peak_step = 38  # 假设18:00左右为晚高峰
peak_inflow = train_daily[:, peak_step, :, :, 0].mean(axis=0)
plt.figure(figsize=(10,5))
plt.imshow(peak_inflow, cmap='hot', interpolation='nearest')
plt.colorbar(label='Avg inflow')
plt.title('Spatial distribution of inflow at evening peak')
plt.savefig('results/spatial_heatmap.png')
plt.close()

print("探索完成，图表已保存至 results/")