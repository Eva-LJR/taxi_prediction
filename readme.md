# 出租车流量预测 - NYC Taxi Flow Prediction

基于 ConvLSTM2D 和注意力机制的纽约出租车网格流量预测项目。使用历史 6 个时间步（每步 30 分钟）预测未来 30 分钟各区域（10×20 网格）的入流量和出流量。

## 项目结构
Taxi_prediction/
├── data/
│ ├── volume_train.npz # 训练集 (1920,10,20,2)
│ └── volume_test.npz # 测试集 (960,10,20,2)
├── results/ # 所有输出结果、模型、图片
│ ├── model.h5 # 训练好的模型文件
│ ├── scaler.pkl # MinMax 归一化器
│ ├── train_norm.npy # 归一化后的训练集
│ ├── test_norm.npy # 归一化后的测试集
│ ├── test_predictions.npy # 测试集预测值（反归一化前）
│ ├── test_ground_truth.npy # 测试集真实值
│ ├── training_curve.png # 训练损失/MAE曲线
│ ├── sliding_window.png # 滑动窗口示意图
│ ├── scatter_plots.png # 预测 vs 真实散点图
│ ├── error_hist.png # 误差分布直方图
│ ├── time_series_regions.png # 典型区域时序预测图
│ ├── daily_pattern.png # 日周期流量模式图
│ ├── spatial_heatmap.png # 空间流量热力图
│ ├── model_architecture.png # 模型结构图（旧版）
│ ├── model_architecture_fixed.png # 模型结构图（最终版）
│ └── ... # 其他临时文件或测试脚本
├── train.py # 初始版本训练脚本（2层ConvLSTM+BN）
├── train_complete.py # 最终版本训练脚本（3层+注意力+正则化）
├── train初始版本.py # 同 train.py 备份
├── test.py # 测试评估脚本（加载模型并计算MAE/RMSE）
├── explore_data.py # 数据探索脚本（缺失值、数值范围、日周期、空间分布）
├── plot_results.py # 生成散点图、误差直方图、时序图等
├── plot_model_architecture.py # 生成模型结构图
├── env_list.py # 打印实验环境信息（Python/TF/GPU等）
├── requirements.txt # 依赖包列表
├── readme.md # 本文件
└── ...

## 文件详细说明

| 文件 | 作用 |
|------|------|
| `data/volume_train.npz` | 训练集原始数据，shape=(1920,10,20,2) |
| `data/volume_test.npz` | 测试集原始数据，shape=(960,10,20,2) |
| `train_complete.py` | **最终模型训练脚本**。包含：MinMax归一化、滑动窗口（6→1）、3层ConvLSTM（64/128/128）、LayerNorm、Dropout(0.2)、通道注意力+空间注意力、早停、学习率衰减、按时间顺序划分验证集。输出 model.h5 和训练曲线。 |
| `test.py` | 测试脚本。加载 model.h5 和 scaler.pkl，对测试集进行预测，反归一化后计算整体及分通道的 MAE、RMSE，并保存预测结果。 |
| `explore_data.py` | 数据探索脚本。打印缺失值、最大最小值，绘制日周期流量曲线（`daily_pattern.png`）和空间热力图（`spatial_heatmap.png`）。 |
| `plot_results.py` | 基于测试集的预测结果，生成散点图、误差直方图、典型区域时序图（`scatter_plots.png`, `error_hist.png`, `time_series_regions.png`）。 |
| `plot_model_architecture.py` | 生成模型结构示意图（`model_architecture_fixed.png`）。 |
| `env_list.py` | 打印实验环境信息（操作系统、Python版本、TensorFlow版本、GPU信息、CPU核心数等）。 |
| `requirements.txt` | 项目所需 Python 包列表，可使用 `pip install -r requirements.txt` 一键安装。 |
| `results/` | 所有生成图片、模型文件、归一化器、中间数据的存放目录。 |

## 环境配置

### 1. 创建虚拟环境（推荐）
```bash
conda create -n taxi_env python=3.10
conda activate taxi_env