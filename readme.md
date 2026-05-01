# 出租车流量预测 - 课程大作业（题目二）

## 任务简介
基于纽约市出租车历史流量数据，预测未来各区域的出入流量。使用 ConvLSTM 模型捕捉时空依赖关系，以历史 6 个时间步（3 小时）预测未来 1 个时间步（30 分钟）的 10×20 网格出入流量。

## 环境配置
- Python 3.8+
-

### 安装依赖
```bash
pip install numpy pandas scikit-learn tensorflow matplotlib