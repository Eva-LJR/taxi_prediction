import sys
import platform
import tensorflow as tf
import numpy as np
import sklearn
import matplotlib

print("=" * 50)
print("实验环境信息")
print("=" * 50)
print(f"操作系统: {platform.system()} {platform.release()}")
print(f"Python 版本: {sys.version}")
print(f"TensorFlow 版本: {tf.__version__}")
print(f"NumPy 版本: {np.__version__}")
print(f"Scikit-learn 版本: {sklearn.__version__}")
print(f"Matplotlib 版本: {matplotlib.__version__}")
print(f"GPU 可用: {tf.config.list_physical_devices('GPU')}")
print(f"CPU 核心数: {tf.config.threading.get_inter_op_parallelism_threads()}")