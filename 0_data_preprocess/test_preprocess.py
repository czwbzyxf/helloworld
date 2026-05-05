import numpy as np
import matplotlib.pyplot as plt

# 测试数据预处理核心逻辑
x = np.array([1,2,3,4])
x_norm = x / np.linalg.norm(x)  # L2归一化（实验核心）
print("L2归一化结果：", x_norm)

# 测试可视化
plt.plot(x, x_norm)
plt.title("归一化测试")
plt.show()