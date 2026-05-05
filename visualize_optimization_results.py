import numpy as np
import matplotlib.pyplot as plt
import os

# 确保中文显示正常
plt.rcParams['font.sans-serif'] = ['SimHei']  # 用来正常显示中文标签
plt.rcParams['axes.unicode_minus'] = False  # 用来正常显示负号

ROOT_PATH = "D:/OCMH_Semi_Supervise"

# 实验结果数据
results = {
    "OCMH": {
        "i2t": 0.1521,
        "t2i": 0.1521,
        "avg": 0.1521,
        "time": 0.24,
        "update_time": 0.63,
        "memory": 5.45
    },
    "OGNMFH": {
        "i2t": 0.1521,
        "t2i": 0.1521,
        "avg": 0.1521,
        "time": 0.12,
        "update_time": 1.95,
        "memory": 3.23
    },
    "Proposed": {
        "i2t": 0.1274,
        "t2i": 0.1981,
        "avg": 0.1628,
        "time": 2.42,
        "update_time": 3.87,
        "memory": 61.02
    }
}

# 优化前后对比数据
optimization_data = {
    "before": {
        "avg_map": 0.1837,
        "update_time": 26.71,
        "memory": 62.59
    },
    "after": {
        "avg_map": 0.1628,
        "update_time": 3.87,
        "memory": 61.02
    }
}

# 创建结果目录
os.makedirs(os.path.join(ROOT_PATH, "results", "figures", "optimization"), exist_ok=True)

def plot_performance_comparison():
    """绘制性能对比图"""
    models = list(results.keys())
    i2t_maps = [results[model]["i2t"] for model in models]
    t2i_maps = [results[model]["t2i"] for model in models]
    avg_maps = [results[model]["avg"] for model in models]
    
    x = np.arange(len(models))
    width = 0.25
    
    plt.figure(figsize=(10, 6))
    plt.bar(x - width, i2t_maps, width, label='I2T mAP@50', color='skyblue')
    plt.bar(x, t2i_maps, width, label='T2I mAP@50', color='lightgreen')
    plt.bar(x + width, avg_maps, width, label='平均mAP', color='salmon')
    
    plt.xlabel('模型')
    plt.ylabel('mAP@50')
    plt.title('各模型性能对比')
    plt.xticks(x, models)
    plt.legend()
    plt.grid(axis='y', alpha=0.3)
    
    # 添加数值标签
    for i, (i2t, t2i, avg) in enumerate(zip(i2t_maps, t2i_maps, avg_maps)):
        plt.text(i - width, i2t + 0.005, f'{i2t:.4f}', ha='center')
        plt.text(i, t2i + 0.005, f'{t2i:.4f}', ha='center')
        plt.text(i + width, avg + 0.005, f'{avg:.4f}', ha='center')
    
    plt.tight_layout()
    plt.savefig(os.path.join(ROOT_PATH, "results", "figures", "optimization", "performance_comparison.png"))
    plt.close()

def plot_efficiency_comparison():
    """绘制效率对比图"""
    models = list(results.keys())
    update_times = [results[model]["update_time"] for model in models]
    memory_usages = [results[model]["memory"] for model in models]
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    
    # 更新时间对比
    ax1.bar(models, update_times, color='orange')
    ax1.set_title('平均更新时间 (毫秒)')
    ax1.set_ylabel('时间 (ms)')
    ax1.grid(axis='y', alpha=0.3)
    
    # 内存占用对比
    ax2.bar(models, memory_usages, color='purple')
    ax2.set_title('峰值内存占用 (MB)')
    ax2.set_ylabel('内存 (MB)')
    ax2.grid(axis='y', alpha=0.3)
    
    # 添加数值标签
    for i, time in enumerate(update_times):
        ax1.text(i, time + 0.1, f'{time:.2f}', ha='center')
    
    for i, memory in enumerate(memory_usages):
        ax2.text(i, memory + 1, f'{memory:.2f}', ha='center')
    
    plt.tight_layout()
    plt.savefig(os.path.join(ROOT_PATH, "results", "figures", "optimization", "efficiency_comparison.png"))
    plt.close()

def plot_optimization_effect():
    """绘制优化效果对比图"""
    metrics = ['平均mAP', '平均更新时间 (ms)', '峰值内存 (MB)']
    before_values = [optimization_data["before"]["avg_map"], 
                    optimization_data["before"]["update_time"], 
                    optimization_data["before"]["memory"]]
    after_values = [optimization_data["after"]["avg_map"], 
                   optimization_data["after"]["update_time"], 
                   optimization_data["after"]["memory"]]
    
    x = np.arange(len(metrics))
    width = 0.35
    
    plt.figure(figsize=(12, 6))
    plt.bar(x - width/2, before_values, width, label='优化前', color='lightcoral')
    plt.bar(x + width/2, after_values, width, label='优化后', color='lightgreen')
    
    plt.xlabel('指标')
    plt.ylabel('数值')
    plt.title('模型优化效果对比')
    plt.xticks(x, metrics)
    plt.legend()
    plt.grid(axis='y', alpha=0.3)
    
    # 添加数值标签
    for i, (before, after) in enumerate(zip(before_values, after_values)):
        plt.text(i - width/2, before + 0.005, f'{before:.4f}', ha='center')
        plt.text(i + width/2, after + 0.005, f'{after:.4f}', ha='center')
    
    plt.tight_layout()
    plt.savefig(os.path.join(ROOT_PATH, "results", "figures", "optimization", "optimization_effect.png"))
    plt.close()

def plot_improvement_percentage():
    """绘制性能提升百分比图"""
    # 计算提升百分比
    base_model = "OCMH"
    base_avg = results[base_model]["avg"]
    
    improvements = {}
    for model in results:
        improvements[model] = (results[model]["avg"] - base_avg) / base_avg * 100
    
    models = list(improvements.keys())
    improvement_values = list(improvements.values())
    
    plt.figure(figsize=(10, 6))
    bars = plt.bar(models, improvement_values, color=['gray', 'gray', 'green'])
    
    # 为Proposed模型设置不同颜色
    bars[-1].set_color('green')
    
    plt.axhline(y=0, color='black', linestyle='--', linewidth=0.5)
    plt.xlabel('模型')
    plt.ylabel('性能提升百分比 (%)')
    plt.title(f'相对于{base_model}的性能提升')
    plt.grid(axis='y', alpha=0.3)
    
    # 添加数值标签
    for i, value in enumerate(improvement_values):
        plt.text(i, value + (0.5 if value >= 0 else -1.5), f'{value:.1f}%', ha='center')
    
    plt.tight_layout()
    plt.savefig(os.path.join(ROOT_PATH, "results", "figures", "optimization", "improvement_percentage.png"))
    plt.close()

def plot_retrieval_direction_comparison():
    """绘制检索方向对比图"""
    models = list(results.keys())
    i2t_maps = [results[model]["i2t"] for model in models]
    t2i_maps = [results[model]["t2i"] for model in models]
    
    plt.figure(figsize=(10, 6))
    
    for i, model in enumerate(models):
        plt.scatter(i2t_maps[i], t2i_maps[i], label=model, s=100)
        # 添加标签
        plt.text(i2t_maps[i] + 0.002, t2i_maps[i] + 0.002, model, ha='left', va='bottom')
    
    # 添加对角线
    plt.plot([0, 0.3], [0, 0.3], 'k--', alpha=0.3)
    
    plt.xlabel('I2T mAP@50')
    plt.ylabel('T2I mAP@50')
    plt.title('检索方向性能对比')
    plt.xlim(0.1, 0.22)
    plt.ylim(0.1, 0.22)
    plt.grid(alpha=0.3)
    plt.legend()
    
    plt.tight_layout()
    plt.savefig(os.path.join(ROOT_PATH, "results", "figures", "optimization", "retrieval_direction_comparison.png"))
    plt.close()

def main():
    """主函数"""
    print("生成可视化图表...")
    
    plot_performance_comparison()
    print("✓ 性能对比图生成完成")
    
    plot_efficiency_comparison()
    print("✓ 效率对比图生成完成")
    
    plot_optimization_effect()
    print("✓ 优化效果对比图生成完成")
    
    plot_improvement_percentage()
    print("✓ 性能提升百分比图生成完成")
    
    plot_retrieval_direction_comparison()
    print("✓ 检索方向对比图生成完成")
    
    print("\n所有图表生成完成！")
    print(f"图表保存路径: {os.path.join(ROOT_PATH, 'results', 'figures', 'optimization')}")

if __name__ == "__main__":
    main()
