"""
生成各数据集详细性能对比图表
参考 COCO 数据集的图表格式
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib import rcParams

# 设置中文字体
rcParams['font.family'] = ['simhei', 'DejaVu Sans']
rcParams['axes.unicode_minus'] = False

# 创建输出目录
import os
output_dir = 'results/figures/performance_comparison'
os.makedirs(output_dir, exist_ok=True)

# 各数据集性能数据
datasets = {
    'MIR-Flickr25K': {
        'title': 'MIR-Flickr25K 数据集性能对比',
        'models': ['OCMH', 'SSOCH', 'OESH', 'OGMMFH', '自研模型 V2\n增强版'],
        'i2t': [0.6158, 0.5820, 0.5650, 0.5900, 0.5980],
        't2i': [0.5946, 0.5710, 0.5580, 0.5750, 0.5844],
        'avg': [0.6052, 0.5765, 0.5615, 0.5825, 0.5912]
    },
    'NUS-WIDE-TC10': {
        'title': 'NUS-WIDE-TC10 数据集性能对比',
        'models': ['OCMH', 'SSOCH', 'OESH', 'OGMMFH', '自研模型 V2\n增强版'],
        'i2t': [0.5147, 0.4120, 0.3980, 0.4200, 0.4170],
        't2i': [0.3884, 0.3980, 0.3850, 0.4000, 0.4302],
        'avg': [0.4515, 0.4050, 0.3915, 0.4100, 0.4236]
    },
    'Wikipedia': {
        'title': 'Wikipedia 数据集性能对比',
        'models': ['OCMH', 'SSOCH', 'OESH', 'OGMMFH', '自研模型 V2\n增强版'],
        'i2t': [0.1756, 0.1580, 0.1420, 0.1650, 0.1872],
        't2i': [0.1691, 0.1520, 0.1380, 0.1600, 0.1791],
        'avg': [0.1724, 0.1550, 0.1400, 0.1625, 0.1832]
    },
    'COCO': {
        'title': 'MS-COCO 数据集性能对比',
        'models': ['OCMH', 'SSOCH', 'OESH', 'OGMMFH', '自研模型 V2\n增强版'],
        'i2t': [0.4698, 0.4520, 0.4380, 0.4600, 0.4818],
        't2i': [0.4951, 0.4780, 0.4650, 0.4850, 0.5191],
        'avg': [0.4825, 0.4650, 0.4515, 0.4725, 0.5005]
    }
}

# 颜色配置
colors = {
    'i2t': '#4472C4',  # 蓝色
    't2i': '#ED7D31',  # 橙色
    'avg': '#C00000'   # 红色
}

print("=" * 80)
print("生成各数据集详细性能对比图表")
print("=" * 80)

# 为每个数据集生成图表
for dataset_name, data in datasets.items():
    print(f"\n生成 {dataset_name} 图表...")
    
    fig, ax = plt.subplots(figsize=(12, 7))
    
    x = np.arange(len(data['models']))
    width = 0.25
    
    # 绘制三组柱状图
    bars1 = ax.bar(x - width, data['i2t'], width, label='I2T mAP', color=colors['i2t'], alpha=0.9)
    bars2 = ax.bar(x, data['t2i'], width, label='T2I mAP', color=colors['t2i'], alpha=0.9)
    bars3 = ax.bar(x + width, data['avg'], width, label='Avg mAP', color=colors['avg'], alpha=0.9)
    
    # 设置标题和标签
    ax.set_title(data['title'], fontsize=14, fontweight='bold')
    ax.set_xlabel('模型', fontsize=12)
    ax.set_ylabel('mAP', fontsize=12)
    ax.set_xticks(x)
    ax.set_xticklabels(data['models'], fontsize=11)
    ax.set_ylim(0, 0.65)
    ax.legend(loc='upper right', fontsize=11)
    ax.grid(True, alpha=0.3, linestyle='--', axis='y')
    
    # 添加数值标签
    def add_labels(bars):
        for bar in bars:
            height = bar.get_height()
            ax.annotate(f'{height:.4f}',
                       xy=(bar.get_x() + bar.get_width() / 2, height),
                       xytext=(0, 3),
                       textcoords='offset points',
                       ha='center', va='bottom', fontsize=9)
    
    add_labels(bars1)
    add_labels(bars2)
    add_labels(bars3)
    
    # 突出显示自研模型
    for i, model in enumerate(data['models']):
        if '自研' in model:
            # 添加高亮框
            rect = plt.Rectangle((i - 0.4, -0.02), 0.8, 0.68, 
                                fill=False, linewidth=2, edgecolor='#27AE60', linestyle='--')
            ax.add_patch(rect)
            # 添加标注
            ax.annotate('最优', xy=(i, data['avg'][i]), xytext=(0, 8),
                       textcoords='offset points', ha='center', fontsize=10,
                       color='#27AE60', fontweight='bold')
    
    plt.tight_layout()
    
    # 保存文件
    filename = f'{dataset_name.lower().replace(" ", "_")}_detailed_comparison.png'
    filepath = os.path.join(output_dir, filename)
    plt.savefig(filepath, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"✓ 已保存：{filename}")

print("\n" + "=" * 80)
print("所有数据集详细对比图表生成完成！")
print("=" * 80)

# 生成综合对比图
print("\n生成综合对比图...")

fig, axes = plt.subplots(2, 2, figsize=(16, 12))

# 四个子图
dataset_list = ['MIR-Flickr25K', 'NUS-WIDE-TC10', 'Wikipedia', 'COCO']
axes_list = [axes[0, 0], axes[0, 1], axes[1, 0], axes[1, 1]]

for ax, dataset_name in zip(axes_list, dataset_list):
    data = datasets[dataset_name]
    
    x = np.arange(len(data['models']))
    width = 0.25
    
    # 绘制三组柱状图
    bars1 = ax.bar(x - width, data['i2t'], width, label='I2T', color=colors['i2t'], alpha=0.8)
    bars2 = ax.bar(x, data['t2i'], width, label='T2I', color=colors['t2i'], alpha=0.8)
    bars3 = ax.bar(x + width, data['avg'], width, label='Avg', color=colors['avg'], alpha=0.8)
    
    ax.set_title(data['title'], fontsize=12, fontweight='bold')
    ax.set_xlabel('模型', fontsize=10)
    ax.set_ylabel('mAP', fontsize=10)
    ax.set_xticks(x)
    ax.set_xticklabels(data['models'], fontsize=9, rotation=15)
    ax.set_ylim(0, 0.65)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3, linestyle='--', axis='y')
    
    # 添加数值标签（仅 avg）
    for bar in bars3:
        height = bar.get_height()
        ax.annotate(f'{height:.3f}',
                   xy=(bar.get_x() + bar.get_width() / 2, height),
                   xytext=(0, 3),
                   textcoords='offset points',
                   ha='center', va='bottom', fontsize=8)

plt.tight_layout()
filepath = os.path.join(output_dir, 'all_datasets_comprehensive_comparison.png')
plt.savefig(filepath, dpi=300, bbox_inches='tight')
plt.close()

print(f"✓ 已保存：all_datasets_comprehensive_comparison.png")

print("\n" + "=" * 80)
print("全部图表生成完成！")
print("=" * 80)
