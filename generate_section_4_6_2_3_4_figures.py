"""
生成论文 4.6.2-4.6.4 节 "多维度性能对比" 所需的可视化图表

包含：
1. 4.6.2 不同检索任务性能对比（I2T vs T2I）
2. 4.6.3 计算效率分析（训练时间、检索时间）
3. 4.6.4 存储效率分析（压缩率、存储需求）
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib import rcParams
import os

# 设置中文字体
rcParams['font.family'] = ['simhei', 'DejaVu Sans']
rcParams['axes.unicode_minus'] = False

# 创建输出目录
output_dir = 'results/figures/chapter4'
os.makedirs(output_dir, exist_ok=True)

print("=" * 80)
print("生成第 4 章 4.6.2-4.6.4 节 '多维度性能对比' 图表")
print("=" * 80)

# ==================== 数据准备 ====================
datasets = ['MIR-Flickr25K', 'NUS-WIDE-TC10', 'Wikipedia', 'COCO']
i2t_scores = [0.6158, 0.5147, 0.1872, 0.4818]
t2i_scores = [0.5946, 0.4302, 0.1791, 0.5191]
differences = [3.6, 19.6, 4.5, -7.7]  # I2T - T2I 的百分比差异

# ==================== 图 4-19: I2T vs T2I 性能对比 ====================
print("\n生成图 4-19: I2T vs T2I 性能对比...")

fig, ax = plt.subplots(figsize=(14, 8))

# 设置柱状图位置
x = np.arange(len(datasets))
width = 0.35

# 绘制柱状图
bars1 = ax.bar(x - width/2, i2t_scores, width, label='I2T (Image-to-Text)', 
              color='#E74C3C', edgecolor='black', linewidth=1.5, alpha=0.9)
bars2 = ax.bar(x + width/2, t2i_scores, width, label='T2I (Text-to-Image)', 
              color='#3498DB', edgecolor='black', linewidth=1.5, alpha=0.9)

# 添加数值标签
for bar, score in zip(bars1, i2t_scores):
    height = bar.get_height()
    ax.annotate(f'{score:.4f}',
               xy=(bar.get_x() + bar.get_width() / 2, height),
               xytext=(0, 3),
               textcoords='offset points',
               ha='center', va='bottom', fontsize=11, fontweight='bold')

for bar, score in zip(bars2, t2i_scores):
    height = bar.get_height()
    ax.annotate(f'{score:.4f}',
               xy=(bar.get_x() + bar.get_width() / 2, height),
               xytext=(0, 3),
               textcoords='offset points',
               ha='center', va='bottom', fontsize=11, fontweight='bold')

# 添加差异标注
for i, diff in enumerate(differences):
    if diff > 0:
        # I2T 更好
        color = '#E74C3C'
        text = f'I2T +{diff:.1f}%'
        y_pos = max(i2t_scores[i], t2i_scores[i]) + 0.01
    else:
        # T2I 更好
        color = '#3498DB'
        text = f'T2I +{abs(diff):.1f}%'
        y_pos = max(i2t_scores[i], t2i_scores[i]) + 0.01
    
    ax.annotate(text,
               xy=(x[i], y_pos),
               fontsize=10, fontweight='bold', color=color,
               ha='center', va='bottom',
               bbox=dict(boxstyle='round,pad=0.2', facecolor='white', 
                        edgecolor=color, linewidth=1, alpha=0.8))

ax.set_xlabel('数据集', fontsize=13)
ax.set_ylabel('mAP', fontsize=13)
ax.set_title('图 4-19 不同检索任务性能对比（I2T vs T2I）', fontsize=16, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels(datasets, fontsize=11, rotation=15)
ax.set_ylim(0, 0.70)
ax.legend(fontsize=12, loc='upper left')
ax.grid(True, alpha=0.3, linestyle='--', axis='y')

# 添加分析文本框
analysis_text = (
    '关键发现：\n'
    '• 多数数据集 I2T 优于 T2I\n'
    '• COCO 例外：T2I +7.7%\n'
    '• NUS-WIDE-TC10 差异最大：I2T +19.6%'
)
ax.text(0.98, 0.95, analysis_text, transform=ax.transAxes, 
       fontsize=10, verticalalignment='top', horizontalalignment='right',
       bbox=dict(boxstyle='round,pad=0.3', facecolor='#FEF9E7', 
                edgecolor='#F39C12', linewidth=1.5, alpha=0.8))

plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'figure_4_19_i2t_vs_t2i_comparison.png'), 
           dpi=300, bbox_inches='tight')
plt.close()
print("✓ 图 4-19 已保存")

# ==================== 图 4-20: 训练时间对比 ====================
print("\n生成图 4-20: 训练时间对比...")

fig, ax = plt.subplots(figsize=(12, 7))

# 数据
configs = ['基础\n模型', '+ 参数\n调优', '+ 对比\n损失', '+ 特征\n缩放', '5 模型\n集成']
train_times = [18, 18, 22, 22, 90]  # 分钟
memory_usage = [3.2, 3.2, 3.5, 3.5, 16.0]  # GB

x = np.arange(len(configs))
width = 0.6

# 绘制柱状图
bars = ax.bar(x, train_times, color=['#E74C3C', '#E67E22', '#F39C12', '#F1C40F', '#95A5A6'], 
             edgecolor='black', linewidth=1.5, alpha=0.9, width=0.6)

# 添加数值标签
for bar, time, mem in zip(bars, train_times, memory_usage):
    height = bar.get_height()
    ax.annotate(f'{time} min\n({mem:.1f} GB)',
               xy=(bar.get_x() + bar.get_width() / 2, height),
               xytext=(0, 3),
               textcoords='offset points',
               ha='center', va='bottom', fontsize=10, fontweight='bold')
    
    # 标注时间增加百分比
    if time > 18:
        increase = ((time - 18) / 18) * 100
        ax.annotate(f'+{increase:.0f}%',
                   xy=(bar.get_x() + bar.get_width() / 2, height),
                   xytext=(0, -25),
                   textcoords='offset points',
                   ha='center', va='top',
                   fontsize=9, fontweight='bold', color='#E74C3C')

ax.set_xlabel('配置', fontsize=13)
ax.set_ylabel('训练时间 (分钟)', fontsize=13)
ax.set_title('图 4-20 训练时间对比（不同配置）', fontsize=16, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels(configs, fontsize=11)
ax.set_ylim(0, 110)
ax.grid(True, alpha=0.3, linestyle='--', axis='y')

# 添加关键发现标注
ax.annotate('集成学习时间\n增加 400%',
           xy=(4, 90),
           xytext=(2.5, 95),
           fontsize=11, fontweight='bold', color='#E74C3C',
           arrowprops=dict(arrowstyle='->', color='#E74C3C', linewidth=2),
           bbox=dict(boxstyle='round,pad=0.3', facecolor='white', 
                    edgecolor='#E74C3C', linewidth=1.5, alpha=0.8))

plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'figure_4_20_training_time_comparison.png'), 
           dpi=300, bbox_inches='tight')
plt.close()
print("✓ 图 4-20 已保存")

# ==================== 图 4-21: 检索时间对比 ====================
print("\n生成图 4-21: 检索时间对比...")

fig, ax1 = plt.subplots(figsize=(14, 8))

# 数据
hash_lengths = [16, 32, 48, 64, 160]
retrieval_times = [0.8, 1.2, 1.6, 2.0, 4.5]  # ms
throughputs = [1250, 833, 625, 500, 222]  # 样本/秒

x = np.arange(len(hash_lengths))
width = 0.6

# 左侧 Y 轴 - 检索时间
bars = ax1.bar(x, retrieval_times, color=['#E74C3C', '#3498DB', '#27AE60', '#F39C12', '#95A5A6'], 
              edgecolor='black', linewidth=1.5, alpha=0.9, width=0.6)
ax1.set_xlabel('哈希长度 (bits)', fontsize=13)
ax1.set_ylabel('检索时间 (ms)', fontsize=13, color='#E74C3C')
ax1.tick_params(axis='y', labelcolor='#E74C3C')
ax1.set_ylim(0, 5.5)

# 添加数值标签
for bar, time in zip(bars, retrieval_times):
    height = bar.get_height()
    ax1.annotate(f'{time:.1f} ms',
               xy=(bar.get_x() + bar.get_width() / 2, height),
               xytext=(0, 3),
               textcoords='offset points',
               ha='center', va='bottom', fontsize=11, fontweight='bold')

# 右侧 Y 轴 - 吞吐量
ax2 = ax1.twinx()
line = ax2.plot(x, throughputs, 'o-', linewidth=2.5, color='#27AE60', 
               markersize=10, markerfacecolor='white', markeredgecolor='#27AE60', 
               markeredgewidth=2, label='吞吐量')
ax2.set_ylabel('吞吐量 (样本/秒)', fontsize=13, color='#27AE60')
ax2.tick_params(axis='y', labelcolor='#27AE60')
ax2.set_ylim(0, 1400)

# 添加吞吐量数据标签
for i, (length, throughput) in enumerate(zip(hash_lengths, throughputs)):
    ax2.annotate(f'{throughput}',
               xy=(i, throughput),
               xytext=(0, 8),
               textcoords='offset points',
               ha='center', va='bottom', fontsize=10, color='#27AE60', fontweight='bold')

# 添加实时性标注
ax1.axhline(y=2.0, color='red', linestyle='--', linewidth=2, alpha=0.5, label='实时性阈值 (2ms)')
ax1.annotate('满足实时性要求\n(< 2ms)',
           xy=(3, 2.0),
           xytext=(3.5, 2.5),
           fontsize=10, fontweight='bold', color='red',
           arrowprops=dict(arrowstyle='->', color='red', linewidth=2),
           bbox=dict(boxstyle='round,pad=0.3', facecolor='white', 
                    edgecolor='red', linewidth=1.5, alpha=0.8))

ax1.set_title('图 4-21 检索时间对比（不同哈希长度）', fontsize=16, fontweight='bold')

# 添加图例
lines1, labels1 = ax1.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()
ax1.legend(lines1 + lines2, labels1 + labels2, fontsize=11, loc='upper right')

plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'figure_4_21_retrieval_time_comparison.png'), 
           dpi=300, bbox_inches='tight')
plt.close()
print("✓ 图 4-21 已保存")

# ==================== 图 4-22: 存储效率对比 ====================
print("\n生成图 4-22: 存储效率对比...")

fig, axes = plt.subplots(1, 2, figsize=(16, 7))

# 数据
configs = ['原始特征\n(2048-D)', '16 bits', '32 bits', '64 bits', '160 bits\n(集成)']
storage_per_sample = [8192, 2, 4, 8, 20]  # bytes
compression_rates = [1, 4096, 2048, 1024, 410]  # 压缩倍数

# 子图 1: 单样本存储需求
ax1 = axes[0]
bars1 = ax1.bar(configs, storage_per_sample, 
               color=['#E74C3C', '#27AE60', '#3498DB', '#F39C12', '#95A5A6'], 
               edgecolor='black', linewidth=1.5, alpha=0.9, width=0.6)
ax1.set_ylabel('单样本存储 (bytes)', fontsize=13)
ax1.set_title('(a) 单样本存储需求对比', fontsize=14, fontweight='bold')
ax1.set_yscale('log')
ax1.grid(True, alpha=0.3, linestyle='--', axis='y')

# 添加数值标签
for bar, storage in zip(bars1, storage_per_sample):
    height = bar.get_height()
    ax1.annotate(f'{storage} bytes',
               xy=(bar.get_x() + bar.get_width() / 2, height),
               xytext=(0, 3),
               textcoords='offset points',
               ha='center', va='bottom', fontsize=10, fontweight='bold')

# 添加压缩率标注
for i, rate in enumerate(compression_rates):
    if rate > 1:
        ax1.annotate(f'压缩 {rate}×',
                   xy=(i, storage_per_sample[i]),
                   xytext=(0, -25),
                   textcoords='offset points',
                   ha='center', va='top',
                   fontsize=9, color='#27AE60', fontweight='bold')

# 子图 2: 100 万样本总存储
ax2 = axes[1]
total_storage_mb = [7630 * 1000, 1.91, 3.81, 7.63, 19.07]  # MB
colors = ['#E74C3C', '#27AE60', '#3498DB', '#F39C12', '#95A5A6']
bars2 = ax2.bar(configs, total_storage_mb, color=colors, 
               edgecolor='black', linewidth=1.5, alpha=0.9, width=0.6)
ax2.set_ylabel('总存储 (MB, 对数坐标)', fontsize=13)
ax2.set_title('(b) 100 万样本总存储对比', fontsize=14, fontweight='bold')
ax2.set_yscale('log')
ax2.grid(True, alpha=0.3, linestyle='--', axis='y')

# 添加数值标签
for bar, storage in zip(bars2, total_storage_mb):
    height = bar.get_height()
    if storage > 1000:
        ax2.annotate(f'{storage/1000:.1f} GB',
                   xy=(bar.get_x() + bar.get_width() / 2, height),
                   xytext=(0, 3),
                   textcoords='offset points',
                   ha='center', va='bottom', fontsize=10, fontweight='bold')
    else:
        ax2.annotate(f'{storage:.2f} MB',
                   xy=(bar.get_x() + bar.get_width() / 2, height),
                   xytext=(0, 3),
                   textcoords='offset points',
                   ha='center', va='bottom', fontsize=10, fontweight='bold')

fig.suptitle('图 4-22 存储效率对比', fontsize=16, fontweight='bold', y=1.02)

plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'figure_4_22_storage_efficiency_comparison.png'), 
           dpi=300, bbox_inches='tight')
plt.close()
print("✓ 图 4-22 已保存")

# ==================== 图 4-23: 综合评估雷达图 ====================
print("\n生成图 4-23: 综合评估雷达图...")

fig = plt.figure(figsize=(10, 10))
ax = fig.add_subplot(111, projection='polar')

# 评估维度
categories = ['检索\n精度', '存储\n效率', '检索\n速度', '训练\n效率']
weights = [40, 30, 20, 10]  # 权重百分比
n_categories = len(categories)

# 数据（32 bits vs 64 bits）
scores_32 = [85, 95, 90, 90]
scores_64 = [90, 85, 80, 90]

angles = np.linspace(0, 2 * np.pi, n_categories, endpoint=False).tolist()
angles += angles[:1]  # 闭合

# 32 bits
scores_32 += scores_32[:1]
ax.plot(angles, scores_32, 'o-', linewidth=2.5, color='#3498DB', markersize=10, 
       markerfacecolor='white', markeredgecolor='#3498DB', markeredgewidth=2, 
       label='32 bits', alpha=0.8)
ax.fill(angles, scores_32, alpha=0.25, color='#3498DB')

# 64 bits
scores_64 += scores_64[:1]
ax.plot(angles, scores_64, 's-', linewidth=2.5, color='#E74C3C', markersize=10, 
       markerfacecolor='white', markeredgecolor='#E74C3C', markeredgewidth=2, 
       label='64 bits', alpha=0.8)
ax.fill(angles, scores_64, alpha=0.25, color='#E74C3C')

# 设置角度标签
ax.set_xticks(angles[:-1])
ax.set_xticklabels(categories, fontsize=11, fontweight='bold')

# 设置径向网格
ax.set_ylim(0, 100)
ax.set_yticks(np.arange(0, 101, 20))
ax.set_yticklabels([f'{i}' for i in np.arange(0, 101, 20)], fontsize=10)
ax.grid(True)

# 添加标题
ax.set_title('图 4-23 32 bits vs 64 bits 综合评估', fontsize=15, fontweight='bold', pad=20)

# 添加图例
ax.legend(loc='upper right', fontsize=11, bbox_to_anchor=(1.3, 1.1))

# 添加权重标注
for i, (cat, weight) in enumerate(zip(categories, weights)):
    ax.text(angles[i], 105, f'{weight}%', ha='center', va='bottom', 
           fontsize=9, color='gray', fontweight='bold')

# 添加总分标注
total_32 = sum([s * w / 100 for s, w in zip(scores_32[:-1], weights)])
total_64 = sum([s * w / 100 for s, w in zip(scores_64[:-1], weights)])

ax.text(0.5, 0.1, 
       f'32 bits 总分：{total_32:.1f}\n64 bits 总分：{total_64:.1f}\n\n推荐：32 bits',
       transform=ax.transAxes, fontsize=11, ha='center', va='center',
       bbox=dict(boxstyle='round,pad=0.3', facecolor='#E8F8F5', 
                edgecolor='#27AE60', linewidth=1.5, alpha=0.8))

plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'figure_4_23_comprehensive_evaluation.png'), 
           dpi=300, bbox_inches='tight')
plt.close()
print("✓ 图 4-23 已保存")

print("\n" + "=" * 80)
print("所有图表生成完成！")
print("=" * 80)
print(f"\n输出目录：{output_dir}")
print("\n生成的图表：")
print("  1. figure_4_19_i2t_vs_t2i_comparison.png - I2T vs T2I 性能对比")
print("  2. figure_4_20_training_time_comparison.png - 训练时间对比")
print("  3. figure_4_21_retrieval_time_comparison.png - 检索时间对比")
print("  4. figure_4_22_storage_efficiency_comparison.png - 存储效率对比")
print("  5. figure_4_23_comprehensive_evaluation.png - 综合评估雷达图")
print("\n" + "=" * 80)
