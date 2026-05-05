"""
生成 6.4 节 实验结果管理相关图表

包含：
1. 结果目录组织结构图
2. 图表分类管理示意图
3. 实验日志记录流程图
4. 图表命名规范示意图
5. 实验结果管理总览图
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib import rcParams
import os

# 设置中文字体
rcParams['font.family'] = ['simhei', 'DejaVu Sans']
rcParams['axes.unicode_minus'] = False

# 创建输出目录
output_dir = 'results/figures/chapter6'
os.makedirs(output_dir, exist_ok=True)

print("=" * 80)
print("生成 6.4 节 实验结果管理相关图表")
print("=" * 80)

# ==================== 图 6-1: 结果目录组织结构图 ====================
print("\n生成图 6-1: 结果目录组织结构图...")

fig, ax = plt.subplots(figsize=(16, 12))
ax.set_xlim(0, 16)
ax.set_ylim(0, 14)
ax.axis('off')

# 定义颜色
root_color = '#3498DB'
figures_color = '#E74C3C'
models_color = '#27AE60'
logs_color = '#F39C12'
subfolder_color = '#95A5A6'

# 绘制根目录
root_box = plt.Rectangle((6.5, 12.5), 3, 0.8, facecolor=root_color, edgecolor='black', 
                         linewidth=2, alpha=0.9)
ax.add_patch(root_box)
ax.text(8, 12.9, 'results/', ha='center', va='center', fontsize=14, fontweight='bold', color='white')

# 绘制三个主目录
main_dirs = [
    ('figures/', 2, 10.5, figures_color),
    ('models/', 6.5, 10.5, models_color),
    ('logs/', 11, 10.5, logs_color)
]

for name, x, y, color in main_dirs:
    box = plt.Rectangle((x, y), 3, 0.7, facecolor=color, edgecolor='black', 
                       linewidth=1.5, alpha=0.9)
    ax.add_patch(box)
    ax.text(x + 1.5, y + 0.35, name, ha='center', va='center', 
           fontsize=12, fontweight='bold', color='white')
    
    # 绘制连接线
    ax.plot([8, x + 1.5], [12.5, y + 0.7], 'k-', linewidth=1, alpha=0.5)

# figures 子目录
figure_subdirs = [
    'performance_comparison/',
    'ablation_study/',
    'parameter_analysis/',
    'multi_dimension/',
    'comprehensive_tables/',
    'cross_dataset/',
    'robustness_v1/',
    'robustness_v2/',
    'domain_adaptation/'
]

for i, subdir in enumerate(figure_subdirs):
    x = 0.5 + (i % 3) * 5
    y = 8.5 - (i // 3) * 1.2
    box = plt.Rectangle((x, y), 4.5, 0.5, facecolor=subfolder_color, edgecolor='black',
                       linewidth=1, alpha=0.7)
    ax.add_patch(box)
    ax.text(x + 2.25, y + 0.25, subdir, ha='center', va='center',
           fontsize=10, color='white')
    
    # 连接线到 figures
    ax.plot([3.5, x + 2.25], [10.5, y + 0.5], 'k--', linewidth=0.8, alpha=0.4)

# models 子目录
model_subdirs = [
    'exp3_mirflickr/',
    'exp9_nuswide/',
    'exp9_coco/'
]

for i, subdir in enumerate(model_subdirs):
    x = 5 + i * 2.5
    y = 8.5
    box = plt.Rectangle((x, y), 2, 0.5, facecolor=subfolder_color, edgecolor='black',
                       linewidth=1, alpha=0.7)
    ax.add_patch(box)
    ax.text(x + 1, y + 0.25, subdir, ha='center', va='center',
           fontsize=10, color='white')
    
    # 连接线到 models
    ax.plot([8, x + 1], [10.5, y + 0.5], 'k--', linewidth=0.8, alpha=0.4)

# logs 子目录
logs_subdirs = [
    'training_logs/',
    'evaluation_logs/'
]

for i, subdir in enumerate(logs_subdirs):
    x = 9.5 + i * 3
    y = 9.5 - i * 1
    box = plt.Rectangle((x, y), 2.5, 0.5, facecolor=subfolder_color, edgecolor='black',
                       linewidth=1, alpha=0.7)
    ax.add_patch(box)
    ax.text(x + 1.25, y + 0.25, subdir, ha='center', va='center',
           fontsize=10, color='white')
    
    # 连接线到 logs
    ax.plot([12.5, x + 1.25], [10.5, y + 0.5], 'k--', linewidth=0.8, alpha=0.4)

# 添加图例
legend_elements = [
    plt.Rectangle((0,0),1,1, facecolor=root_color, alpha=0.9, label='根目录'),
    plt.Rectangle((0,0),1,1, facecolor=figures_color, alpha=0.9, label='图表目录'),
    plt.Rectangle((0,0),1,1, facecolor=models_color, alpha=0.9, label='模型目录'),
    plt.Rectangle((0,0),1,1, facecolor=logs_color, alpha=0.9, label='日志目录'),
    plt.Rectangle((0,0),1,1, facecolor=subfolder_color, alpha=0.7, label='子目录')
]
ax.legend(handles=legend_elements, loc='lower right', fontsize=11, framealpha=0.9)

ax.set_title('图 6-1 实验结果目录组织结构图', fontsize=16, fontweight='bold', pad=20)

plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'figure_6_1_directory_structure.png'), 
           dpi=300, bbox_inches='tight')
plt.close()
print("✓ 图 6-1 已保存")

# ==================== 图 6-2: 图表分类管理示意图 ====================
print("\n生成图 6-2: 图表分类管理示意图...")

fig, axes = plt.subplots(2, 2, figsize=(16, 12))

# 子图 1: 性能对比图
ax1 = axes[0, 0]
ax1.set_xlim(0, 10)
ax1.set_ylim(0, 8)
ax1.axis('off')

# 绘制性能对比图示例
methods = ['基线', '改进 1', '改进 2', '最终模型']
scores = [0.35, 0.42, 0.48, 0.55]
x = np.arange(len(methods))
colors = ['#E74C3C', '#F39C12', '#F1C40F', '#27AE60']

bars = ax1.bar(x + 0.5, scores, color=colors, edgecolor='black', linewidth=1.5, alpha=0.9, width=0.6)
for bar, score in zip(bars, scores):
    height = bar.get_height()
    ax1.annotate(f'{score:.2f}',
               xy=(bar.get_x() + bar.get_width() / 2, height),
               xytext=(0, 3),
               textcoords='offset points',
               ha='center', va='bottom', fontsize=10, fontweight='bold')

ax1.set_xlabel('方法', fontsize=11, fontweight='bold')
ax1.set_ylabel('mAP', fontsize=11, fontweight='bold')
ax1.set_title('性能对比图示例', fontsize=13, fontweight='bold')
ax1.set_xticks(x + 0.5)
ax1.set_xticklabels(methods, fontsize=9)
ax1.set_ylim(0, 0.65)
ax1.grid(True, alpha=0.3, linestyle='--', axis='y')

# 添加文件名片段
ax1.text(0.5, -0.08, 'coco_performance.png', ha='center', va='top', 
        fontsize=10, style='italic', color='#E74C3C')

# 子图 2: 消融实验图
ax2 = axes[0, 1]
ax2.set_xlim(0, 10)
ax2.set_ylim(0, 8)
ax2.axis('off')

# 绘制消融实验示例（瀑布图）
stages = ['基线', '+ 模块 A', '+ 模块 B', '+ 模块 C', '最终']
improvements = [0.35, 0.05, 0.08, 0.07, 0.10]
cumulative = np.cumsum([0.35] + improvements[1:])

x = np.arange(len(stages))
colors = ['#E74C3C', '#27AE60', '#27AE60', '#27AE60', '#27AE60']

bars = ax2.bar(x + 0.5, cumulative, color=colors, edgecolor='black', linewidth=1.5, alpha=0.9, width=0.6)
for bar, cum in zip(bars, cumulative):
    height = bar.get_height()
    ax2.annotate(f'{cum:.2f}',
               xy=(bar.get_x() + bar.get_width() / 2, height),
               xytext=(0, 3),
               textcoords='offset points',
               ha='center', va='bottom', fontsize=10, fontweight='bold')

ax2.set_xlabel('改进阶段', fontsize=11, fontweight='bold')
ax2.set_ylabel('mAP', fontsize=11, fontweight='bold')
ax2.set_title('消融实验图示例', fontsize=13, fontweight='bold')
ax2.set_xticks(x + 0.5)
ax2.set_xticklabels(stages, fontsize=9)
ax2.set_ylim(0, 0.65)
ax2.grid(True, alpha=0.3, linestyle='--', axis='y')

ax2.text(0.5, -0.08, 'nuswide_ablation_study.png', ha='center', va='top', 
        fontsize=10, style='italic', color='#E74C3C')

# 子图 3: 参数分析图
ax3 = axes[1, 0]
ax3.set_xlim(0, 10)
ax3.set_ylim(0, 8)
ax3.axis('off')

# 绘制参数分析示例（多曲线）
hash_lengths = [16, 32, 48, 64]
mAP_values = [0.42, 0.55, 0.58, 0.56]

ax3.plot(np.arange(len(hash_lengths)) + 0.5, mAP_values, 'o-', linewidth=3, 
        color='#27AE60', markersize=10, markerfacecolor='white', 
        markeredgecolor='#27AE60', markeredgewidth=2)

for i, (hl, mAP) in enumerate(zip(hash_lengths, mAP_values)):
    ax3.annotate(f'{mAP:.2f}',
               xy=(i + 0.5, mAP),
               xytext=(0, 8),
               textcoords='offset points',
               ha='center', va='bottom', fontsize=10, fontweight='bold', color='#27AE60')
    ax3.annotate(f'{hl}bits',
               xy=(i + 0.5, mAP),
               xytext=(0, -25),
               textcoords='offset points',
               ha='center', va='top',
               fontsize=9, color='#E74C3C', fontweight='bold')

ax3.set_xlabel('哈希长度', fontsize=11, fontweight='bold')
ax3.set_ylabel('mAP', fontsize=11, fontweight='bold')
ax3.set_title('参数分析图示例', fontsize=13, fontweight='bold')
ax3.set_xticks(np.arange(len(hash_lengths)) + 0.5)
ax3.set_xticklabels(['16', '32', '48', '64'], fontsize=9)
ax3.set_ylim(0, 0.70)
ax3.grid(True, alpha=0.3, linestyle='--', axis='y')

ax3.text(0.5, -0.12, 'coco_parameter_analysis.png', ha='center', va='top', 
        fontsize=10, style='italic', color='#E74C3C')

# 子图 4: 多维度对比图
ax4 = axes[1, 1]
ax4.set_xlim(0, 10)
ax4.set_ylim(0, 8)
ax4.axis('off')

# 绘制多维度对比示例（分组柱状图）
datasets = ['MIR', 'NUS', 'COCO', 'Wiki']
methods = ['方法 A', '方法 B', '方法 C']
x = np.arange(len(datasets))
width = 0.25

scores_A = [0.52, 0.42, 0.50, 0.38]
scores_B = [0.56, 0.46, 0.54, 0.42]
scores_C = [0.59, 0.49, 0.57, 0.45]

colors = ['#E74C3C', '#F39C12', '#27AE60']

for i, (scores, method) in enumerate(zip([scores_A, scores_B, scores_C], methods)):
    ax4.bar(x + i*width, scores, width, label=method, color=colors[i],
           edgecolor='black', linewidth=1.2, alpha=0.9)

ax4.set_xlabel('数据集', fontsize=11, fontweight='bold')
ax4.set_ylabel('mAP', fontsize=11, fontweight='bold')
ax4.set_title('多维度对比图示例', fontsize=13, fontweight='bold')
ax4.set_xticks(x + width)
ax4.set_xticklabels(datasets, fontsize=9)
ax4.set_ylim(0, 0.70)
ax4.legend(fontsize=9, loc='upper right')
ax4.grid(True, alpha=0.3, linestyle='--', axis='y')

ax4.text(0.5, -0.12, 'overall_performance.png', ha='center', va='top', 
        fontsize=10, style='italic', color='#E74C3C')

fig.suptitle('图 6-2 图表分类管理示意图', fontsize=17, fontweight='bold', y=0.98)

plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'figure_6_2_figure_classification.png'), 
           dpi=300, bbox_inches='tight')
plt.close()
print("✓ 图 6-2 已保存")

# ==================== 图 6-3: 实验日志记录流程图 ====================
print("\n生成图 6-3: 实验日志记录流程图...")

fig, ax = plt.subplots(figsize=(14, 10))
ax.set_xlim(0, 14)
ax.set_ylim(0, 10)
ax.axis('off')

# 定义流程节点
nodes = [
    ('实验开始', 7, 9, '#3498DB'),
    ('加载配置', 3, 7, '#E74C3C'),
    ('数据预处理', 7, 7, '#E74C3C'),
    ('模型训练', 11, 7, '#E74C3C'),
    ('记录训练日志', 11, 5, '#F39C12'),
    ('模型评估', 7, 5, '#E74C3C'),
    ('记录评估结果', 3, 5, '#F39C12'),
    ('保存模型', 7, 3, '#27AE60'),
    ('生成图表', 11, 3, '#95A5A6'),
    ('实验结束', 7, 1, '#3498DB')
]

# 绘制节点
for label, x, y, color in nodes:
    box = plt.Rectangle((x - 1.5, y - 0.4), 3, 0.8, facecolor=color, 
                       edgecolor='black', linewidth=2, alpha=0.9)
    ax.add_patch(box)
    ax.text(x, y, label, ha='center', va='center', 
           fontsize=11, fontweight='bold', color='white')

# 绘制箭头
arrows = [
    (7, 8.6, 3, 7.4),  # 开始 -> 加载配置
    (4.5, 7, 5.5, 7),  # 加载配置 -> 数据预处理
    (8.5, 7, 9.5, 7),  # 数据预处理 -> 模型训练
    (11, 6.6, 11, 5.4),  # 模型训练 -> 记录训练日志
    (9.5, 7, 8.5, 5),  # 数据预处理 -> 模型评估
    (11, 4.6, 11, 3.4),  # 记录训练日志 -> 保存模型
    (5.5, 5, 4.5, 5),  # 模型评估 -> 记录评估结果
    (7, 4.6, 7, 3.4),  # 模型评估 -> 保存模型
    (8.5, 3, 9.5, 3),  # 保存模型 -> 生成图表
    (11, 2.6, 8.5, 1.4),  # 生成图表 -> 结束
    (3, 4.6, 5.5, 1.4),  # 记录评估结果 -> 结束
]

for x1, y1, x2, y2 in arrows:
    ax.annotate('',
               xy=(x2, y2),
               xytext=(x1, y1),
               arrowprops=dict(arrowstyle='->', color='black', linewidth=2))

# 添加日志文件示例
log_examples = [
    ('training_logs/', 'exp9_train.log', 12.5, 5.2),
    ('evaluation_logs/', 'exp9_eval.log', 1.5, 5.2),
    ('models/', 'exp9_model.pth', 8.5, 3.2),
    ('figures/', 'exp9_results.png', 12.5, 3.2)
]

for folder, filename, x, y in log_examples:
    ax.text(x, y + 0.15, f'{folder}', fontsize=9, color='#7F8C8D', style='italic')
    ax.text(x, y - 0.15, filename, fontsize=10, fontweight='bold', color='#2C3E50')

ax.set_title('图 6-3 实验日志记录流程图', fontsize=16, fontweight='bold', pad=20)

plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'figure_6_3_logging_workflow.png'), 
           dpi=300, bbox_inches='tight')
plt.close()
print("✓ 图 6-3 已保存")

# ==================== 图 6-4: 图表命名规范示意图 ====================
print("\n生成图 6-4: 图表命名规范示意图...")

fig, ax = plt.subplots(figsize=(16, 8))
ax.set_xlim(0, 16)
ax.set_ylim(0, 8)
ax.axis('off')

# 命名格式
naming_format = '{数据集}_{内容}_{版本}.png'
ax.text(8, 7, f'图表命名格式：{naming_format}', 
       ha='center', va='center', fontsize=14, fontweight='bold')

# 示例分解
examples = [
    ('coco_performance.png', 'COCO 数据集', '性能对比', '无版本'),
    ('nuswide_tc10_ablation_study.png', 'NUS-WIDE-TC10 数据集', '消融实验', '无版本'),
    ('mirflickr25k_parameter_analysis_v2.png', 'MIR-Flickr25K 数据集', '参数分析', '版本 2'),
    ('overall_performance_comparison_v3.png', '整体性能', '多维度对比', '版本 3')
]

colors = ['#E74C3C', '#F39C12', '#27AE60', '#3498DB']

for i, (filename, dataset, content, version) in enumerate(examples):
    y = 5.5 - i * 1.2
    
    # 绘制文件名框
    box = plt.Rectangle((1, y - 0.3), 14, 0.6, facecolor=colors[i], 
                       edgecolor='black', linewidth=1.5, alpha=0.9)
    ax.add_patch(box)
    ax.text(8, y, filename, ha='center', va='center', 
           fontsize=12, fontweight='bold', color='white')
    
    # 分解说明
    parts_x = [2, 6, 10, 14]
    parts_y = y - 0.5
    parts_text = [dataset, content, version, '']
    
    for j, (px, text) in enumerate(zip(parts_x, parts_text)):
        if text:
            ax.text(px, parts_y, text, ha='center', va='top',
                   fontsize=9, color='#7F8C8D')
            # 分隔线
            if j < 2:
                ax.plot([px + 1.5, px + 1.5], [y - 0.3, y - 0.5], 
                       'k--', linewidth=1, alpha=0.5)

# 添加说明文本
ax.text(8, 0.8, '命名规范：清晰、一致、可追溯', 
       ha='center', va='center', fontsize=12, fontweight='bold',
       bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.7))

ax.set_title('图 6-4 图表命名规范示意图', fontsize=16, fontweight='bold', pad=20)

plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'figure_6_4_naming_convention.png'), 
           dpi=300, bbox_inches='tight')
plt.close()
print("✓ 图 6-4 已保存")

# ==================== 图 6-5: 实验结果管理总览图 ====================
print("\n生成图 6-5: 实验结果管理总览图...")

fig, axes = plt.subplots(2, 2, figsize=(16, 12))

# 子图 1: 目录结构树
ax1 = axes[0, 0]
ax1.set_xlim(0, 10)
ax1.set_ylim(0, 10)
ax1.axis('off')

tree_structure = [
    'results/',
    '├── figures/',
    '│   ├── performance_comparison/',
    '│   ├── ablation_study/',
    '│   └── ...',
    '├── models/',
    '│   ├── exp3_mirflickr/',
    '│   └── exp9_nuswide/',
    '└── logs/',
    '    ├── training_logs/',
    '    └── evaluation_logs/'
]

for i, line in enumerate(tree_structure):
    ax1.text(0.5, 9.5 - i * 0.9, line, ha='left', va='top',
            fontsize=10, family='monospace',
            color='#2C3E50' if i == 0 else '#7F8C8D')

ax1.set_title('(a) 目录结构树', fontsize=13, fontweight='bold')

# 子图 2: 图表分类饼图
ax2 = axes[0, 1]

categories = ['性能对比', '消融实验', '参数分析', '多维度', '鲁棒性', '其他']
sizes = [25, 20, 15, 15, 15, 10]
colors = ['#E74C3C', '#F39C12', '#F1C40F', '#27AE60', '#3498DB', '#95A5A6']

wedges, texts, autotexts = ax2.pie(sizes, labels=categories, colors=colors,
                                  autopct='%1.1f%%', startangle=90,
                                  textprops={'fontsize': 10})

for autotext in autotexts:
    autotext.set_color('white')
    autotext.set_fontweight('bold')

ax2.set_title('(b) 图表分类占比', fontsize=13, fontweight='bold')

# 子图 3: 实验日志时间线
ax3 = axes[1, 0]
ax3.set_xlim(0, 10)
ax3.set_ylim(0, 6)
ax3.axis('off')

timeline_events = [
    ('00:00', '实验开始', '#3498DB'),
    ('00:05', '数据加载', '#E74C3C'),
    ('00:10', '训练开始', '#E74C3C'),
    ('01:00', 'Epoch 10', '#F39C12'),
    ('02:00', 'Epoch 20', '#F39C12'),
    ('10:00', '训练完成', '#27AE60'),
    ('10:05', '评估开始', '#E74C3C'),
    ('10:10', '评估完成', '#27AE60'),
    ('10:15', '保存结果', '#95A5A6')
]

for i, (time, event, color) in enumerate(timeline_events):
    x = 1 + (i % 5) * 2
    y = 5 - (i // 5) * 1.5
    
    # 绘制时间点
    circle = plt.Circle((x, y), 0.3, facecolor=color, edgecolor='black', linewidth=1.5, alpha=0.9)
    ax3.add_patch(circle)
    ax3.text(x, y + 0.4, time, ha='center', va='bottom', fontsize=9, fontweight='bold')
    ax3.text(x, y - 0.4, event, ha='center', va='top', fontsize=8)
    
    # 绘制连接线
    if i < len(timeline_events) - 1:
        next_x = 1 + ((i + 1) % 5) * 2
        next_y = 5 - ((i + 1) // 5) * 1.5
        ax3.plot([x, next_x], [y, next_y], 'k-', linewidth=1, alpha=0.5)

ax3.set_title('(c) 实验日志时间线', fontsize=13, fontweight='bold')

# 子图 4: 实验管理统计
ax4 = axes[1, 1]

stats_categories = ['实验总数', '图表总数', '模型文件', '日志条目']
stats_values = [15, 45, 30, 500]
stats_colors = ['#E74C3C', '#F39C12', '#27AE60', '#3498DB']

x = np.arange(len(stats_categories))
bars = ax4.bar(x, stats_values, color=stats_colors, edgecolor='black', 
              linewidth=1.5, alpha=0.9, width=0.6)

for bar, value in zip(bars, stats_values):
    height = bar.get_height()
    ax4.annotate(f'{value}',
               xy=(bar.get_x() + bar.get_width() / 2, height),
               xytext=(0, 3),
               textcoords='offset points',
               ha='center', va='bottom', fontsize=11, fontweight='bold')

ax4.set_ylabel('数量', fontsize=11, fontweight='bold')
ax4.set_title('(d) 实验管理统计', fontsize=13, fontweight='bold')
ax4.set_xticks(x)
ax4.set_xticklabels(stats_categories, fontsize=10)
ax4.set_ylim(0, 600)
ax4.grid(True, alpha=0.3, linestyle='--', axis='y')

fig.suptitle('图 6-5 实验结果管理总览图', fontsize=17, fontweight='bold', y=0.98)

plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'figure_6_5_management_overview.png'), 
           dpi=300, bbox_inches='tight')
plt.close()
print("✓ 图 6-5 已保存")

print("\n" + "=" * 80)
print("所有图表生成完成！")
print("=" * 80)
print(f"\n输出目录：{os.path.abspath(output_dir)}")
print("\n生成的图表列表：")
print("  - figure_6_1_directory_structure.png (结果目录组织结构图)")
print("  - figure_6_2_figure_classification.png (图表分类管理示意图)")
print("  - figure_6_3_logging_workflow.png (实验日志记录流程图)")
print("  - figure_6_4_naming_convention.png (图表命名规范示意图)")
print("  - figure_6_5_management_overview.png (实验结果管理总览图)")
print("\n" + "=" * 80)
