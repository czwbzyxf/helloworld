"""
优化 6.4 节图表 - 使其更加清晰明了

优化内容：
1. 图 6-1：改进目录结构图的布局和可读性
2. 图 6-5：优化管理总览图的四个子图
3. 图 6-4：改进命名规范示意图的清晰度
4. 图 6-3：优化流程图的布局和箭头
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
print("优化 6.4 节图表")
print("=" * 80)

# ==================== 优化图 6-1: 结果目录组织结构图 ====================
print("\n优化图 6-1: 结果目录组织结构图...")

fig, ax = plt.subplots(figsize=(18, 14))
ax.set_xlim(0, 18)
ax.set_ylim(0, 16)
ax.axis('off')

# 定义更清晰的配色方案
root_color = '#2E86AB'  # 深蓝色
figures_color = '#E94F37'  # 鲜红色
models_color = '#44AF69'  # 鲜绿色
logs_color = '#F39C12'  # 鲜橙色
subfolder_color = '#BDC3C7'  # 浅灰色
text_color = '#2C3E50'  # 深蓝色文字

# 绘制根目录（更大、更醒目）
root_width = 4
root_height = 1.2
root_x = 7
root_y = 14
root_box = plt.Rectangle((root_x, root_y), root_width, root_height, 
                         facecolor=root_color, edgecolor='black', 
                         linewidth=3, alpha=0.95, zorder=5)
ax.add_patch(root_box)
ax.text(root_x + root_width/2, root_y + root_height/2, 'results/', 
       ha='center', va='center', fontsize=18, fontweight='bold', color='white')

# 绘制三个主目录（更大间距）
main_dirs = [
    ('figures/', 2, 11.5, figures_color, 4),
    ('models/', 7, 11.5, models_color, 4),
    ('logs/', 12, 11.5, logs_color, 4)
]

for name, x, y, color, width in main_dirs:
    box = plt.Rectangle((x, y), width, 1, facecolor=color, edgecolor='black', 
                       linewidth=2.5, alpha=0.95, zorder=4)
    ax.add_patch(box)
    ax.text(x + width/2, y + 0.5, name, ha='center', va='center', 
           fontsize=15, fontweight='bold', color='white')
    
    # 绘制更粗的连接线
    ax.plot([root_x + root_width/2, x + width/2], 
           [root_y, y + 1], 
           'k-', linewidth=2.5, alpha=0.7, zorder=3)

# figures 子目录（重新排列，更整齐）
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

# 分 3 列排列
for i, subdir in enumerate(figure_subdirs):
    col = i % 3
    row = i // 3
    x = 0.5 + col * 5.5
    y = 9 - row * 1.3
    box = plt.Rectangle((x, y), 5, 0.7, facecolor=subfolder_color, 
                       edgecolor=text_color, linewidth=1.5, alpha=0.8, zorder=2)
    ax.add_patch(box)
    ax.text(x + 2.5, y + 0.35, subdir, ha='center', va='center',
           fontsize=11, color=text_color, fontweight='bold')
    
    # 虚线连接到 figures
    ax.plot([4, x + 2.5], [11.5, y + 0.7], 
           'k--', linewidth=1.2, alpha=0.5, zorder=1)

# models 子目录
model_subdirs = [
    'exp3_mirflickr/',
    'exp9_nuswide/',
    'exp9_coco/'
]

for i, subdir in enumerate(model_subdirs):
    x = 5.5 + i * 2.8
    y = 9
    box = plt.Rectangle((x, y), 2.5, 0.7, facecolor=subfolder_color, 
                       edgecolor=text_color, linewidth=1.5, alpha=0.8, zorder=2)
    ax.add_patch(box)
    ax.text(x + 1.25, y + 0.35, subdir, ha='center', va='center',
           fontsize=11, color=text_color, fontweight='bold')
    
    # 虚线连接到 models
    ax.plot([9, x + 1.25], [11.5, y + 0.7], 
           'k--', linewidth=1.2, alpha=0.5, zorder=1)

# logs 子目录
logs_subdirs = [
    'training_logs/',
    'evaluation_logs/'
]

for i, subdir in enumerate(logs_subdirs):
    x = 10.5 + i * 3.5
    y = 10.3 - i * 1.3
    box = plt.Rectangle((x, y), 3, 0.7, facecolor=subfolder_color, 
                       edgecolor=text_color, linewidth=1.5, alpha=0.8, zorder=2)
    ax.add_patch(box)
    ax.text(x + 1.5, y + 0.35, subdir, ha='center', va='center',
           fontsize=11, color=text_color, fontweight='bold')
    
    # 虚线连接到 logs
    ax.plot([14, x + 1.5], [11.5, y + 0.7], 
           'k--', linewidth=1.2, alpha=0.5, zorder=1)

# 添加更清晰的图例
legend_elements = [
    plt.Rectangle((0,0),1,1, facecolor=root_color, alpha=0.95, 
                 edgecolor='black', linewidth=2, label='根目录'),
    plt.Rectangle((0,0),1,1, facecolor=figures_color, alpha=0.95, 
                 edgecolor='black', linewidth=2, label='图表目录'),
    plt.Rectangle((0,0),1,1, facecolor=models_color, alpha=0.95, 
                 edgecolor='black', linewidth=2, label='模型目录'),
    plt.Rectangle((0,0),1,1, facecolor=logs_color, alpha=0.95, 
                 edgecolor='black', linewidth=2, label='日志目录'),
    plt.Rectangle((0,0),1,1, facecolor=subfolder_color, alpha=0.8, 
                 edgecolor=text_color, linewidth=1.5, label='子目录')
]
ax.legend(handles=legend_elements, loc='lower right', fontsize=13, 
         framealpha=0.95, edgecolor='black', borderpad=1.5)

# 添加标题
ax.set_title('图 6-1 实验结果目录组织结构图', fontsize=20, fontweight='bold', pad=30, y=1.02)

plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'figure_6_1_directory_structure_optimized.png'), 
           dpi=300, bbox_inches='tight')
plt.close()
print("✓ 图 6-1 优化版已保存")

# ==================== 优化图 6-3: 实验日志记录流程图 ====================
print("\n优化图 6-3: 实验日志记录流程图...")

fig, ax = plt.subplots(figsize=(16, 12))
ax.set_xlim(0, 16)
ax.set_ylim(0, 14)
ax.axis('off')

# 定义节点（重新排列，更清晰）
nodes = [
    ('实验开始', 8, 12.5, '#2E86AB', 2.5, 1),  # x, y, color, width, height
    ('加载配置', 3, 10, '#E94F37', 2.2, 1),
    ('数据预处理', 8, 10, '#E94F37', 2.2, 1),
    ('模型训练', 13, 10, '#E94F37', 2.2, 1),
    ('记录训练日志', 13, 7.5, '#F39C12', 2.5, 1),
    ('模型评估', 8, 7.5, '#E94F37', 2.2, 1),
    ('记录评估结果', 3, 7.5, '#F39C12', 2.5, 1),
    ('保存模型', 5.5, 5, '#44AF69', 2.2, 1),
    ('生成图表', 10.5, 5, '#95A5A6', 2.2, 1),
    ('实验结束', 8, 2.5, '#2E86AB', 2.5, 1)
]

# 绘制节点和文字
for label, x, y, color, width, height in nodes:
    # 添加阴影效果
    shadow_box = plt.Rectangle((x - width/2 + 0.2, y - height/2 - 0.2), 
                               width, height, 
                               facecolor='gray', edgecolor='none', 
                               alpha=0.3, zorder=1)
    ax.add_patch(shadow_box)
    
    # 主框
    box = plt.Rectangle((x - width/2, y - height/2), width, height, 
                       facecolor=color, edgecolor='black', 
                       linewidth=2.5, alpha=0.95, zorder=2)
    ax.add_patch(box)
    
    # 文字
    ax.text(x, y, label, ha='center', va='center', 
           fontsize=13, fontweight='bold', color='white', zorder=3)

# 绘制更清晰的箭头
arrow_props = dict(arrowstyle='->', color='black', linewidth=2.5, 
                  shrinkA=0, shrinkB=0)

# 定义箭头路径（更简洁）
arrows = [
    (8, 12, 3, 10.5),    # 开始 -> 加载配置
    (5.2, 10, 6.8, 10),  # 加载配置 -> 数据预处理
    (10.2, 10, 11.8, 10),  # 数据预处理 -> 模型训练
    (13, 9.5, 13, 8.5),   # 模型训练 -> 记录训练日志
    (11.8, 10, 9.2, 8),   # 数据预处理 -> 模型评估
    (13, 7, 11.6, 5.5),   # 记录训练日志 -> 生成图表
    (6.8, 7.5, 5.2, 7.5), # 模型评估 -> 记录评估结果
    (8, 7, 8, 6),         # 模型评估 -> 保存模型
    (6.6, 5, 9.4, 5),     # 保存模型 -> 生成图表
    (10.5, 4.5, 9, 3),    # 生成图表 -> 结束
    (4.3, 7, 7, 3),       # 记录评估结果 -> 结束
]

for x1, y1, x2, y2 in arrows:
    ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
               arrowprops=arrow_props, zorder=4)

# 添加日志文件示例（更清晰的位置）
log_examples = [
    ('training_logs/', 'exp9_train.log', 14.5, 7.7, 11),
    ('evaluation_logs/', 'exp9_eval.log', 0.5, 7.7, 11),
    ('models/', 'exp9_model.pth', 6.6, 5.2, 10),
    ('figures/', 'exp9_results.png', 11.6, 5.2, 10)
]

for folder, filename, x, y, fontsize in log_examples:
    ax.text(x, y + 0.2, folder, fontsize=10, color='#7F8C8D', style='italic')
    ax.text(x, y - 0.2, filename, fontsize=11, fontweight='bold', color=text_color)

# 添加标题
ax.set_title('图 6-3 实验日志记录流程图', fontsize=20, fontweight='bold', pad=30, y=1.02)

plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'figure_6_3_logging_workflow_optimized.png'), 
           dpi=300, bbox_inches='tight')
plt.close()
print("✓ 图 6-3 优化版已保存")

# ==================== 优化图 6-4: 图表命名规范示意图 ====================
print("\n优化图 6-4: 图表命名规范示意图...")

fig, ax = plt.subplots(figsize=(16, 10))
ax.set_xlim(0, 16)
ax.set_ylim(0, 11)
ax.axis('off')

# 添加主标题（更大更清晰）
ax.text(8, 10, '图表命名格式：{数据集}_{内容}_{版本}.png', 
       ha='center', va='center', fontsize=18, fontweight='bold',
       bbox=dict(boxstyle='round,pad=0.5', facecolor='#2E86AB', 
                edgecolor='black', linewidth=2, alpha=0.95))

# 示例（重新设计，更清晰）
examples = [
    ('coco_performance.png', 'COCO 数据集', '性能对比', '无版本', '#E94F37'),
    ('nuswide_tc10_ablation_study.png', 'NUS-WIDE-TC10 数据集', '消融实验', '无版本', '#F39C12'),
    ('mirflickr25k_parameter_analysis_v2.png', 'MIR-Flickr25K 数据集', '参数分析', '版本 2', '#44AF69'),
    ('overall_performance_comparison_v3.png', '整体性能', '多维度对比', '版本 3', '#2E86AB')
]

for i, (filename, dataset, content, version, color) in enumerate(examples):
    y = 8.2 - i * 1.8
    
    # 主框（文件名）
    box = plt.Rectangle((1, y - 0.4), 14, 0.8, facecolor=color, 
                       edgecolor='black', linewidth=2, alpha=0.95)
    ax.add_patch(box)
    ax.text(8, y, filename, ha='center', va='center', 
           fontsize=14, fontweight='bold', color='white')
    
    # 分解说明（更大的文字和清晰的虚线）
    parts_x = [3, 8, 13]
    parts_y = y - 0.65
    parts_text = [dataset, content, version]
    part_colors = ['#E74C3C', '#F39C12', '#27AE60']
    
    for j, (px, text, pcolor) in enumerate(zip(parts_x, parts_text, part_colors)):
        ax.text(px, parts_y, text, ha='center', va='top',
               fontsize=11, color=pcolor, fontweight='bold')
        
        # 更清晰的虚线分隔
        if j < 2:
            line_x = px + 2.5
            ax.plot([line_x, line_x], [y - 0.4, y - 0.65], 
                   'k:', linewidth=2, alpha=0.6)

# 添加说明文本框（更醒目）
ax.text(8, 0.8, '命名规范：清晰、一致、可追溯', 
       ha='center', va='center', fontsize=16, fontweight='bold',
       bbox=dict(boxstyle='round,pad=0.5', facecolor='#F1C40F', 
                edgecolor='black', linewidth=2.5, alpha=0.95))

# 添加图例说明
legend_x = 12.5
legend_y = 6
legend_items = [
    ('#E94F37', '性能对比类'),
    ('#F39C12', '消融实验类'),
    ('#44AF69', '参数分析类'),
    ('#2E86AB', '综合对比类')
]

for i, (color, label) in enumerate(legend_items):
    y = legend_y - i * 0.8
    box = plt.Rectangle((legend_x, y - 0.25), 1.5, 0.5, 
                       facecolor=color, edgecolor='black', linewidth=1.5, alpha=0.9)
    ax.add_patch(box)
    ax.text(legend_x + 1.8, y, label, ha='left', va='center', 
           fontsize=11, fontweight='bold', color=text_color)

ax.set_title('图 6-4 图表命名规范示意图', fontsize=20, fontweight='bold', pad=30, y=1.05)

plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'figure_6_4_naming_convention_optimized.png'), 
           dpi=300, bbox_inches='tight')
plt.close()
print("✓ 图 6-4 优化版已保存")

# ==================== 优化图 6-5: 实验结果管理总览图 ====================
print("\n优化图 6-5: 实验结果管理总览图...")

fig, axes = plt.subplots(2, 2, figsize=(18, 14))

# 子图 (a): 目录结构树（改进版）
ax1 = axes[0, 0]
ax1.set_xlim(0, 10)
ax1.set_ylim(0, 12)
ax1.axis('off')

tree_structure = [
    ('results/', 0, '#2E86AB', 18),
    ('├── figures/', 1, '#E94F37', 14),
    ('│   ├── performance_comparison/', 2, '#7F8C8D', 11),
    ('│   ├── ablation_study/', 2, '#7F8C8D', 11),
    ('│   └── ...', 2, '#7F8C8D', 11),
    ('├── models/', 1, '#44AF69', 14),
    ('│   ├── exp3_mirflickr/', 2, '#7F8C8D', 11),
    ('│   └── exp9_nuswide/', 2, '#7F8C8D', 11),
    ('└── logs/', 1, '#F39C12', 14),
    ('    ├── training_logs/', 2, '#7F8C8D', 11),
    ('    └── evaluation_logs/', 2, '#7F8C8D', 11)
]

for i, (line, level, color, fontsize) in enumerate(tree_structure):
    indent = "    " * level
    full_text = indent + line if level > 0 else line
    ax1.text(0.3, 11.5 - i * 1.05, full_text, ha='left', va='top',
            fontsize=fontsize, family='monospace', weight='bold' if level == 0 else 'normal',
            color=color)

ax1.set_title('(a) 目录结构树', fontsize=16, fontweight='bold', pad=15)

# 子图 (b): 图表分类占比（改进版饼图）
ax2 = axes[0, 1]

categories = ['性能对比', '消融实验', '参数分析', '多维度', '鲁棒性', '其他']
sizes = [25, 20, 15, 15, 15, 10]
colors_pie = ['#E94F37', '#F39C12', '#F1C40F', '#44AF69', '#2E86AB', '#95A5A6']

# 创建爆炸效果的饼图
explode = [0.05 if i == 0 else 0.02 for i in range(len(categories))]
wedges, texts, autotexts = ax2.pie(sizes, labels=categories, colors=colors_pie,
                                  explode=explode, autopct='%1.1f%%', 
                                  startangle=90, pctdistance=0.75,
                                  textprops={'fontsize': 12, 'weight': 'bold'})

# 设置百分比文字颜色为白色
for autotext in autotexts:
    autotext.set_color('white')
    autotext.set_fontweight('bold')
    autotext.set_fontsize(12)

# 添加中心圆，形成甜甜圈图效果
centre_circle = plt.Circle((0, 0), 0.40, fc='white', edgecolor='black', linewidth=2)
ax2.add_artist(centre_circle)

ax2.set_title('(b) 图表分类占比', fontsize=16, fontweight='bold', pad=15)

# 子图 (c): 实验日志时间线（改进版）
ax3 = axes[1, 0]
ax3.set_xlim(0, 14)
ax3.set_ylim(0, 7)
ax3.axis('off')

timeline_events = [
    ('00:00', '实验开始', '#2E86AB'),
    ('00:05', '数据加载', '#E94F37'),
    ('00:10', '训练开始', '#E94F37'),
    ('01:00', 'Epoch 10', '#F39C12'),
    ('02:00', 'Epoch 20', '#F39C12'),
    ('10:00', '训练完成', '#44AF69'),
    ('10:05', '评估开始', '#E94F37'),
    ('10:10', '评估完成', '#44AF69'),
    ('10:15', '保存结果', '#95A5A6')
]

# 绘制时间线（分两行）
for i, (time, event, color) in enumerate(timeline_events):
    if i < 5:
        x = 1.5 + i * 2.5
        y = 5.5
    else:
        x = 1.5 + (i - 5) * 2.5
        y = 2.5
    
    # 绘制带阴影的圆形节点
    shadow_circle = plt.Circle((x + 0.2, y - 0.2), 0.5, facecolor='gray', 
                               edgecolor='none', alpha=0.3)
    ax3.add_patch(shadow_circle)
    
    circle = plt.Circle((x, y), 0.5, facecolor=color, edgecolor='black', 
                       linewidth=2.5, alpha=0.95, zorder=3)
    ax3.add_patch(circle)
    
    # 时间和事件文字
    ax3.text(x, y + 0.7, time, ha='center', va='bottom', 
            fontsize=11, fontweight='bold', color=text_color)
    ax3.text(x, y - 0.7, event, ha='center', va='top', 
            fontsize=10, color=text_color, weight='bold')
    
    # 连接线（除了第一个和最后一个）
    if i < len(timeline_events) - 1:
        if i == 4:  # 第一行最后一个连接到第二行第一个
            next_x = 1.5
            next_y = 2.5
        elif i >= 5:
            next_x = 1.5 + (i - 4) * 2.5
            next_y = 2.5
        else:
            next_x = 1.5 + (i + 1) * 2.5
            next_y = 5.5
        
        ax3.plot([x, next_x], [y, next_y], 
                'k-', linewidth=2, alpha=0.6, zorder=2)

ax3.set_title('(c) 实验日志时间线', fontsize=16, fontweight='bold', pad=15)

# 子图 (d): 实验管理统计（改进版柱状图）
ax4 = axes[1, 1]

stats_categories = ['实验总数', '图表总数', '模型文件', '日志条目']
stats_values = [15, 45, 30, 500]
stats_colors = ['#E94F37', '#F39C12', '#44AF69', '#2E86AB']

x = np.arange(len(stats_categories))
bars = ax4.bar(x, stats_values, color=stats_colors, edgecolor='black', 
              linewidth=2.5, alpha=0.95, width=0.6)

# 添加数值标签（更大更清晰）
for bar, value in zip(bars, stats_values):
    height = bar.get_height()
    ax4.annotate(f'{value}',
               xy=(bar.get_x() + bar.get_width() / 2, height),
               xytext=(0, 8),
               textcoords='offset points',
               ha='center', va='bottom', 
               fontsize=14, fontweight='bold', color=text_color)

ax4.set_ylabel('数量', fontsize=14, fontweight='bold')
ax4.set_title('(d) 实验管理统计', fontsize=16, fontweight='bold', pad=15)
ax4.set_xticks(x)
ax4.set_xticklabels(stats_categories, fontsize=12, fontweight='bold')
ax4.set_ylim(0, 600)
ax4.grid(True, alpha=0.3, linestyle='--', axis='y', linewidth=1.5)
ax4.set_axisbelow(True)

fig.suptitle('图 6-5 实验结果管理总览图', fontsize=22, fontweight='bold', y=0.98)

plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'figure_6_5_management_overview_optimized.png'), 
           dpi=300, bbox_inches='tight')
plt.close()
print("✓ 图 6-5 优化版已保存")

print("\n" + "=" * 80)
print("所有图表优化完成！")
print("=" * 80)
print(f"\n输出目录：{os.path.abspath(output_dir)}")
print("\n优化的图表列表：")
print("  - figure_6_1_directory_structure_optimized.png (目录结构图优化版)")
print("  - figure_6_3_logging_workflow_optimized.png (流程图优化版)")
print("  - figure_6_4_naming_convention_optimized.png (命名规范优化版)")
print("  - figure_6_5_management_overview_optimized.png (管理总览优化版)")
print("\n优化内容：")
print("  ✓ 增大字体和字号，提高可读性")
print("  ✓ 优化配色方案，使用更鲜明的颜色")
print("  ✓ 改进布局，增加元素间距")
print("  ✓ 加粗边框和线条，增强视觉对比")
print("  ✓ 添加阴影效果，增强立体感")
print("  ✓ 优化文字标注位置和大小")
print("=" * 80)
