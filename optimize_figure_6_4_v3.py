"""
重新优化图 6-4：改进布局和文字颜色

优化目标：
1. 重新设计布局，让文字与图形对应更好
2. 优化文字颜色，提高可读性
3. 使用更清晰的标注方式
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib import rcParams
from matplotlib.patches import Rectangle, FancyBboxPatch
import os

# 设置中文字体
rcParams['font.family'] = ['simhei', 'DejaVu Sans']
rcParams['axes.unicode_minus'] = False

# 创建输出目录
output_dir = 'results/figures/chapter6'
os.makedirs(output_dir, exist_ok=True)

print("=" * 80)
print("重新优化图 6-4：改进布局和文字颜色")
print("=" * 80)

# ==================== 全新布局设计 ====================
print("\n生成全新布局版图 6-4...")

fig, ax = plt.subplots(figsize=(20, 13))
ax.set_xlim(0, 20)
ax.set_ylim(0, 13)
ax.axis('off')

# 优化的配色方案
title_bg = '#34495E'      # 深灰色背景
title_text = '#FFFFFF'    # 白色文字
box1_color = '#E74C3C'    # 红色
box2_color = '#F39C12'    # 橙色
box3_color = '#27AE60'    # 绿色
box4_color = '#2980B9'    # 蓝色
text_dark = '#2C3E50'     # 深色文字
text_light = '#FFFFFF'    # 浅色文字
label_bg = '#ECF0F1'      # 浅灰背景

# 添加主标题
title_height = 1.2
title_y = 11.2
title_box = Rectangle((6, title_y), 8, title_height, 
                      facecolor=title_bg, edgecolor='black', 
                      linewidth=3, alpha=0.95)
ax.add_patch(title_box)
ax.text(10, title_y + title_height/2, '图表命名格式：{数据集}_{内容}_{版本}.png', 
       ha='center', va='center', fontsize=20, fontweight='bold', color=title_text)

# 示例数据 - 重新组织
examples = [
    ('coco_performance.png', 'COCO 数据集', '性能对比', '无版本', box1_color),
    ('nuswide_tc10_ablation_study.png', 'NUS-WIDE-TC10 数据集', '消融实验', '无版本', box2_color),
    ('mirflickr25k_parameter_analysis_v2.png', 'MIR-Flickr25K 数据集', '参数分析', '版本 2', box3_color),
    ('overall_performance_comparison_v3.png', '整体性能', '多维度对比', '版本 3', box4_color)
]

# 布局参数
box_width = 14
box_height = 1.0
start_y = 9.0
spacing = 2.0

for i, (filename, dataset, content, version, color) in enumerate(examples):
    y = start_y - i * spacing
    
    # 主文件名框（带阴影）
    shadow = Rectangle((3.2, y - 0.08), box_width, box_height, 
                      facecolor='gray', alpha=0.2, zorder=1)
    ax.add_patch(shadow)
    
    main_box = Rectangle((3, y), box_width, box_height, 
                        facecolor=color, edgecolor='black', 
                        linewidth=2.5, alpha=0.95, zorder=2)
    ax.add_patch(main_box)
    
    # 文件名文字（白色，加粗）
    ax.text(10, y + box_height/2, filename, ha='center', va='center', 
           fontsize=15, fontweight='bold', color=text_light)
    
    # 分解标注 - 使用垂直对齐线
    label_y = y - 0.7
    
    # 垂直对齐虚线
    ax.plot([5.5, 5.5], [y, label_y], 'k--', linewidth=1.5, alpha=0.4)
    ax.plot([10, 10], [y, label_y], 'k--', linewidth=1.5, alpha=0.4)
    ax.plot([14.5, 14.5], [y, label_y], 'k--', linewidth=1.5, alpha=0.4)
    
    # 标注框（白色背景，彩色边框和文字）
    # 数据集标注
    dataset_box = FancyBboxPatch((5.5 - 1.2, label_y - 0.25), 2.4, 0.5,
                                  boxstyle='round,pad=0.3',
                                  facecolor=label_bg, edgecolor=color,
                                  linewidth=2, alpha=0.95, zorder=3)
    ax.add_patch(dataset_box)
    ax.text(5.5, label_y, dataset, ha='center', va='center',
           fontsize=11, fontweight='bold', color=color)
    
    # 内容标注
    content_box = FancyBboxPatch((10 - 1.2, label_y - 0.25), 2.4, 0.5,
                                  boxstyle='round,pad=0.3',
                                  facecolor=label_bg, edgecolor=color,
                                  linewidth=2, alpha=0.95, zorder=3)
    ax.add_patch(content_box)
    ax.text(10, label_y, content, ha='center', va='center',
           fontsize=11, fontweight='bold', color=color)
    
    # 版本标注
    version_box = FancyBboxPatch((14.5 - 1.2, label_y - 0.25), 2.4, 0.5,
                                  boxstyle='round,pad=0.3',
                                  facecolor=label_bg, edgecolor=color,
                                  linewidth=2, alpha=0.95, zorder=3)
    ax.add_patch(version_box)
    ax.text(14.5, label_y, version, ha='center', va='center',
           fontsize=11, fontweight='bold', color=color)
    
    # 右侧类别标签
    category_x = 18
    category_box = Rectangle((category_x - 1.5, y + 0.1), 3, 0.8, 
                            facecolor=color, edgecolor='black', 
                            linewidth=2, alpha=0.95, zorder=2)
    ax.add_patch(category_box)
    ax.text(category_x, y + 0.5, '类别', ha='center', va='center', 
           fontsize=10, fontweight='bold', color=text_light, alpha=0.9)

# 添加顶部说明文字（在三条虚线上方）
top_label_y = start_y + 0.4
ax.text(5.5, top_label_y, '{数据集}', ha='center', va='bottom',
       fontsize=13, fontweight='bold', color=box1_color)
ax.text(10, top_label_y, '{内容}', ha='center', va='bottom',
       fontsize=13, fontweight='bold', color=box2_color)
ax.text(14.5, top_label_y, '{版本}', ha='center', va='bottom',
       fontsize=13, fontweight='bold', color=box3_color)

# 添加底部说明
footer_height = 0.9
footer_y = 1.0
footer_box = Rectangle((7, footer_y), 6, footer_height, 
                      facecolor='#F1C40F', edgecolor='black', 
                      linewidth=3, alpha=0.95)
ax.add_patch(footer_box)
ax.text(10, footer_y + footer_height/2, '命名规范：清晰、一致、可追溯', 
       ha='center', va='center', fontsize=17, fontweight='bold', color=text_dark)

# 添加图例（左侧）
legend_x = 1
legend_y = 4
legend_title = '图例说明'
ax.text(legend_x + 1.5, legend_y + 2.5, legend_title, 
       ha='center', va='center', fontsize=14, fontweight='bold', color=text_dark)

legend_items = [
    (box1_color, '性能对比类'),
    (box2_color, '消融实验类'),
    (box3_color, '参数分析类'),
    (box4_color, '综合对比类')
]

for i, (color, label) in enumerate(legend_items):
    ly = legend_y + 2.0 - i * 0.65
    # 颜色块
    color_box = Rectangle((legend_x, ly - 0.25), 0.7, 0.5, 
                         facecolor=color, edgecolor='black', 
                         linewidth=2, alpha=0.95)
    ax.add_patch(color_box)
    # 文字
    ax.text(legend_x + 1.0, ly, label, ha='left', va='center', 
           fontsize=12, color=text_dark, fontweight='bold')

# 添加标题
ax.set_title('图 6-4 图表命名规范示意图', fontsize=22, fontweight='bold', pad=30, y=1.02)

plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'figure_6_4_naming_convention_v3.png'), 
           dpi=300, bbox_inches='tight')
plt.close()
print("✓ 新布局版图 6-4 已保存")

print("\n" + "=" * 80)
print("图 6-4 重新优化完成！")
print("=" * 80)
print(f"\n输出目录：{os.path.abspath(output_dir)}")
print("\n优化内容：")
print("  ✓ 重新设计布局，文字与图形对应更清晰")
print("  ✓ 添加顶部说明文字（{数据集}、{内容}、{版本}）")
print("  ✓ 使用垂直虚线对齐标注")
print("  ✓ 优化文字颜色（白色文件名 + 彩色标注）")
print("  ✓ 标注框使用白色背景 + 彩色边框")
print("  ✓ 增大字体和间距")
print("  ✓ 图例重新设计")
print("=" * 80)
