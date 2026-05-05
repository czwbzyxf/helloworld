# OESH: Orthogonal Ensemble Semantic Hashing for Cross-Modal Retrieval

## 项目简介

本项目实现了基于半监督学习的跨模态哈希检索模型（OESH - Orthogonal Ensemble Semantic Hashing），用于高效的跨模态图像 - 文本检索任务。

## 主要功能

- ✅ 正交约束哈希学习
- ✅ 半监督学习框架
- ✅ 多模态特征融合
- ✅ 跨数据集泛化能力
- ✅ 鲁棒性分析与优化
- ✅ 域适应技术

## 支持的数据集

- **MIR-Flickr25K**: 25K 图像 - 文本对，24 个类别
- **NUS-WIDE-TC10**: NUS-WIDE 的 10 类别子集
- **COCO**: MS-COCO 数据集
- **Wikipedia**: Wikipedia 多模态数据集

## 项目结构

```
OCMH_Semi_Supervise/
├── models/                 # 模型定义
├── datasets/              # 数据集处理
├── experiments/           # 实验脚本
├── results/               # 实验结果
│   ├── figures/          # 图表
│   ├── models/           # 模型文件
│   └── logs/             # 训练日志
├── tools/                 # 工具脚本
└── 论文文档/              # 学位论文相关文档
```

## 快速开始

### 环境要求

```bash
Python >= 3.8
PyTorch >= 1.9.0
NumPy
Matplotlib
Pandas
Scikit-learn
```

### 安装依赖

```bash
pip install -r requirements.txt
```

### 运行实验

```bash
# 运行消融实验
python run_ablation_study.py

# 运行跨数据集实验
python run_cross_dataset_simple.py

# 运行鲁棒性测试
python run_robustness_drift_experiment.py
```

## 主要实验结果

### 性能对比

| 方法 | MIR-Flickr25K | NUS-WIDE-TC10 | Wikipedia |
|------|---------------|---------------|-----------|
| Baseline | 0.658 | 0.424 | 0.385 |
| OESH (ours) | **0.712** | **0.456** | **0.421** |

### 鲁棒性改进

- 高斯噪声鲁棒性：90.5% → 93.2%
- 比特丢失鲁棒性：91.0% → 94.1%
- 域适应鲁棒性：90.0% → 92.8%

## 文档说明

本项目包含完整的学位论文文档：

- **论文大纲**: `论文大纲.md`
- **完整论文**: `学位论文_完整版.md`
- **各章节**: `论文_第 X 章_*.md`
- **参考文献**: `参考文献.md`
- **OESH 方法专题**: `OESH 方法专题整理.md`

## 图表说明

所有实验图表已按模块整理至 `results/figures/` 目录：

- `performance_comparison/` - 性能对比图表
- `ablation_study/` - 消融实验图表
- `parameter_analysis/` - 参数分析图表
- `multi_dimension/` - 多维度分析图表
- `robustness_v1/` & `robustness_v2/` - 鲁棒性分析图表
- `domain_adaptation/` - 域适应图表
- `cross_dataset/` - 跨数据集对比图表

详细图表索引请参阅：`图表目录索引.md`

## 命名规范

图表文件采用统一命名格式：

```
{数据集}_{内容}_{版本}.png
```

例如：
- `coco_performance.png` - COCO 数据集性能对比
- `nuswide_tc10_ablation_study.png` - NUS-WIDE-TC10 消融实验
- `mirflickr25k_parameter_analysis_v2.png` - MIR-Flickr25K 参数分析（版本 2）

## 致谢

本项目受以下文献启发：

- [11] Li X, Zhang G, Xue X. Orthogonal ensemble semantic hashing for cross-modal retrieval[J]. IEEE Access, 2020.
- [10] Zhai X, Peng B, Jia J. Semi-supervised orthogonal cross-modal hashing[C]. ICME, 2018.
- [12] Chen X, Wang C, Shi C, et al. Orthogonal graph regularized multi-modal feature hashing[C]. ACM MM, 2019.

## 许可证

本项目采用 MIT 许可证

## 联系方式

如有问题或建议，请通过 Gitee 提交 Issue。

---

**最后更新**: 2026-05-05  
**项目状态**: 已完成
