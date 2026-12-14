# Dreamer-RSSM 世界模型实验复现代码库

本项目为研究生课程论文《基于循环状态空间模型（RSSM）的潜在世界模型实验复现与动力学泛化分析》的完整可复现 PyTorch 代码库，涵盖核心算法实现、架构与超参数消融实验、主流基线对比、学术图表绘制与 Word 论文自动化生成。

## 目录结构

```text
rssm_world_model/
├── envs.py                 # Pendulum-v1 (MDP) 与 POMDP-Pendulum (隐藏角速度 + 传感器/过程噪声) 环境封装
├── rssm.py                 # RSSM 世界模型核心实现 (完整 RSSM / Det-RNN / Stoch-SSM 消融 + KL 平衡 + 潜空间想象 Actor-Critic)
├── baselines.py            # 对比基线实现 (SAC, PPO, 单步前馈世界模型 MLP-MBRL)
├── run_experiments.py      # 多随机种子实验调度主脚本 (双核并行, 自动保存全部 JSON 日志)
├── plot_diagrams.py        # 生成架构与原理示意图 (图 1-4, 300 DPI)
├── plot_results.py         # 基于真实实验结果 JSON 绘制实验曲线与可视化图 (图 5-11, 300 DPI)
├── render_equations.py     # 渲染 STIX LaTeX 数学公式 (式 (1)-(10))
├── docx_helpers.py         # 严格保留研究生课程论文 Word 模板排版与三线表的工具函数
├── paper_refs.py           # GB/T 7714 格式参考文献列表
├── build_paper.py          # 一键生成完整 Word 课程论文 (.docx)
├── figures/                # 生成的全部高清论文插图 (图 1-11)
├── equations/              # 渲染的全部公式图片
└── results/
    └── experiment_results.json  # 完整多随机种子实验日志与评估指标
```

## 快速复现运行

```bash
# 1. 运行完整多随机种子实验 (CPU 约 10-15 分钟, 结果保存至 results/experiment_results.json)
python3 run_experiments.py

# 2. 绘制原理图, 实验图与公式
python3 plot_diagrams.py
python3 plot_results.py
python3 render_equations.py

# 3. 依据真实实验结果一键生成 Word 课程论文
python3 build_paper.py
```

## 后续向硕士毕业论文延伸建议

本代码库采用高度模块化设计，后续只需替换或扩展单个模块即可直接开展硕士学位论文创新工作：
1. **时序骨干升级**：将 `rssm.py` 中 `RSSMWorldModel.gru` 替换为轻量级状态空间模型（Mamba）或因果 Transformer，缓解长步长开环想象中的复合误差漂移；
2. **不确定性感知安全控制**：构建多头集成先验（Ensemble Prior）估计认知不确定性，在潜在想象中对高不确定区域施加悲观惩罚，应用于机器人避障或自动驾驶决策；
3. **无像素重建表征学习（JEPA 思路）**：结合对比预测编码或冻结视觉特征（如 DINOv2），在复杂视觉背景干扰下仅在抽象特征空间进行动力学预测与规划。
