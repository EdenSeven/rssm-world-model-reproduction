# DreamerV3 (Nature 2025) 世界模型实验复现代码库

本项目为基于 **Nature 2025** 顶刊论文 *Mastering diverse control tasks through world models*（Hafner et al., Nature, 2025, 640: 647–653）的完整可复现 PyTorch 代码库，涵盖 **DreamerV3 五大核心机制**、与前代 DreamerV2 及主流基线（SAC / PPO / MLP-MBRL）的多随机种子横向对比、核心组件消融、100 倍奖励尺度不变性验证、高清学术图表绘制与 Word 课程论文自动化生成。

所有 Python 源码均配备面向**世界模型初学者**的详细中文逐模块/逐公式注释。

## 核心复现特性（DreamerV3, Nature 2025）

1. **Symlog / Symexp 双向对数压缩**：消除观测与奖励幅值差异，告别手工调参 `reward_scale`；
2. **Two-Hot Symexp 分布回归**：奖励预测头与 Critic 均基于 41 个 Symlog 刻度桶的交叉熵分布回归，免疫尺度爆炸；
3. **Unimix 离散分类潜状态 + 直通梯度（STE）**：8×8 离散分类潜变量配合 1% 均匀混合防止坍塌，并通过直通估计器透传梯度；
4. **Free Bits (1.0 nat) + 非对称 KL（1.0 : 0.1）+ RMSNorm/SiLU**：稳定平衡动力学先验与表征后验；
5. **5%–95% 百分位 EMA 回报归一化**：按想象回报分位距 $S = \max(1, P_{95} - P_5)$ 自适应缩放 Actor 优势信号，使固定超参数同时通吃 **MDP**、**POMDP** 与 **Scale-100×**。

## 目录结构

```text
rssm-world-model-reproduction/
├── envs.py                 # Pendulum 三基准封装：MDP（全观测）、POMDP（隐藏角速度 + 含噪）、Scale-100x（100 倍奖励缩放）
├── rssm.py                 # DreamerV3 (Nature 2025) 核心实现 + 一键消融开关（Two-Hot / Unimix-Cat / PercNorm）
├── baselines.py            # 对比基线（SAC、PPO、单步前馈世界模型 MLP-MBRL）
├── quick_demo.py           # 单随机种子 1 分钟快速体验脚本（支持 --mode mdp/pomdp/scale100）
├── run_experiments.py      # 81 任务多随机种子实验并行调度主脚本（自动写入 results/experiment_results.json）
├── plot_diagrams.py        # 生成原理与架构示意图（图 1–4，300 DPI）
├── plot_results.py         # 基于真实实验结果 JSON 绘制曲线与消融图（图 5–11，300 DPI）
├── render_equations.py     # 渲染 STIX LaTeX 数学公式（式 (1)–(10)）
├── docx_helpers.py         # 严格保留研究生课程论文 Word 模板排版与三线表的工具函数
├── paper_refs.py           # GB/T 7714 格式参考文献列表（含 2024–2026 前沿世界模型文献）
├── build_paper.py          # 依据真实实验 JSON 一键生成完整 Word 课程论文（.docx）
├── figures/                # 生成的全部高清论文插图（图 1–11）
├── equations/              # 渲染的全部公式图片（式 1–10）
└── results/
    └── experiment_results.json  # 完整多随机种子实验日志与评估指标
```

## 快速复现运行

```powershell
# 激活虚拟环境
.\.venv\Scripts\Activate.ps1

# 0. 单种子快速体验（MDP / POMDP / Scale-100x）
python quick_demo.py --mode scale100 --episodes 55

# 1. 运行完整 81 任务多随机种子实验（8 进程并行，结果保存至 results/experiment_results.json）
python run_experiments.py --fresh --workers 8

# 2. 绘制原理图、实验图与公式
python render_equations.py
python plot_diagrams.py
python plot_results.py

# 3. 依据真实实验结果一键生成 Word 课程论文
python build_paper.py
```
