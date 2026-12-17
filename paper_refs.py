"""
DreamerV3 (Nature 2025) 实验复现论文参考文献列表（严格遵循 GB/T 7714 国标格式）。

【小白导读：近两年（2024–2026）世界模型必读经典论文导览】
- [1] DreamerV3 (Hafner et al., Nature 2025)：本文主复现论文！2025 年 Nature 正刊里程碑，
      通过离散 Unimix 潜状态、Symlog/Two-Hot 分布回归与 5%-95% 百分位归一化实现全领域尺度不变控制。
- [2]-[4] PlaNet (2019), DreamerV1 (2020), DreamerV2 (2021)：DreamerV3 的三代前身演变脉络。
- [18] TD-MPC2 (Hansen et al., ICLR 2024)：无解码器隐式世界模型代表作，也采用了 Two-Hot 价值估计。
- [19] DIAMOND (Alonso et al., NeurIPS 2024)：扩散模型生成视觉世界模型代表作。
- [20] Genie (Bruce et al., ICML 2024)：大规模无监督生成交互式世界模型。
- [21]-[22] V-JEPA (TMLR 2024) & DINO-WM (ICML 2025)：LeCun 等提出的抽象特征预测无解码世界模型。
- [24] Mamba (Gu & Dao, COLM 2024) & [25] R2I (Samsami et al., ICLR 2024)：长程状态空间记忆在世界模型中的新探索。
"""

REFERENCES = [
    "[1] Hafner D, Pasukonis J, Ba J, Lillicrap T. Mastering diverse control tasks through world models[J]. Nature, 2025, 640(8059): 647–653.",
    "[2] Hafner D, Lillicrap T, Fischer I, Villegas R, Ha D, Lee H, Davidson J. Learning latent dynamics for planning from pixels[C]// Proceedings of the 36th International Conference on Machine Learning (ICML). PMLR, 2019: 2555–2565.",
    "[3] Hafner D, Lillicrap T, Ba J, Norouzi M. Dream to control: Learning behaviors by latent imagination[C]// International Conference on Learning Representations (ICLR). 2020.",
    "[4] Hafner D, Lillicrap T, Norouzi M, Ba J. Mastering Atari with discrete world models[C]// International Conference on Learning Representations (ICLR). 2021.",
    "[5] Ha D, Schmidhuber J. Recurrent world models facilitate policy evolution[C]// Advances in Neural Information Processing Systems (NeurIPS). 2018, 31: 2450–2462.",
    "[6] Sutton R S. Dyna, an integrated architecture for learning, planning, and reacting[J]. ACM SIGART Bulletin, 1991, 2(4): 160–163.",
    "[7] Sutton R S, Barto A G. Reinforcement learning: An introduction[M]. 2nd ed. Cambridge: MIT Press, 2018.",
    "[8] Chua K, Calandra R, McAllister R, Levine S. Deep reinforcement learning in a handful of trials using probabilistic dynamics models[C]// Advances in Neural Information Processing Systems (NeurIPS). 2018, 31: 4754–4765.",
    "[9] Janner M, Fu J, Zhang M, Levine S. When to trust your model: Model-based policy optimization[C]// Advances in Neural Information Processing Systems (NeurIPS). 2019, 32: 12519–12530.",
    "[10] Kingma D P, Welling M. Auto-encoding variational Bayes[C]// International Conference on Learning Representations (ICLR). 2014.",
    "[11] Bengio Y, Léonard N, Courville A. Estimating or propagating gradients through stochastic neurons for conditional computation[J]. arXiv preprint arXiv:1308.3432, 2013.",
    "[12] Zhang B, Sennrich R. Root mean square layer normalization[C]// Advances in Neural Information Processing Systems (NeurIPS). 2019, 32: 12360–12371.",
    "[13] Cho K, van Merriënboer B, Gulcehre C, Bahdanau D, Bougares F, Schwenk H, Bengio Y. Learning phrase representations using RNN encoder–decoder for statistical machine translation[C]// EMNLP. 2014: 1724–1734.",
    "[14] Schulman J, Wolski F, Dhariwal P, Radford A, Klimov O. Proximal policy optimization algorithms[J]. arXiv preprint arXiv:1707.06347, 2017.",
    "[15] Haarnoja T, Zhou A, Abbeel P, Levine S. Soft actor-critic: Off-policy maximum entropy deep reinforcement learning with a stochastic actor[C]// ICML. PMLR, 2018: 1861–1870.",
    "[16] Schulman J, Moritz P, Levine S, Jordan M, Abbeel P. High-dimensional continuous control using generalized advantage estimation[C]// ICLR. 2016.",
    "[17] Micheli V, Alonso E, Fleuret F. Transformers are sample-efficient world models[C]// ICLR. 2023.",
    "[18] Hansen N, Su H, Wang X. TD-MPC2: Scalable, robust world models for continuous control[C]// International Conference on Learning Representations (ICLR). 2024.",
    "[19] Alonso E, Jelley A, Micheli V, Kanervisto A, Storkey A, Pearce T, Fleuret F. Diffusion for world modeling: Visual details matter in Atari[C]// Advances in Neural Information Processing Systems (NeurIPS). 2024, 37.",
    "[20] Bruce J, Dennis M D, Edwards A, Parker-Holder J, Shi Y, Hughes E, et al. Genie: Generative interactive environments[C]// ICML. PMLR, 2024.",
    "[21] Bardes A, Garrido Q, Ponce J, Chen X, Rabbat M, LeCun Y, Assran M, Ballas N. Revisiting feature prediction for learning visual representations from video[J]. Transactions on Machine Learning Research (TMLR), 2024.",
    "[22] Zhou G, Pan H, LeCun Y, Pinto L. DINO-WM: World models on pre-trained visual features enable zero-shot planning[C]// ICML. PMLR, 2025.",
    "[23] Wu P, Escontrela A, Hafner D, Abbeel P, Goldberg K. DayDreamer: World models for physical robot learning[C]// CoRL. PMLR, 2023: 2226–2240.",
    "[24] Gu A, Dao T. Mamba: Linear-time sequence modeling with selective state spaces[C]// First Conference on Language Modeling (COLM). 2024.",
    "[25] Samsami M R, Zholus A, Rajendran J, Chandar S. Mastering memory tasks with world models[C]// International Conference on Learning Representations (ICLR). 2024.",
    "[26] Moerland T M, Broekens J, Plaat A, Jonker C M. Model-based reinforcement learning: A survey[J]. Foundations and Trends in Machine Learning, 2023, 16(1): 1–118.",
    "[27] Towers M, Kwiatkowski A, Terry J, et al. Gymnasium: A standard interface for reinforcement learning environments[J]. arXiv preprint arXiv:2407.17032, 2024.",
]
