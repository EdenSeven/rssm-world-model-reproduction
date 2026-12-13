"""
论文参考文献列表（严格遵循 GB/T 7714 国标引文格式）。

【小白导读：如果以后想顺着读世界模型的经典论文，推荐按这里的前几篇顺序看】
- [1] World Models (Ha & Schmidhuber, 2018)：世界模型开山之作，首次提出“在梦里进化控制策略”
- [2] PlaNet (Hafner et al., 2019)：首次提出 RSSM（确定性 h_t + 随机 z_t）架构
- [3] DreamerV1 (Hafner et al., 2020)：提出潜空间想象 Actor-Critic（本项目复现的核心底座）
- [4] DreamerV2 (Hafner et al., 2021)：提出 KL Balancing（本项目采用的 KL 平衡技巧）
- [5] DreamerV3 (Hafner et al., 2025, Nature)：跨领域通用世界模型
- [16] PPO & [17] SAC：本项目的两大无模型强化学习基线论文
- [19]-[26]：新一代 Transformer/扩散/JEPA 世界模型前沿进展（IRIS, DIAMOND, Genie, V-JEPA, DINO-WM）
"""

REFERENCES = [
    "[1] Ha D, Schmidhuber J. Recurrent world models facilitate policy evolution[C]// Advances in Neural Information Processing Systems (NeurIPS). 2018, 31: 2450–2462.",
    "[2] Hafner D, Lillicrap T, Fischer I, Villegas R, Ha D, Lee H, Davidson J. Learning latent dynamics for planning from pixels[C]// Proceedings of the 36th International Conference on Machine Learning (ICML). PMLR, 2019: 2555–2565.",
    "[3] Hafner D, Lillicrap T, Ba J, Norouzi M. Dream to control: Learning behaviors by latent imagination[C]// International Conference on Learning Representations (ICLR). 2020.",
    "[4] Hafner D, Lillicrap T, Norouzi M, Ba J. Mastering Atari with discrete world models[C]// International Conference on Learning Representations (ICLR). 2021.",
    "[5] Hafner D, Pasukonis J, Ba J, Lillicrap T. Mastering diverse control tasks through world models[J]. Nature, 2025, 640: 647–653.",
    "[6] Sutton R S. Dyna, an integrated architecture for learning, planning, and reacting[J]. ACM SIGART Bulletin, 1991, 2(4): 160–163.",
    "[7] Sutton R S, Barto A G. Reinforcement learning: An introduction[M]. 2nd ed. Cambridge: MIT Press, 2018.",
    "[8] Deisenroth M P, Rasmussen C E. PILCO: A model-based and data-efficient approach to policy search[C]// Proceedings of the 28th International Conference on Machine Learning (ICML). 2011: 465–472.",
    "[9] Chua K, Calandra R, McAllister R, Levine S. Deep reinforcement learning in a handful of trials using probabilistic dynamics models[C]// Advances in Neural Information Processing Systems (NeurIPS). 2018, 31: 4754–4765.",
    "[10] Janner M, Fu J, Zhang M, Levine S. When to trust your model: Model-based policy optimization[C]// Advances in Neural Information Processing Systems (NeurIPS). 2019, 32: 12519–12530.",
    "[11] Kingma D P, Welling M. Auto-encoding variational Bayes[C]// International Conference on Learning Representations (ICLR). 2014.",
    "[12] Chung J, Kastner K, Dinh L, Goel K, Courville A C, Bengio Y. A recurrent latent variable model for sequential data[C]// Advances in Neural Information Processing Systems (NeurIPS). 2015, 28: 2980–2988.",
    "[13] Karl M, Soelch M, Bayer J, van der Smagt P. Deep variational Bayes filters: Unsupervised learning of state space models from raw data[C]// International Conference on Learning Representations (ICLR). 2017.",
    "[14] Krishnan R, Shalit U, Sontag D. Structured inference networks for nonlinear state space models[C]// Proceedings of the AAAI Conference on Artificial Intelligence. 2017, 31(1): 2101–2109.",
    "[15] Cho K, van Merriënboer B, Gulcehre C, Bahdanau D, Bougares F, Schwenk H, Bengio Y. Learning phrase representations using RNN encoder–decoder for statistical machine translation[C]// Proceedings of the 2014 Conference on Empirical Methods in Natural Language Processing (EMNLP). 2014: 1724–1734.",
    "[16] Schulman J, Wolski F, Dhariwal P, Radford A, Klimov O. Proximal policy optimization algorithms[J]. arXiv preprint arXiv:1707.06347, 2017.",
    "[17] Haarnoja T, Zhou A, Abbeel P, Levine S. Soft actor-critic: Off-policy maximum entropy deep reinforcement learning with a stochastic actor[C]// Proceedings of the 35th International Conference on Machine Learning (ICML). PMLR, 2018: 1861–1870.",
    "[18] Schulman J, Moritz P, Levine S, Jordan M, Abbeel P. High-dimensional continuous control using generalized advantage estimation[C]// International Conference on Learning Representations (ICLR). 2016.",
    "[19] Micheli V, Alonso E, Fleuret F. Transformers are sample-efficient world models[C]// International Conference on Learning Representations (ICLR). 2023.",
    "[20] Robine J, Höftmann M, Uelwer T, Harmeling S. Transformer-based world models are happy with 100k interactions[C]// International Conference on Learning Representations (ICLR). 2023.",
    "[21] Alonso E, Jelley A, Micheli V, Kanervisto A, Storkey A, Pearce T, Fleuret F. Diffusion for world modeling: Visual details matter in Atari[C]// Advances in Neural Information Processing Systems (NeurIPS). 2024, 37.",
    "[22] Bruce J, Dennis M D, Edwards A, Parker-Holder J, Shi Y, Hughes E, Lai M, Mavalankar A, Steigerwald R, Apps C, et al. Genie: Generative interactive environments[C]// Proceedings of the 41st International Conference on Machine Learning (ICML). PMLR, 2024.",
    "[23] LeCun Y. A path towards autonomous machine intelligence[R]. OpenReview Preprint, 2022.",
    "[24] Bardes A, Garrido Q, Ponce J, Chen X, Rabbat M, LeCun Y, Assran M, Ballas N. Revisiting feature prediction for learning visual representations from video[J]. Transactions on Machine Learning Research (TMLR), 2024.",
    "[25] Hansen N, Su H, Wang X. TD-MPC2: Scalable, robust world models for continuous control[C]// International Conference on Learning Representations (ICLR). 2024.",
    "[26] Zhou G, Pan H, LeCun Y, Pinto L. DINO-WM: World models on pre-trained visual features enable zero-shot planning[C]// Proceedings of the 42nd International Conference on Machine Learning (ICML). PMLR, 2025.",
    "[27] Schrittwieser J, Antonoglou I, Hubert T, Simonyan K, Sifre L, Schmitt S, Guez A, Lockhart E, Hassabis D, Graepel T, et al. Mastering Atari, Go, chess and shogi by planning with a learned model[J]. Nature, 2020, 588(7839): 604–609.",
    "[28] Wu P, Escontrela A, Hafner D, Abbeel P, Goldberg K. DayDreamer: World models for physical robot learning[C]// Conference on Robot Learning (CoRL). PMLR, 2023: 2226–2240.",
    "[29] Gu A, Dao T. Mamba: Linear-time sequence modeling with selective state spaces[C]// First Conference on Language Modeling (COLM). 2024.",
    "[30] As Y, Usmanova I, Curi S, Krause A. Constrained policy optimization via Bayesian world models[C]// International Conference on Learning Representations (ICLR). 2022.",
    "[31] Moerland T M, Broekens J, Plaat A, Jonker C M. Model-based reinforcement learning: A survey[J]. Foundations and Trends in Machine Learning, 2023, 16(1): 1–118.",
    "[32] Towers M, Kwiatkowski A, Terry J, Balis J U, De Cola G, Deleu T, Goulão M, Kallinteris A, Krimmel M, KG A, et al. Gymnasium: A standard interface for reinforcement learning environments[J]. arXiv preprint arXiv:2407.17032, 2024.",
]
