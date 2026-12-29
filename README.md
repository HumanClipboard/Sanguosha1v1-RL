## 这是什么

三国杀 1v1 强化学习，包含 **Rust 规则引擎**、**本地网页模拟器** 和  **PyTorch 强化学习训练代码**。

## 项目里有什么

- **Rust 规则引擎**（`engine/crates/`）：1v1 规则引擎（标准 161 张 / 无木牛 160 张牌堆），目前实现的武将不多。
- **本地网页模拟器**（`engine/frontend/`、`engine/src/sgs/`）：React + FastAPI 做的牌桌界面，支持人机对战、AI 观战和本地训练监控。
- **强化学习训练**（`model-src/sgs_rl/`）：PyTorch 实现的 1v1 自博弈 PPO + PFSP 训练。

## RL 架构简述

- **非对称 Actor-Critic**：Actor 只看公开信息和己方私有信息，Critic 训练时额外看对手暗牌和牌堆顶 8 张牌来稳住估值；推理时只用 Actor。
- **实体 Token + 关系 Transformer**：把玩家、牌、技能、合法动作等拆成 Token，用带关系偏置的 Transformer 直接给每个合法动作打分（Action-as-Token），默认 `typed` 模型约 493 万参数。
- **无状态记忆与辅助任务**：直接把最近 64 条公开事件编码进网络（不维护 RNN 隐状态，方便 PPO 打乱采样）；同时训练暗牌信念、公开价值估值和短期动态三个辅助头。
- **自博弈训练**：仅终局给胜/负/平（`+1/-1/0`）奖励，80% 最新模型镜像对打 + 20% 按 PFSP 抽历史快照对抗。

## 更多说明

- 完整 RL 架构设计：[DESIGN.md](DESIGN.md)
- 引擎编译与启动网页：[engine/README.md](engine/README.md)
- 训练参数、预设与评测：[model-src/README.md](model-src/README.md)
