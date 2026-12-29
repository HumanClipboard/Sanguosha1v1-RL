# 三国杀 1v1 强化学习训练

实现依据为 [DESIGN.md](../DESIGN.md)。模型和训练器位于 `sgs_rl/`。训练命令只使用当前机器上的引擎和显卡，不需要 SSH、远端账户或网页服务。

## 固定武将对局

4090 服务器把原白板实验 `blank4_typed_4090` 第 306 轮保存在 `engine/runs/base/`，演武台模型名为 `base@306`。每组固定武将搭配使用独立的新实验名。新开 `typed` 固定对局时，训练器从 `runs/base/state.pt` 继承 Actor、Critic 和辅助头，重新初始化优化器、历史池和牌局。不要续训或覆盖基模。

显式 `--warm-start` 优先，`--resume` 恢复对应实验。多武将池、其他架构和没有 `runs/base/` 目录的环境保留原初始化方式。若目录存在但缺少完整断点，自动加载会报错。新实验的 `warm_start.json` 记录加载来源。

## 打开 4090 训练监控

在项目根目录双击 [一键启动网页.bat](../一键启动网页.bat)。脚本会启动本机演武台并打开默认浏览器，已有同模式服务时直接复用。默认地址为 [本机训练监控](http://127.0.0.1:8000/#monitor)，端口被其他程序占用时会顺延至 8001–8009。保持服务窗口打开，按 Ctrl+C 关闭本机服务。启动和关闭网页均不会启动、暂停或重置训练。

服务器实验 `sunquan_vs_yingzi4_4090` 从 `blank4_typed_4090` 第 306 轮的完整断点热启动。标孙权（`sunquan`）与 4 血英姿（`yingzi4`）共用一个 Actor，随机先后手。沿用 160 张无木牛牌堆、1,024 桌、每轮 49,152 个目标决策、两遍 PPO 和 2,048 的逻辑批量。新实验沿用原计划剩余的约 21.70 小时，训练轮次从 0 重新计数。迁移来源保存在实验目录的 `warm_start.json`。

标孙权使用标准版制衡，每个出牌阶段限一次，弃置至少一张手牌或装备区的牌，摸等量牌。当前 1v1 没有主公身份，未启用主公技救援。4 血英姿在摸牌阶段可选择额外摸一张，不改变手牌上限。两者目前都使用白板图，孙权的图可在 [名册](../engine/crates/engine/src/heroes.json) 中替换。

服务器新旧版本共用实验目录和 GPU 锁，保留白板断点与原引擎。网页的「暂停」会等待当前轮保存完成，「原参数续训」沿用对应版本。训练结束不自动关闭或释放租用实例。

监控页默认显示正在运行的实验。对历史策略的胜率汇总当前模型在两种角色上的有效对局，对手从快照池抽样。自博弈先手胜率统计同一模型执双方时的先手优势。冻结评测使用固定锚点和种子，适合在同一锚点内比较轮次。训练耗时中的引擎时间已计入采集，等待编码已计入 PPO 更新。参见 [实测记录](VALIDATION.md)。

根目录的登录文件和已校验的主机指纹仅供本机网关使用，网页不会拿到登录信息。保留 `engine/.codex_tmp/rl4090_known_hosts`。命令行等价入口为 `.\engine\sgs.ps1 open-4090`。只启动服务、不打开浏览器可使用 `.\engine\sgs.ps1 web-4090`。

## Windows 快速开始

在项目根目录打开 PowerShell。启动脚本沿用 `SGS_PYTHON` 指定的解释器。没有指定时优先使用原工程的 `myConda`，再回退到 PATH 里的 Python。当前工作区已编译两套 Windows CPython 3.11 扩展。

```powershell
# 本地契约、梯度、恢复和真实对局测试
.\engine\sgs.ps1 rl-test

# 小模型先训练 1 轮，再从第 1 轮续跑 1 轮
.\engine\sgs.ps1 train quickstart --preset smoke --device cpu --limit 1
.\engine\sgs.ps1 train quickstart --device cpu --resume --limit 1

# 比较导出的策略与其第 0 轮快照。每个种子交换先后手
.\engine\sgs.ps1 eval .\engine\runs\quickstart\policy.pt .\engine\runs\quickstart\pool\0.pt --pairs 8
```

新实验必须使用新名称。名称只接受 1 到 56 位英文字母、数字、下划线和短横线。`--limit N` 表示本次再跑 N 轮，达到轮数后状态为 `paused`。不指定轮数时，`smoke` 默认跑 1 轮，正式配置按计划时长运行，默认 24 小时。运行中在实验目录创建空文件 `pause`，训练器会在当前轮保存后退出。

## 训练配置

| 预设 | 维度 | 头数 | Actor 层数 | Critic 层数 | 用途 |
| --- | ---: | ---: | ---: | ---: | --- |
| `typed` | 128 | 4 | 4 | 3 | 新训练默认，4,932,733 参数，每类 Token 独立 Mixer，主干 FFN 为 4d |
| `compact` | 128 | 4 | 4 | 3 | 旧版约 348 万参数，同一网络内共享 Mixer，主干 FFN 为 4d |
| `v1-base` | 192 | 6 | 6 | 4 | 原主力训练，约 1,422 万参数 |
| `v1-fast` | 128 | 4 | 4 | 3 | 旧版轻量网络，约 585 万参数，独立 Mixer，主干 FFN 为 8d |
| `smoke` | 64 | 4 | 2 | 3 | 本地流程验证，8 桌、128 步 |

```powershell
# 从本机已有的 typed 白板完整断点迁移，使用新实验名
.\engine\sgs.ps1 train skills_from_blank --preset typed --hero sunquan --rival yingzi4 --deck no-muniu --warm-start .\engine\runs\typed_mirror\state.pt --device cuda --limit 1

# 复现 4090 的白板对战配置，使用新实验名
.\engine\sgs.ps1 train typed_mirror --preset typed --hero blank4 --rival blank4 --device cuda --limit 3

# 固定武将，160 张无木牛牌堆
.\engine\sgs.ps1 train fixed --preset v1-fast --hero shenganning --rival wuluxun --deck no-muniu --limit 1

# 全武将随机配对，含镜像，完整 161 张牌堆
.\engine\sgs.ps1 train joint --preset v1-base --heroes all --deck standard --limit 1

# 指定子集，双方都从同一个池子采样
.\engine\sgs.ps1 train subset --preset v1-fast --heroes "sunjian,shenganning,wuzhugeliang" --limit 1

# 双方均为 4 血白板，本机短测一轮
.\engine\sgs.ps1 train mirror --preset smoke --hero blank4 --rival blank4 --limit 1

# 孙坚对 8 血可调白板
.\engine\sgs.ps1 train blank8 --hero sunjian --hp 8 --limit 1

# 在有限显存下拆分梯度计算。逻辑批量仍为 256
.\engine\sgs.ps1 train small --preset v1-fast --heroes all --tables 32 --budget 1024 --batch 256 --micro-batch 16 --limit 1
```

- 支持 `--config PATH` 读取 JSON。优先级从高到低为命令行显式参数、JSON、预设、引擎的 `Settings`。没有配置文件和预设时使用 `typed`。仅传入配置文件时沿用旧版字段默认值，避免旧实验误用新结构。使用部分 JSON 覆盖独立 Mixer 预设时请同时传入 `--preset typed`。查看全部命令行选项可运行 `.\engine\sgs.ps1 train --help`。
- 未指定对手时，正式配置使用引擎的孙坚对白板体力课程。指定 `--rival` 后使用该武将的初始体力。白板课程只有正向候选的有效胜率参与升降档，截断超过 5% 时维持原档。
- 两个位置共用一个策略。`typed` 和 `compact` 默认 1,024 桌，逻辑批量 2,048。旧版正式预设默认 512 桌，逻辑批量 1,024。按目标 49,152 个非强制学习决策采集，完成当前批次再停止，可能略超预算。每轮随机打乱并更新 2 遍。紧凑网络末批不足半批时与上一批均分，所有样本每遍恰好使用一次。历史对手固定至本局结束。
- 默认使用 0.995 的折扣率、0.95 的 GAE λ、0.2 的 PPO 裁剪系数。Actor 学习率在 `typed` 和 `compact` 下为 0.00022，旧版预设为 0.00015，Critic 默认为其 1.3 倍。策略熵除以合法动作数的自然对数，系数按已用训练时间余弦退火。支持原生 BF16 的 CUDA 设备自动启用混合精度，其他设备使用 FP32。
- 训练时分别计算两方的轨迹。只有胜负平产生真实奖励。截断与采集边界用独立 Critic 的期望值补齐。响应标签观察至己方下一次非强制决策、换回合或终局。体力变化观察至换回合或终局，剩余回合只在真实结束时监督。
- 公开价值头在有终局的片段上拟合 75% 的 Critic 分布和 25% 的实际胜负平分布。未结束和超时的片段只蒸馏 Critic，避免把未知结果误当成平局。Critic 自身拟合含折扣的 GAE 回报。
- 每 8 轮冻结一个 Actor，池中最多 40 版。默认约 20% 新局使用 PFSP，每次有效对局后按 0.98 衰减旧统计，按平滑后的近期失分率平方抽样，同轮新开的历史对局共用抽中的版本。正在参与对局的快照和评测锚点不会被淘汰。
- 初始锚点为第 0 轮。默认连续 2 次评测有效胜率达 85% 即尝试晋升，要求至少 32 组换座、两个角色截断率均不超过 5%，且体力档位不变。使用 `--anchor-streak 0` 可以固定锚点，使用 `--anchor-threshold` 修改门槛。
- CUDA 默认跨逻辑批次后台预取，可通过 `--no-prefetch` 禁用。支持原生 BF16 且空闲显存至少 18 GiB 时，宽度不超过 128 的紧凑网络默认推理和反传微批上限为 1,024，历史策略按需缓存至策略池上限。每次读取原生接口仍不超过 256 桌，合并后送入网络。长序列会进一步拆分反传批次，逻辑批量保持不变。
- 在上述大显存配置下，`typed` 使用 2 个 PPO 预取线程，并按需启动最多 4 个独立 CPU 子进程编码历史对手的小批次公开输入。只有主进程持有牌局和 GPU 模型。采集时 GPU 处理学习方的点数、花色、公开事件编码与训练标签归类。上一轮必须更新完成，才会开始新一轮采集。
- 当牌桌数不超过推理上限时，主进程还会用一个线程提前计算历史对手分数，与学习方准备输入和提交推理重叠。动作由主线程按原顺序抽样。可在独占 GPU 上对同一份断点副本运行 `python model-src/tools/benchmark_pipeline.py <副本目录> --update`，按串行、流水线、流水线、串行的顺序复测。副本需包含 `settings.json`、`state.pt` 和对应的 `pool/`。测试在内存里更新参数，不写回断点。
- 每 50 轮默认做 256 组换座，共 512 局。每组固定武将、学习方角色和种子，第二局交换座位。两种角色在各组间轮换。固定对手初始为第 0 轮，续训时可用 `--refresh-anchor` 更新。胜率按胜局数除以有效局数，Elo 用平局计半分的得分率更新，截断单列。评测的首个种子为 `2**32 + seed`，独立评测可用 `--seed` 更换种子区间。联合评测的 `by_matchup` 按候选方实际使用的武将及其对手分组。
- 旧控制台的搜索、分层动作修正和多层牌组查询选项不属于本版 PPO。新训练配置不用这些选项。

## 同步训练的编译和调优

采集、PPO 更新和保存仍按顺序执行。新建实验、命令行续训和网页管理的训练都在检测到 Triton 的 CUDA 环境默认启用 `torch.compile`。CPU 或缺少 Triton 时默认使用原路径。排序默认关闭，历史版本默认每轮重新抽取。续训时继承断点中的排序和历史抽样间隔。

PPO 使用动态形状，允许 Dynamo 在编译缓存用满时回退到普通执行。CUDA 更新期间若 `cache_size_limit` 为 8，临时将其设为 32，退出更新时恢复。其他值保持不变。遇到 `hit config.cache_size_limit` 警告后，相关函数在本进程内可能持续使用普通执行。此时 `compile_ppo` 仍表示请求编译，可结合 `optimize_s` 判断实际速度。

- `--no-compile-ppo` 可为本次进程关闭编译，`--compile-ppo` 可显式开启。只编译 Actor 和 Critic 主干的关系偏置、注意力和前馈网络，且仅在训练模式并启用梯度时调用。采集、截断估值、评测和导出的模型沿用原路径。首次运行或出现新形状时可能需要等待编译，训练器默认将编译线程数设为 4，尊重已有的 `TORCHINDUCTOR_COMPILE_THREADS`。可检查 `live.json` 的 `compile_ppo` 和轮次记录中的 `compile_graphs`，后者为进程累计捕获的图数。
- `--sort-micro-batches` 在每个逻辑批次内部按公开实体、隐藏行、合法动作的总行数排序，再按显存上限拆微批。只影响 PPO 训练。原随机排列、每步样本集合、末批均分和优化器步数不变。观测、标签、统计共用排序后的索引。浮点累加顺序和填充形状可能改变，因此不保证参数逐位相同。用 `--no-sort-micro-batches` 关闭。
- `--cohort-rounds 4` 让连续 4 轮新开的历史对局复用一次 PFSP 抽样。允许 1–8，默认 1。每桌是否使用历史对手仍独立抽取，已开局的历史对手保持到终局，成绩仍逐局更新。剩余轮数和版本写入断点，复用期间该版本不能淘汰。较长的间隔会减少短期对手多样性，改变训练分布。手动改回 `--cohort-rounds 1` 只影响后续新局。

```powershell
# 独立小实验，观察排序、历史复用和恢复
.\engine\sgs.ps1 train sync_trial --preset smoke --micro-batch 16 --sort-micro-batches --cohort-rounds 4 --limit 3
.\engine\sgs.ps1 train sync_trial --resume --micro-batch 16 --no-sort-micro-batches --cohort-rounds 1 --limit 1
```

轮次记录中的 `actor_attention_pairs` 和 `critic_attention_pairs` 是本轮所有 PPO 微批的样本数乘以填充后序列长度平方的总和，只统计主干注意力矩阵，不含层数、头数和事件编码。用 `cohort_version`、`cohort_left` 查看此次抽中版本和剩余复用轮数。实际参与推理的版本见 `opponents`。

在独占的 4090 环境配置 `PYTHONPATH` 后，使用 `python model-src/tools/benchmark_sync.py <已暂停实验副本> --rounds 12 --cohort 4 --compile` 复测。副本需要 `state.pt`、`settings.json` 和 `pool/`。脚本固定权重比较历史推理，然后用相同样本、随机状态和优化器起点比较更新耗时。只测编译时使用 `--compile-only`。脚本不写回训练目录。详见 [实测记录](VALIDATION.md)。

## 文件和恢复

每个实验存储在 `engine/runs/<实验名>/`。

| 文件 | 内容 |
| --- | --- |
| `settings.json` | 已校验的完整配置 |
| `live.json`、`rounds.db` | 当前阶段、轮次、采样与优化统计、换座评测和 Elo |
| `policy.pt` | 只包含 Actor 及公开估值、词表和部署元数据，供演武台加载 |
| `pool/<轮次>.pt` | 冻结的纯 Actor，配置外部存储时位于 `storage/pool/` |
| `state.pt` | 私有训练断点，包含网络、辅助头、优化器、随机数状态、对手池记录和在途动作路径 |

`--resume` 继续同一实验，需要保留整个目录及对应引擎二进制文件。恢复时用初始种子和动作路径重建在途局面与 64 条历史，并校验可见状态摘要。CPU 契约测试还会核对恢复后的下一批动作、目标和更新参数。当前训练协议为 `sgs-ppo-pfsp-2`。第 1 版实验仍可读、可推理，切到第 2 版训练请用 `--warm-start` 新建实验。

更换引擎或增加武将、技能后，用 `--warm-start` 创建新实验，指定匹配的网络结构。传入 `policy.pt` 时只加载 Actor，传入 `state.pt` 时也加载 Critic 和辅助头。新实验重新建立优化器、历史池与对局。嵌入行按特征名称重排，保留旧身份权重并初始化新增行。删除旧身份或改变静态牌表会触发兼容性检查。

```powershell
.\engine\sgs.ps1 train expanded --preset v1-fast --heroes all --warm-start .\engine\runs\fixed\state.pt --limit 1
```

## 本地演武台

将环境变量 `SGS_LOCAL_MODELS` 设为 `1` 后，模型列表、策略和训练监控都只读取本机的 `engine/runs`，不会通过 SSH 访问远端。训练配置页可以导出 JSON，保存到项目根目录并通过 `--config` 运行。启动、暂停、续训使用本地终端。未设置该变量时，网页沿用原工程的网关。

仅观战时显示行动方的公开估计得分率，按 `(V_pub + 1) / 2` 换算，平局折半。正式胜率以实战和配对评测为准。

```powershell
.\engine\sgs.ps1 web-local
```

## 在新环境中构建

使用 Python 3.11 或更高版本、Rust、与设备匹配的 PyTorch 2.3 或更高版本，以及 `engine/pyproject.toml` 列出的 Python 依赖。模型依赖也列在 [pyproject.toml](pyproject.toml)。保留 `engine` 和 `model-src` 两个相邻源码目录。原生扩展必须与运行训练的 Python ABI 相同。旧迁移包只有短事件接口，需要先重新构建。

```powershell
# Windows 选择 Python 后构建两套扩展
$env:SGS_PYTHON = (Get-Command python).Source
.\engine\sgs.ps1 native
.\engine\sgs.ps1 rl-test
```

使用普通 Python 命令时，从项目根目录设置模块搜索路径。以下为 POSIX shell 写法。

```sh
export PYTHONPATH="$PWD/engine/src:$PWD/model-src"
python model-src/build_native.py
python -m unittest discover -s engine/tests -v
python -m unittest discover -s model-src/tests -v
python -m sgs.train check --preset smoke --device cpu --limit 1
```

## 代码入口

- [observation.py](sgs_rl/observation.py)、[features.py](sgs_rl/features.py)、[vocab.py](sgs_rl/vocab.py) 处理脱敏观测、点数槽、花色统计、关系和动态词表。
- [network.py](sgs_rl/network.py) 实现 Token 编码、因果记忆、关系注意力、三组策略投影和分布价值头。
- [supervision.py](sgs_rl/supervision.py) 隔离训练特权信息、信念标签和辅助头。[policy.py](sgs_rl/policy.py) 仅加载可部署策略。
- [rollout.py](sgs_rl/rollout.py)、[returns.py](sgs_rl/returns.py)、[ppo.py](sgs_rl/ppo.py) 实现采集、截断处理和优化。
- [league.py](sgs_rl/league.py)、[evaluate.py](sgs_rl/evaluate.py) 复用引擎的 `Battle.deal` 和 `Results` 进行配对评测。
- [train.py](sgs_rl/train.py)、[checkpoint.py](sgs_rl/checkpoint.py) 管理训练生命周期、断点和模型发布。
