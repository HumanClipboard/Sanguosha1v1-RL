# AISanguosha 1v1 引擎与演武台

## 在 Windows 本地运行

源码仓库不包含编译好的 Python 扩展、前端构建产物、模型权重或 SSH 配置。手动和随机对局无需权重。准备好 Python 3.11+、Rust 工具链和 Node.js（含 npm），在 `engine` 目录用 PowerShell 执行以下命令。

```powershell
$env:SGS_PYTHON = (Get-Command python).Source
python -m pip install "numpy>=1.26" "pydantic>=2" "fastapi>=0.115" "uvicorn>=0.30"
.\sgs.ps1 build
.\sgs.ps1 web-local
```

打开 [本地演武台](http://127.0.0.1:8000/)。本地训练还需要按 [训练器依赖](../model-src/pyproject.toml) 安装 PyTorch。根目录的 `一键启动网页.bat` 用于下述远程部署。

## 4090 网页本地权重

从项目根目录双击「一键启动网页.bat」进入新版演武台。牌桌和实战共用 `engine/model_cache/4090/` 下的一个推理权重文件。文件名是内容的 SHA-256，`catalog.json` 保存对应的实验、轮次和模型列表。只保存最新发布的一个 Actor，完整续训断点、优化器和历史池仍留在训练机。

启动时后台预加载本地权重。进入牌桌或实战时先读本地列表，距上次同步超过 5 分钟就后台检查更新。点「刷新模型」可立即同步。若服务器正在训练，实际下载的轮次可能比第一次查询列表时更新。验证成功后切换索引并清理旧文件，同轮次无需重复下载。正在进行的对局继续使用开局时的模型。

标有「本地」的组合可断网使用，其他实验与冻结对手仍按需从服务器读取。首次建立缓存需要联网。训练监控和控制继续连接 4090，`web-local` 仍然读取本机训练目录。

远程网关需要额外安装 `paramiko>=3`。`src/sgs/relay.py` 保留原实验的部署路径，连接自己的服务器前请核对并修改。登录文件、主机指纹和 SSH 备份仅在本机保存。

V1.2 训练器在相邻目录 [model-src](../model-src/README.md)，入口为 `src/sgs/train.py`，演武台通过 `src/sgs/table_policy.py` 的 `load_pair` 加载纯 Actor。手动和随机模式无需模型。在本目录运行 `./sgs.ps1 rl-test` 可验证训练契约，运行 `./sgs.ps1 train quickstart --preset smoke --device cpu --limit 1` 可在本机完成一轮采集、训练和保存。这两条命令均不需要 SSH。
