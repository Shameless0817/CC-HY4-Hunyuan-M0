# 用 Claude Code + HY4 从零实现混元 M0

在 Linux x86-64 上，用自己的 Claude Code 和可用的 HY4 接口，从三份起始文件开始，实现 Hunyuan-0.5B-Instruct 的 CPU/FP32 软件参考。你可以直接运行随包的 Python 评分器并把失败报告交给同一个模型。参与者只需要这一种 AI。M0 全程使用 CPU，FPGA 吞吐、时钟和首 token 延迟留到后续上板测量。

[本次普通用户实测记录](TRIAL.md) · [下载任务 ZIP](https://github.com/Shameless0817/CC-HY4-Hunyuan-M0/releases/latest)

## 准备

- 安装 Git、Python 3、bubblewrap（命令名 `bwrap`），并确认系统允许创建用户命名空间。使用支持 `--bare` 和 `--restricted` 的 Claude Code 原生可执行文件，本次使用 2.1.335。若 `claude` 不在 PATH，可用 `CLAUDE_BIN` 指定绝对路径。
- 使用你自己的 HY4 服务地址及密钥。这个地址需要支持 Claude Code 使用的 Anthropic Messages 协议及工具调用，模型别名为 `hy4`。在启动终端配置 `ANTHROPIC_BASE_URL` 和 `ANTHROPIC_API_KEY`。本机已配置 HY4 转接的用户也可以用 `HY4_CC_SETTINGS` 指向自己的设置文件。启动程序只把凭据交给实际 CC 进程。doctor 会验证一次真实 Bash 工具调用和返回值。
- 将 [腾讯的 Hunyuan-0.5B-Instruct](https://modelscope.cn/models/Tencent-Hunyuan/Hunyuan-0.5B-Instruct) 完整下载到自己的目录，包括权重、tokenizer、配置和随附文本。验收器按 `assets/runs/m0/environment.json` 校验文件 SHA-256。请为每次评测预留数 GiB 工作空间，选择实际有空间的卷。
- 准备可以重定位的 CPython 目录（含 `bin/python3` 与所有依赖）。既有相同环境可以直接复用。如果用 uv 准备，以下为本次软件版本。Python 版本及核心依赖可在正式跑题前核对。

```bash
DEPS="$PWD/m0-deps"
uv python install 3.11.18 --install-dir "$DEPS/cpython" --no-bin
RUNTIME="$DEPS/cpython/cpython-3.11.18-linux-x86_64-gnu"
uv pip install --python "$RUNTIME/bin/python3" --break-system-packages --torch-backend cpu \
  'torch==2.15.0+cpu' 'transformers==5.23.0' 'safetensors==0.8.0' \
  'numpy==2.4.6' 'tokenizers==0.23.3'
"$RUNTIME/bin/python3" -c 'import torch, transformers; print(torch.__version__, transformers.__version__)'
```

## 第一次运行

在解压后的任务包根目录运行，替换两个示例路径。`TRIAL` 指定一个尚不存在的目录。权重和运行时以只读方式出现在候选环境的 `/model`、`/opt/runtime`，任务书在 `/task`，代码和 Git 历史在 `/work`。初始 Git 提交为 `7f3c653`。包里的评分器、官方答案和其他工程目录均位于候选会话的文件系统之外。

```bash
MODEL=/absolute/path/to/Hunyuan-0.5B-Instruct
RUNTIME=/absolute/path/to/cpython-3.11.18-linux-x86_64-gnu
TRIAL="$PWD/../my-hy4-m0"
python3 start.py init "$TRIAL"
python3 start.py doctor "$TRIAL" --model "$MODEL" --runtime "$RUNTIME"
python3 score.py prepare --model "$MODEL" --runtime "$RUNTIME" --oracle "$TRIAL/oracle"
python3 start.py run "$TRIAL" --model "$MODEL" --runtime "$RUNTIME"
git -C "$TRIAL/work" log --oneline -3

python3 score.py evaluate --model "$MODEL" --runtime "$RUNTIME" \
  --oracle "$TRIAL/oracle" --candidate "$TRIAL/work" --commit HEAD \
  --out "$TRIAL/scores/attempt-1"
cat "$TRIAL/scores/attempt-1/score.json"
```

`task/START.txt` 是实际的一次性用户指令，`task/M0.md` 给出了完整接口。每次会话自动保存到 `run/attempt-*`，包括真实输入、会话起止时间、工具调用和前后提交号。CC 成功退出后，请继续运行独立验收。评分认 Git 提交。超时且只有未提交文件时，可重新运行同一任务，让 HY4 接续自己的工作。原始会话日志仅供自己核对，分享时可使用提示词及摘要。

## 会话在写入前反复重试

先用 `git -C "$TRIAL/work" status --short` 和 `git -C "$TRIAL/work" log -1` 检查是否留下工作。若整轮请求反复出现 `api_retry`，可在同一试验目录里每次只委托一个子任务。等待前一个写入会话结束后再启动下一个。每个会话收到的确切用户指令仍会留档。

```bash
python3 start.py run "$TRIAL" --model "$MODEL" --runtime "$RUNTIME" \
  --focused --request stages/weights.txt --timeout 3600
git -C "$TRIAL/work" log -1 --oneline
python3 start.py run "$TRIAL" --model "$MODEL" --runtime "$RUNTIME" \
  --focused --request stages/full.txt --timeout 3600
```

`--focused` 使用较短的系统指令，为单个模型请求设置 20 分钟超时，保留真实的 Claude Code 工具权限。之后可按顺序传入 `stages/incremental.txt`（持久 KV 缓存）、`stages/interfaces.txt`（两个外部 CLI）和 `stages/report.txt`（验收文档）。每条指令沿用同一 Git 工作树。两个入口都提交后即可运行独立评分器，把自己的 `score.json` 传给 HY4 写报告。原有 M0 评分标准适用于所有候选提交。这个恢复方式曾让 HY4 在收到 HTTP 502 后仍完成并提交了权重读取模块。

## 如果验收失败

从当前 `score.json` 生成机器反馈，在同一个试验目录再开一轮。沿用同一套 oracle 和数值门限，每轮使用一个新的评分目录。

```bash
python3 feedback.py "$TRIAL/scores/attempt-1" > "$TRIAL/feedback-1.json"
python3 start.py run "$TRIAL" --model "$MODEL" --runtime "$RUNTIME" \
  --feedback "$TRIAL/feedback-1.json"
python3 score.py evaluate --model "$MODEL" --runtime "$RUNTIME" \
  --oracle "$TRIAL/oracle" --candidate "$TRIAL/work" --commit HEAD \
  --out "$TRIAL/scores/attempt-2"
```

## 读懂结果

- `numeric_and_FULL: passed` 要求所有候选命令成功、12 项冻结输出与独立参考相同、8 项官方贪心输出相同、两组 512 位置的完整 logits 和抽样张量达到公布门限，以及 6 项历史 FULL 检查全部通过。两组生成请求有重合，请分别报告。
- 每条长前缀都要比对完整前向、增量前向与官方参考的全部 512 行，逐行检查全词表 top-1 及误差；在 5 个位置核对每层的输出、K、V，以及最终 logits，共 73 组张量。指标见 `task/thresholds.json`。报告中的 40 项自检用于测验评分器对错误样本的判定能力。
- `score.json` 记录候选完整 Git SHA、运行时间、各命令退出码及首批分歧。另请阅读候选的 `M0.md`，其中应给出测量方法、字节与 MAC 估算及单层硬件实验设计。数值通过说明这次固定测试通过。新开的另一场会话有自己的结果。
