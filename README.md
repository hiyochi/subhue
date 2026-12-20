# subcli

面向 AI Agent 编排与人工精修的多引擎 ASR 字幕制作与烧录工具（Python CLI + Agent Skill）。完整架构设计见 [subcli.md](./subcli.md)。

## 核心特性

- **三种转写形态**：原生支持云端多模态 API（`gemini`）、**宿主 Agent 原生多模态反转控制**（`host_agent`：`prepare` / `ingest` / `assemble`，免 API Key）以及纯本地离线链路（`qwen3-asr`、`faster-whisper`、`funasr`），另支持 `deepgram` / `assemblyai`。
- **多视频隔离与版本安全**：每个视频独立落盘 `.subwork/runs/{slug}_{fingerprint8}/`，维护 `01_raw` 至 `07_formatted` 不可变阶段快照、`base_revision` 乐观锁补丁日志、`rollback` 无损回退与上游修改触发的下游 `stale` 阻断。
- **跨脚本读音对账与应援色渐变**：支持 `[color=#HEX,...]` 单色/多色渐变与译文接力色；在跨脚本读音流（`pypinyin` + `pykakasi` + 片假名借词映射）上运行迭代遮罩 Smith-Waterman 多对多（1:1 / 1:N / N:1）提案，内置时间跨度惩罚。
- **分轨精准对齐与极端音质适配**：按 `track` 分组切窗对齐（`qwen3` 240s / `ctc` 60s），自动标记 `overlapping_tracks`；支持 5.1/7.1 环绕声 `--center-channel` 中置声道提取、立体声干声分离缓存复用（`stems/`）、Silero VAD 自动回退 RMS VAD 与加权字符 DTW。
- **声明式特效、排版遥测与双向回导**：基于 Oklab 空间的多色渐变（`char` / 自适应 `clip`）、横/竖/方屏非破坏性折行、`preview-frame --contact-sheet` 拼图与结构化排版遥测 JSON、可编辑导出与 `import-sub` 变更对账回导。
- **安全烧录与无损封装**：无软链纯 ASCII 暂存区、磁盘空间 1.2x 预检、`.part` 原子落盘；HDR10 `--preserve-hdr` 采用独立 `alpha=1` 透明字幕层经 `zscale` 衰减至 203 nits PQ 后叠加；`mux` 支持 `fonttools` 子集化字体（含 `.ttc` 字体集）无损封装进 MKV。

## 安装与环境

要求 Python `>= 3.11` 与 [`uv`](https://docs.astral.sh/uv/)，以及支持 `libass` 的 FFmpeg（缺失时可用托管安装）：

```powershell
uv sync
uv run subcli doctor
```

托管隔离环境、便携 FFmpeg 与模型权重（均不会污染主环境）：

```powershell
uv run subcli env status
uv run subcli env install ffmpeg
uv run subcli env install align-qwen --cuda auto --async
uv run subcli env install local-asr --async
uv run subcli models status
uv run subcli models pull qwen3-aligner --async
```

可选环境组：`align-qwen`、`align-ctc`、`local-asr`、`vocal-sep`、`ffmpeg`。
可用模型名：`qwen3-aligner`、`qwen3-asr`、`faster-whisper-small`、`faster-whisper-large-v3`、`silero-vad`。

## 快速开始

### 1. 标准流水线（云端或离线）

```powershell
uv run subcli probe .\song.mp4
uv run subcli transcribe --for .\song.mp4 --profile auto
uv run subcli reconcile --for .\song.mp4 --ref .\lyrics.txt --propose
uv run subcli view --for .\song.mp4 --with-ref
uv run subcli patch --for .\song.mp4 --file .\resolve_patch.json --dry-run
uv run subcli patch --for .\song.mp4 --file .\resolve_patch.json
uv run subcli align --for .\song.mp4 --aligner auto
uv run subcli refine-timing --for .\song.mp4
uv run subcli view --for .\song.mp4 --compact --window 0:40
uv run subcli patch --for .\song.mp4 --file .\tr_patch.json
uv run subcli format-layout --for .\song.mp4
uv run subcli lint --for .\song.mp4 --strict
uv run subcli export --for .\song.mp4 --format ass --fx-plan .\fx_plan.json
uv run subcli preview-frame --for .\song.mp4 --fx-plan .\fx_plan.json --scale 720p --contact-sheet 2x2
uv run subcli burn --for .\song.mp4 --fx-plan .\fx_plan.json --range 00:40-00:55
uv run subcli burn --for .\song.mp4 --fx-plan .\fx_plan.json --quality high --async
uv run subcli mux --for .\song.mp4 --fx-plan .\fx_plan.json
```

> 5.1/7.1 环绕声可在 `transcribe` 或 `align` 追加 `--center-channel` 提取中置声道（使用独立 `*_center.wav` 缓存）。
> 需进 Aegisub 精修时使用 `export --editable` 编辑后再执行 `import-sub --file edited.ass` 回导。

### 2. 宿主 Agent 原生多模态（`host_agent`，免 API Key）

```powershell
# 1. 控体积切片（modality: video | audio | audio+keyframes）
uv run subcli transcribe prepare --for .\song.mp4 --provider host_agent --modality audio+keyframes --max-chunk-mb 12

# 2. 逐片强校验入库（被拦截分片可加 --local-fallback 本地补齐）
uv run subcli transcribe ingest --for .\song.mp4 --chunk 0 --input .\draft_000.json

# 3. 中点去重缝合生成 01_raw.json
uv run subcli transcribe assemble --for .\song.mp4
```

## 预设 Profile 与配置

配置合并优先级：`CLI 参数 > 项目 ./config.toml > 用户全局 ~/.config/subcli/config.toml > 内置默认`。完整模板见 [config.example.toml](./config.example.toml)；API Key 仅通过环境变量（`GEMINI_API_KEY`、`DEEPGRAM_API_KEY`、`ASSEMBLYAI_API_KEY`）或项目 `.env` 注入，严禁写入 `config.toml`。

| Profile | Provider | 模态 | 人声分离 | 对齐 | 适用场景 |
| --- | --- | --- | --- | --- | --- |
| `live_concert` | `gemini` | `video`（1 FPS） | `pre_align` | `anchor` / `qwen3` | 已配云端多模态 Key，需视觉说话人线索 |
| `live_concert_agent` | `host_agent` | `video` / `audio` / `audio+keyframes` | `pre_align` | `anchor` / `qwen3` | 宿主 Agent 原生支持多模态，免 API Key |
| `live_concert_local` | `qwen3-asr` | `audio` | `pre_transcribe` | `direct` / `qwen3` | 纯本地离线或禁用云端上传 |
| `podcast` | `qwen3-asr` | `audio` | 关闭 | `direct` / `qwen3` | 纯人声访谈 / 播客 |
| `fast_draft` | `faster-whisper`（`small`） | `audio` | 关闭 | `dtw` | 快速粗稿 |

## 子命令一览

| 类别 | 子命令 |
| --- | --- |
| **环境与依赖** | `doctor`、`env status\|install\|remove`、`models status\|pull`、`install-skill` |
| **工作区与运维** | `probe`、`resume-brief`、`status`、`wait`、`cancel`、`cleanup [--include-remote]` |
| **主流水线** | `transcribe [prepare\|ingest\|assemble]`、`reconcile`、`align`、`refine-timing`、`format-layout`、`shift` |
| **查看与编辑** | `view`、`inspect`、`patch`、`rollback`、`diff`、`lint` |
| **导出与烧录** | `export`、`import-sub`、`preview-frame`、`burn`、`mux` |

## 输出协议与退出码

所有命令在 `stdout` 输出单个 JSON 对象，日志与进度走 `stderr`：

| 退出码 | 含义 |
| --- | --- |
| `0` | 成功 |
| `2` | 参数、Schema、草稿校验、乐观锁或 `stale` 冲突 |
| `10` | 依赖、FFmpeg、模型权重、API Key 或字体缺失 |
| `20` | 网络 / 限流错误（可重试） |
| `25` | 策略 / 版权拦截（`CHUNK_BLOCKED_BY_POLICY` / `CLOUD_UPLOAD_DISABLED`） |
| `30` | 硬件 / 显存 / 磁盘不足 |
| `40` | 云端 Token 消费硬熔断 |

## Agent Skill

仓库内置 [skill/](./skill/)（含精炼的 [SKILL.md](./skill/SKILL.md)、4 份 `references/` 手册与 4 套 `templates/styles/` 样式模板），安装命令：

```powershell
uv run subcli install-skill
# 或指定目标目录
uv run subcli install-skill --dest D:\path\to\skills\subcli
```

默认部署至 `~/.commandcode/skills/subcli`。

## 测试与 CI

```powershell
ruff check .
ty check
uv run pytest -q
```

测试覆盖 IR 不变量、补丁与回滚、跨脚本读音对账、`host_agent` 三段式协议、分轨对齐与 DTW、排版与体检、ASS 渐变与回导、异步任务与进程组取消保护、配置脱敏、WER / CER / 边界 MAE 评测（[tests/golden/](./tests/golden/)），以及基于真实 FFmpeg + `libass` / `zscale` 的旋转/SAR 探测、5.1 中置提取、切镜检测、HDR10 203 nits PQ 透明字幕叠加、异步试烧与封装回归。CI 配置见 [.github/workflows/ci.yml](./.github/workflows/ci.yml)。

## License

Licensed under either of the following, at your option (SPDX: `MIT OR Apache-2.0`):

- [Apache License, Version 2.0](./LICENSE-APACHE)
- [MIT License](./LICENSE-MIT)
