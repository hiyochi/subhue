# subhue

[![PyPI](https://img.shields.io/pypi/v/subhue.svg)](https://pypi.org/project/subhue/)
[![CI](https://github.com/hiyochi/subhue/actions/workflows/ci.yml/badge.svg)](https://github.com/hiyochi/subhue/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg)](./LICENSE-MIT)

把字幕制作拆成两半：**确定性的重活交给 Python CLI，语义与审美决策留给 AI Agent（或人）。**

`subhue` 是一个面向多引擎 ASR、多歌手 Live 现场与成品压制的字幕流水线工具（Python CLI + Agent Skill）。每条命令只做一件事、在 `stdout` 输出单个 JSON 对象，所有阶段产物落盘在按视频隔离的不可变快照里——可中断、可回滚、可复核。完整设计见 [subhue.md](./subhue.md)。

## 架构与数据流

```text
probe ──▶ transcribe ──▶ [reconcile --propose ──▶ view --with-ref ──▶ patch: reconcile_resolve]
                            │
                            ▼
          align ──▶ refine-timing (冻结 seg_id) ──▶ [view --compact ──▶ patch: translate_only]
                            │
                            ▼
          format-layout ──▶ lint --strict ──▶ export / preview-frame ──▶ burn / mux
```

三条转写路径汇入同一份 Canonical IR（`01_raw.json`）：

| 路径 | Profile | 依赖 | 适用场景 |
| --- | --- | --- | --- |
| 云端多模态 API | `live_concert` / `variety_drama` / `screencast` / `short_clip` | `GEMINI_API_KEY` | 需要视觉线索，`provider_chain` 可自动回退 |
| 宿主 Agent 原生多模态 | `live_concert_agent`（`extends`） | 无（免 API Key） | 宿主支持直接读视频或「音频 + 图片」 |
| 纯本地离线 | `studio_mv` / `podcast` / `fast_draft` / `live_concert_local` | 托管 venv + 本地模型 | 无云端 Key、禁用上传或加 `--offline` |

内置 **7 大正交场景 Profile**（支持 `extends` 继承与 `provider_chain` 有序回退）：`live_concert`、`studio_mv`（附完整歌词时支持 `--skip-transcribe --ref`）、`variety_drama`（5.1/7.1 自动提取中置声道）、`podcast`、`screencast`（0.3 FPS）、`short_clip`（默认 `web` 档烧录）、`fast_draft`。另支持 `deepgram` / `assemblyai` / `moss` 云端音频 ASR（按环境变量注入 Key）。

## 安装

### 让 AI Agent 自动安装（一键复制）

直接复制下面整段指令发给你的 AI Coding Agent（Claude Code、Cursor、Codex、Antigravity 等）即可；详细规范见 [AGENT_INSTALL.md](./AGENT_INSTALL.md)：

```text
请帮我安装并配置 subhue。先完整阅读 https://raw.githubusercontent.com/hiyochi/subhue/master/AGENT_INSTALL.md（如果仓库已在本地，直接阅读 AGENT_INSTALL.md），严格遵守其中的安全规则：不要用 pip / uv pip / conda / sudo 往主环境装重型依赖，只使用 subhue env install 与 subhue models pull，并在下载 GB 级环境或模型前先征求我的确认。完成后安装 Agent Skill（如需指定宿主目录请先问我），并运行 doctor / env status / models status 向我汇报结果。
```

### 手动安装

需要 Python `>= 3.11` 与支持 `libass` 的 FFmpeg。推荐用 [`uv`](https://docs.astral.sh/uv/) 全局安装：

```powershell
uv tool install subhue
subhue doctor
```

或使用 `pipx` / 从源码安装最新开发版：

```powershell
pipx install subhue

# 从源码安装（开发 / 追踪 master）
git clone https://github.com/hiyochi/subhue.git
cd subhue
uv sync
uv run subhue doctor
```

缺 FFmpeg 或重型推理环境？用托管命令按需安装，主环境始终保持干净：

```powershell
uv run subhue env install ffmpeg
uv run subhue env install align-qwen --cuda auto --async   # Qwen3-ASR / ForcedAligner / Silero VAD
uv run subhue env install local-asr --async                # Faster-Whisper / FunASR
uv run subhue models pull qwen3-aligner --async
```

可用环境组：`align-qwen`、`align-ctc`、`local-asr`、`vocal-sep`（Python 3.13，含 `demucs` 与可选 `audio-separator`）、`ffmpeg`。
可用模型名：`qwen3-aligner`、`qwen3-asr`（0.6B 别名）、`qwen3-asr-0.6b`、`qwen3-asr-1.7b`、`faster-whisper-small`、`faster-whisper-large-v3`、`funasr-paraformer-zh`、`funasr-fsmn-vad`、`silero-vad`。
Qwen3-ASR 模型可用 `--model qwen3-asr-1.7b`（配合 `--provider qwen3-asr`）或 Profile 的 `qwen_asr_model` 切换；未指定时默认 0.6B，由 Agent 按素材难度选择。

## 跑通一条视频

### 云端或离线一键链路

```powershell
# 1. 探测并初始化隔离工作区（也可直接跳过，transcribe --for 会自动初始化）
uv run subhue probe .\song.mp4

# 2. 转写（5.1/7.1 环绕声可加 --center-channel；MOSS 等可加 --keyterms 或配合 --ref 自动提取热词）
uv run subhue transcribe --for .\song.mp4 --profile auto [--keyterms "MyGO!!!!!,Ave Mujica"] [--ref .\lyrics.txt]

# 3. 可选：带 [color=#HEX,...] 应援色的参考歌词对账（不跳过转写，只提议不覆盖）
uv run subhue reconcile --for .\song.mp4 --ref .\lyrics.txt --propose
uv run subhue view --for .\song.mp4 --with-ref
uv run subhue patch --for .\song.mp4 --file .\resolve_patch.json --dry-run
uv run subhue patch --for .\song.mp4 --file .\resolve_patch.json

# 4. 分轨对齐（qwen3 240s / ctc 60s 切窗，自动标记跨轨重叠）并冻结结构
# 可选人声分离引擎：--vocal-sep-engine demucs（默认）| audio-separator（配合 --vocal-sep-model）
# 若上游为 MOSS / Gemini 等无词时间戳后端，演唱类建议显式使用 --aligner ctc 以精准对齐 \kf
uv run subhue align --for .\song.mp4 --aligner auto
uv run subhue refine-timing --for .\song.mp4

# 5. 滑动窗口 1:1 顺译（mode 写在 patch.json 内）
uv run subhue view --for .\song.mp4 --compact --window 0:40
uv run subhue patch --for .\song.mp4 --file .\tr_patch.json

# 6. 非破坏性折行（可加 --max-units）、样式推荐（含亮度自适应 / review_items / --title）、分字段字体体检与预览
uv run subhue format-layout --for .\song.mp4
uv run subhue suggest-fx --for .\song.mp4 --out .\fx_plan.json [--title "Song Title" --subtitle "Artist"]
uv run subhue lint --for .\song.mp4 --fx-plan .\fx_plan.json --strict
uv run subhue preview-frame --for .\song.mp4 --fx-plan .\fx_plan.json --scale 720p --contact-sheet 2x2

# 7. 试烧验收 -> 全片烧录 / 无损 MKV 封装
uv run subhue burn --for .\song.mp4 --fx-plan .\fx_plan.json --range 00:40-00:55
uv run subhue burn --for .\song.mp4 --fx-plan .\fx_plan.json --quality high --async
uv run subhue mux --for .\song.mp4 --fx-plan .\fx_plan.json
```

### 宿主 Agent 反转控制（`host_agent`，免 API Key）

把大视频按目标 MB 压制切片，由宿主 Agent 逐片读入、经强校验后拼回标准 `01_raw.json`：

```powershell
# modality: video | audio | audio+keyframes（audio+keyframes 会附带带时间戳的关键帧拼图）
uv run subhue transcribe prepare --for .\song.mp4 --provider host_agent --modality audio+keyframes --max-chunk-mb 12
uv run subhue transcribe ingest  --for .\song.mp4 --chunk 0 --input .\draft_000.json
uv run subhue transcribe assemble --for .\song.mp4
```

某一分片触发策略拦截？加 `--local-fallback` 仅用本地引擎补齐该分片。中断后重跑 `prepare` 会自动跳过已入库分片，`resume-brief` 可直接查看进度。

## 关键工程保障

- **工作区与乐观锁**：每个视频隔离在 `.subwork/runs/{slug}_{fingerprint8}/`，阶段快照 `01_raw` 至 `07_formatted`；任何上游改写自动将下游标为 `stale` 并阻断导出/烧录。补丁校验 `base_revision`，随时可 `rollback --to-rev N`。
- **Oklab 渐变、卡拉 OK 与舞台特效**：`pypinyin` + `pykakasi` + 片假名借词映射，迭代遮罩 Smith-Waterman 处理重复副歌与 1:1 / 1:N / N:1 提案；多色标记在 Oklab 空间插值（`libass` 兼容逐字标签或边缘夹紧 `clip` 条带），并支持柔和外发光（`glow_blur` / `glow_outline_add`）、`\fad`、`\kf` 卡拉 OK（自动过滤塌缩/大断层词时间戳）、入场标题卡（`title_card`）、顶部应援徽章（`calls`）与 `segment_roles`（`lyric` / `chorus` / `hook` / `call` / `mc`）。所有 `.ass` 输出均带 UTF-8 BOM。
- **HDR10 与路径安全**：`burn` 原片路径直喂 FFmpeg `-i`（无软链、支持中文与空格），写 `.part` 校验时长后原子重命名；`--preserve-hdr` 在独立 `alpha=1` 透明层渲染字幕，经 `zscale` 衰减至 203 nits PQ 再 `alphamerge` 叠加到未动过的 HDR 背景上。
- **Aegisub 双向精修**：`export --editable` 导出干净主行，编辑后 `import-sub` 按复合 `Effect` 协议对账回导，自动处理时间缩放、颜色跨界脏标记（`color_spans_dirty`）与新增/删除行报告。
- **无损字体封装**：`mux` 用 `fonttools` 子集化引用字体（支持从 `.ttc` 集合精确选字重并保留 `name` 表），零重编码封装进 MKV。
- **任务与安全**：`--async` 任务带 PID 存活探测；`cancel` 仅终止目标独立进程组并清理 `.part`；输出统一经凭据脱敏过滤器处理。

## 配置与命令速查

配置优先级：`CLI 参数 > ./config.toml > ~/.config/subhue/config.toml > 内置默认`。模板见 [config.example.toml](./config.example.toml)。密钥仅走环境变量或 `.env`（`GEMINI_API_KEY`、`DEEPGRAM_API_KEY`、`ASSEMBLYAI_API_KEY`、`MOSS_API_KEY`），严禁写入 `config.toml`。

| 类别 | 命令 |
| --- | --- |
| 环境与依赖 | `doctor`、`env status\|install\|remove`、`models status\|pull`、`install-skill` |
| 工作区与运维 | `probe`、`resume-brief`、`status`、`wait`、`cancel`、`cleanup [--include-remote]` |
| 流水线 | `transcribe [prepare\|ingest\|assemble]`、`reconcile`、`align`、`refine-timing`、`format-layout`、`shift` |
| 交互与体检 | `view`、`inspect`、`patch`、`rollback`、`diff`、`lint` |
| 交付 | `suggest-fx`、`export`、`import-sub`、`preview-frame`、`burn`、`mux` |

| 退出码 | 含义 | 处理建议 |
| --- | --- | --- |
| `0` | 成功 | 读取 JSON 并继续 |
| `2` | 参数 / Schema / 草稿 / `REVISION_CONFLICT` / `STALE_SNAPSHOT` | 修正字段，重跑 `view` 取新版本，或重跑下游阶段 |
| `10` | 依赖 / FFmpeg / 权重 / 密钥 / 字体缺失 | 按返回选项安装或降级 |
| `20` | 网络 / 限流 | 稍后配合 `--resume` 重试 |
| `25` | 策略 / 版权拦截 | 仅对被拦分片切本地补片（`--fill-blocked-chunks` / `--local-fallback`） |
| `30` | 磁盘 / 显存 / 硬件不足 | 清理空间（烧录需 1.2x 原片大小）或降档 |
| `40` | 云端 Token 预算熔断 | 停止云端调用，复用缓存或转本地 |

## Agent Skill

内置 Skill 位于 [skill/](./skill/)（精炼的 [SKILL.md](./skill/SKILL.md)、4 份 `references/` 手册与 6 套 `templates/styles/` 预设，含 `live_concert_amber.json` 与 `live_concert_starry.json`）：

```powershell
subhue install-skill
# 或指定目录
subhue install-skill --dest /path/to/skills/subhue
```

默认安装到通用目录 `~/.agents/skills/subhue`；常见宿主也可通过 `--dest` 指定（如 `~/.claude/skills/subhue`、`~/.commandcode/skills/subhue` 或项目级 `.agents/skills/subhue`）。

## 开发与校验

```powershell
ruff check .
ty check
uv run pytest -q
```

包含单元、黄金集指标（WER / CER / 边界 MAE，见 [tests/golden/](./tests/golden/)）以及真实 FFmpeg / `libass` / `zscale` 回归（旋转/SAR 探测、5.1 中置提取、切镜检测、HDR10 203 nits PQ 叠加、异步试烧与封装）。CI 见 [.github/workflows/ci.yml](./.github/workflows/ci.yml)。

## License

`MIT OR Apache-2.0` — 详见 [LICENSE-MIT](./LICENSE-MIT) 与 [LICENSE-APACHE](./LICENSE-APACHE)。
