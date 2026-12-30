# `subhue` Agent 安装说明

本文件面向用户审阅后的 AI Coding Agent 辅助安装场景，用于指导完成 `subhue` CLI、Agent Skill 及可选推理环境的配置与验收。

> **安全边界说明**：本文件中的约束为辅助操作约定，不替代宿主环境的权限隔离；`subhue` CLI 本身对 `allow_cloud_upload = false`（exit `25`）、乐观锁 `base_revision`、`STALE_SNAPSHOT`、`env_root` 白名单与凭据脱敏实施代码级硬拦截。
>
> **通用协议**：`subhue` 默认使用 `auto` 输出格式——在管道 / 非 TTY 环境下于 `stdout` 输出单个紧凑 JSON 对象（日志输出到 `stderr`），在交互式 TTY 终端下自动启用 `human` 精简排版（含字体下载进度条）。**AI Agent 调用建议显式加 `--json` 或设置 `SUBHUE_FORMAT=json`**（防止部分 PTY 伪终端宿主被识别为 TTY），并在执行下一步前先检查退出码与返回 JSON。PowerShell 控制台会按窗口宽度硬折行超宽单行 JSON（如把 `true` 截断成两行），请直接重定向到文件或通过管道解析（例如 `subhue doctor --json | ConvertFrom-Json`），不要从屏幕肉眼复制拼接。

---

## 0. 硬性约束（Agent 必读）

1. **禁止污染主环境**：严禁运行 `pip`、`uv pip`、`conda` 或 `sudo` 安装 `torch`、`demucs`、`faster-whisper` 等重型依赖。所有重型推理环境与模型一律通过 `subhue env install` 与 `subhue models pull` 托管安装。
2. **重型下载前先确认**：在安装 GB 级托管环境（`align-qwen`、`align-ctc`、`local-asr`、`vocal-sep`）或拉取大模型权重前，先向用户汇报目标组件与预估体积并等待确认（除非用户指令已明确允许全自动安装）。
3. **凭据安全**：严禁把任何 API Key 写入 `config.toml` 或提交到 Git；检查密钥时只汇报存在与否（`true` / `false`），绝不读取或回显密钥值。
4. **不要手改隔离目录**：不要手动编辑 `.subwork/` 内任何文件。

---

## 1. 前置检查

依次检查以下工具是否可用：

1. `git --version`
2. `uv --version`（推荐用于安装与运行；若缺失，先征得用户同意再按 [uv 官方文档](https://docs.astral.sh/uv/getting-started/installation/) 安装）
3. Python `>= 3.11`（`uv sync` 会自动解析，无需手动创建或管理虚拟环境）

---

## 2. 安装主 CLI（Core，轻量）

推荐直接从 PyPI 安装（`subhue` 已内置 `skill/` 与全部 12 套样式预设，无需克隆仓库）：

```powershell
uv tool install subhue
subhue doctor
```

（若宿主环境无 `uv`，可用 `pipx install subhue` 或 `pip install subhue`；仅在用户明确要求从源码或最新 `master` 安装时，改用 `git clone https://github.com/hiyochi/subhue.git && cd subhue && uv sync`，后续命令前加 `uv run `。）

> 下文命令默认使用全局 `subhue`；若为源码 `uv sync` 安装，请自行在前面加上 `uv run `。

重点记录 `subhue doctor` 返回 JSON 中的以下字段：
- `version` 与 `skill`（若 `skill.installed` 为 `true` 且 `skill.all_up_to_date` 为 `false`，例如卸载重装 CLI 后旧副本滞后，先运行 `subhue update-skill` 同步）
- `ffmpeg`（含 `ffmpeg` / `ffprobe` 及滤镜能力 `libass`、`zscale`、`scdet`、`dynaudnorm`）
- `gpu`（GPU / CUDA / 可用硬编码器）
- `api_keys_present`（仅看布尔状态：`GEMINI_API_KEY`、`MOSS_API_KEY`、`DEEPGRAM_API_KEY`、`ASSEMBLYAI_API_KEY`）
- `envs`、`models` 与 `fonts`

---

## 3. 安装 Agent Skill（先探测、再确认）

1. 先运行只读探测（默认精简，仅返回已命中的 `detected` 与 `default_dest`；需要查看全部 34 条候选时加 `--all`）：
   ```powershell
   subhue install-skill --detect
   ```
2. 结合返回 JSON 中的 `detected` 与你自身的宿主环境，**简短询问用户选择哪种安装方式**（不要盲装，也不要同时往多个宿主目录重复复制；若你自身宿主的已知 Skill 目录未出现在 `detected` 中，如尚未创建的 `~/.workbuddy/skills/subhue`，也应一并列为选项；若当前宿主不支持回合内续跑，提问会结束本回合，则直接默认装到 `default_dest`，或让用户在初始指令中预先指定 `--host <ID>` / `--dest <DEST>`）：
   - **全局安装**（默认 `~/.agents/skills/subhue`，或 `--host <ID>` 如 `--host workbuddy`、`--host claude`）
   - **项目级安装**（如 `--host agents_project`、`--host claude_project` 或 `--host workbuddy_project`）
   - **自定义路径**（`subhue install-skill --dest <DEST>`）
   - **暂不复制**（仅在仓库/包内直接读取 `SKILL.md`）
3. 确认后执行：
   ```powershell
   # 使用默认目录 ~/.agents/skills/subhue
   subhue install-skill

   # 推荐：直接按宿主 ID 安装（无需手动拼路径）
   subhue install-skill --host workbuddy

   # 或安装到自定义目标目录
   subhue install-skill --dest <DEST>
   ```

---

## 4. 按场景安装可选组件（先查状态、再确认）

> **先检查再安装**：先运行 `subhue env status` 与 `subhue models status`；若所需托管环境与模型已就绪，**直接跳过本节**，无需重复确认或重装。
> **异步回退**：以下命令带 `--async`；若本机 `--async` 后台任务不可用或异常退出，去掉 `--async` 改用前台运行，或由宿主后台托管。

根据用户的使用场景与 `doctor` 体检结果，推荐以下套餐之一，征得确认后执行：

| 方案 | 适用场景 | 执行命令 |
| --- | --- | --- |
| **A. 轻装模式** | 云端 API（Gemini / MOSS / Deepgram / AssemblyAI）或宿主 Agent 多模态（`host_agent`，如 `live_concert` / `commentary`） | 若 `ffmpeg` 缺失或无 `libass`：`subhue env install ffmpeg --async` |
| **B. 现场 Live / MV** | 演唱会、多人合唱、需要干声分离与 20ms 级歌词对齐 | `subhue env install vocal-sep --cuda auto --async` + `subhue env install align-ctc --cuda auto --async`（如要本地转写再加 `align-qwen` 与 `qwen3-asr-1.7b`） |
| **C. 全本地离线** | 纯音频口播 `speech`（别名 `podcast`）/ 访谈 / 综艺 / 快草稿，或 `commentary` 离线回退 | `subhue env install align-qwen --cuda auto --async` + `subhue env install local-asr --cuda auto --async` |

### 常用模型拉取（按需）

```powershell
# 对齐与 VAD
subhue models pull qwen3-aligner --async
subhue models pull silero-vad --async

# 本地 ASR（按需选择）
subhue models pull qwen3-asr-0.6b --async        # 默认轻量，低显存
subhue models pull qwen3-asr-1.7b --async        # 推荐：嘈杂 / 长歌 / 多语种
subhue models pull faster-whisper-small --async  # fast_draft / 英文与通用
subhue models pull funasr-paraformer-zh --async  # 中文语音
subhue models pull funasr-fsmn-vad --async       # FunASR VAD
```

- **可选镜像**：下载 Hugging Face 模型慢时，可设置环境变量 `HF_ENDPOINT=https://hf-mirror.com`（或在 `config.toml` 的 `[models]` 中配置）。
- **异步跟踪**：带 `--async` 的命令返回 `job_id`，使用以下指令跟踪直到完成：
  ```powershell
  subhue status --job <job_id>
  subhue wait --job <job_id> --timeout 600 --check
  ```
- **仅当不需要 GPU** 时传 `--cuda cpu`；否则保持 `--cuda auto`（可选 `cu124` / `cu126` / `cu130`）。

---

## 5. 可选配置与字体检查

1. **配置文件**：需要自定义策略时，复制 `config.example.toml` 为 `config.toml`（不要往里写密钥）。
2. **中/日文 + `♪` 与推荐字体**：先运行 `subhue fonts status` 并结合 `doctor` 返回的 `fonts.resolved_defaults` 与 `fonts.music_note_ready` 判断本机状态（**不要仅凭项目 `./fonts/` 为空判断缺少字体**；Windows 默认 `msyh.ttc` 缺少 `♪` 字形）。
   - **主动询问用户是否安装推荐字体**（仓库不托管字体二进制，详见 [docs/fonts.md](./docs/fonts.md)）：
     - 若 `fonts.music_note_ready` 为 `false`，明确提示用户建议安装 `starter` 包（`Source Han Sans CN` + `Source Han Sans JP` + `Poppins` + `WenYuan Rounded SC` + `M PLUS Rounded 1c` + 静态 `Nunito` + `Smiley Sans`，约 `107 MB`）；
     - 即使已就绪，也可以简短提醒用户可按风格按需拉取 `starter` / `rounded` / `lyric` / `variety` 或精选全风格合集 `complete`（23 款，约 `258 MB`）。
   - **下载前先 `--dry-run` 并同时询问两件事**：① 拉取哪组字体包（不要默认下载 `all-direct`）；② 是否一并安装到当前用户的系统字体目录（`--install-system`，免管理员权限，方便 Aegisub / VLC / 剪辑软件直接使用）。**严禁静默传 `--install-system`**。
   ```powershell
   subhue fonts pull --pack starter --dry-run
   subhue fonts pull --pack starter                      # 仅下载到 ~/.local/share/subhue/fonts/
   subhue fonts pull --pack starter --install-system     # 下载并一并安装到用户级系统字体目录
   ```
   - 后续需要刷新为上游最新版时可加 `--force`（支持动态解析的 GitHub Release 会自动查询最新 tag；若遇 API 403 限流可配置 `GH_TOKEN` / `GITHUB_TOKEN`）。所有内置预设仅引用清单中的 `SIL OFL 1.1` 开源字体（无商用字体依赖）；其中 `live_concert_kfx` / `variety_pop` 默认 `accent_font: "Smiley Sans"`，`live_concert_starry` / `rounded_soft` / `rounded_rose` 默认 `accent_font: "WenYuan Rounded SC"`（均包含在 `starter` 包中），其余预设为 `null`（回退主字体）。
3. **云端密钥与隐私**：如用户要走云端后端，仅提示其自行配置环境变量或 `.env`（如 `MOSS_API_KEY=...`、`GEMINI_API_KEY=...`），不要索要明文密钥。若用户要求禁止任何媒体上传，在 `config.toml` 中设置 `[policies]` `allow_cloud_upload = false` 或运行命令时加 `--offline`。数据上传矩阵与第三方条款说明见 `README.md`“隐私与数据流向”一节。

---

## 6. 最终验收与汇报格式

安装完成后依次运行：

```powershell
subhue doctor
subhue env status
subhue models status
subhue fonts status
```

向用户简洁汇报以下 7 项：
1. **安装方式与 CLI 路径**（`subhue` 是否正常返回 JSON）
2. **FFmpeg 能力**（是否具备 `ffprobe`、`libass`、`zscale`）
3. **硬件环境**（GPU / CUDA / 可用硬编码器）
4. **已安装托管环境与已缓存模型**
5. **字体状态**（`music_note_ready`、已装推荐字体数量，以及是否提示按需执行 `subhue fonts pull --pack starter [--install-system]`）
6. **Skill 安装路径与版本一致性**（可直接读取 `doctor` 返回的 `skill` 字段；提醒后续升级 CLI 后执行 `subhue update-skill` 或 `subhue install-skill --update` 同步更新，可先加 `--dry-run` 预览变更）
7. **API Key 检测状态**（仅报已配置 / 未配置，绝不输出密钥值）与推荐的第一条测试命令

---

## 7. 升级已有安装（CLI + Skill）

当用户要求升级 `subhue` 时，按以下 3 步执行（不要只升级 CLI 而漏掉 Skill 同步）：

1. **升级 CLI 本体**（按当初安装方式选择其一）：
   ```powershell
   uv tool upgrade subhue    # 推荐（uv tool 安装）
   pipx upgrade subhue       # pipx 安装
   pip install -U subhue     # pip 安装
   # 源码安装：git pull && uv sync
   ```
2. **同步已安装的 Skill 副本**（自动合并探测结果与 `~/.local/share/subhue/installed_skills.json` 记录，仅清理新版已移除的旧文件，不会误删用户自定义文件）：
   ```powershell
   subhue update-skill --dry-run   # 可选：先预览变更
   subhue update-skill             # 等价于 subhue install-skill --update
   ```
   （若只想更新单个目录，可加 `--host <ID>` 或 `--dest <DEST>`。）
3. **核对版本与环境**：运行 `subhue doctor`，确认顶层 `version` 与 `skill.all_up_to_date: true`（托管环境与模型权重一般直接复用，无需重装；若 `env status` 提示缺失或需升级某组依赖，再按需确认后重跑 `subhue env install <group>`）。

---

## 8. 常见故障速查

| 现象 / 退出码 | 原因与处理 |
| --- | --- |
| `exit 10`（`DEPENDENCY_MISSING` / `BINARY_MISSING`） | 缺 `ffmpeg`、托管环境、模型权重或字体；按返回 JSON 的 `options` 安装或降级。 |
| `exit 20`（网络 / 限流 / TLS 超时） | 重试或检查代理；Hugging Face 可切 `HF_ENDPOINT=https://hf-mirror.com`；上传 `api.mosi.cn` 时如遇代理导致的 TLS 断连，可排查代理规则或改用 `--offline` 本地引擎。 |
| Windows 下 `vocal-sep` 安装失败 | `audio-separator` 依赖的 `diffq-fixed` 仅提供 `cp310–cp313` 轮子；请直接使用 `subhue env install vocal-sep`（内部已自动固定 Python `3.13`）。 |
| `ffmpeg` 缺 `libass` / `zscale` | 运行 `subhue env install ffmpeg --async` 安装托管完整静态版，无需管理员权限。 |
