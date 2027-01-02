# subhue

[![PyPI](https://img.shields.io/pypi/v/subhue.svg)](https://pypi.org/project/subhue/)
[![CI](https://github.com/hiyochi/subhue/actions/workflows/ci.yml/badge.svg)](https://github.com/hiyochi/subhue/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg)](./LICENSE-MIT)

**确定性的重活交给 Python CLI，语义与审美决策留给 AI Agent（或人）。**

`subhue` 是一个面向 AI Agent 编排、多歌手 Live 现场与成品压制的字幕流水线工具（Python CLI + Agent Skill）。每条命令只做一件事，在非 TTY 或 `--json` 模式下向 `stdout` 输出单个 JSON 对象；所有阶段产物按视频隔离、不可变快照落盘、支持乐观锁与一键回滚——可中断、可审计、可精修。

---

## 30 秒上手

### 方式一：手动安装（推荐）

需要 Python `>= 3.11` 与支持 `libass` 的 FFmpeg（缺失时也可让 `subhue env install ffmpeg` 免管理员权限安装）：

```bash
uv tool install subhue    # 推荐（也可用 pipx install subhue）
subhue doctor
```

<details>
<summary>从源码安装（开发 / 追踪 <code>master</code>）</summary>

```bash
git clone https://github.com/hiyochi/subhue.git
cd subhue
uv sync
uv run subhue doctor
```

</details>

### 方式二：交由 AI Agent 自动安装

无需克隆仓库，直接把下面的指令发给本地 Coding Agent（执行前可先审阅 [AGENT_INSTALL.md](./AGENT_INSTALL.md)）：

```text
请阅读 https://raw.githubusercontent.com/hiyochi/subhue/master/AGENT_INSTALL.md 并帮我安装 subhue，仅使用 subhue env install 与 subhue models pull 按需配置环境，并在下载任何 GB 级环境或模型前向我确认。完成后先运行 subhue install-skill --detect 询问安装位置，再运行 subhue fonts status 与 doctor 检查默认/推荐字体并询问我是否需要拉取推荐字体包（及是否一并安装到系统用户字体目录），最后运行 doctor / env status / models status / fonts status 汇报结果。
```

> **边界说明**：`AGENT_INSTALL.md` 与 `SKILL.md` 中的约定依赖宿主 Agent 遵循和用户确认，不能替代宿主环境的权限隔离；`subhue` CLI 本身会对 `allow_cloud_upload = false`（exit `25`）、乐观锁 `base_revision`、`STALE_SNAPSHOT`、`env_root` 白名单和凭据脱敏做强制校验。

### 按需安装托管推理环境与权重

主环境始终保持轻量；需要本地推理或干声分离时，重型引擎会安装到 `~/.local/share/subhue/envs/` 独立 venv 中（只按你的场景安装所需环境即可），子进程退出即由操作系统回收显存。带 `--async` 的命令会返回 `job_id`，可用 `subhue status --job <id>` 或 `subhue wait --job <id> --check` 跟踪完成：

```bash
subhue env install ffmpeg --async                         # 可选：便携完整静态 FFmpeg
subhue env install align-qwen --cuda auto --async         # Qwen3-ASR / ForcedAligner / Silero VAD
subhue env install align-ctc --cuda auto --async          # 20ms 帧 Meta MMS_FA（Live 歌词首选）
subhue env install vocal-sep --cuda auto --async          # Demucs + 可选 audio-separator
subhue env install local-asr --cuda auto --async          # Faster-Whisper / FunASR / Cohere / 日语 ONNX

subhue models pull qwen3-aligner --async
subhue models pull qwen3-asr-1.7b --async                 # 可选 qwen3-asr-0.6b（默认轻量）
```

<details>
<summary>查看全部可用本地模型</summary>

- **对齐、断句与 VAD**：`qwen3-aligner`、`punct-multilingual-small`（默认轻量，88 语种标点/子句边界 ONNX，~289 MB，Apache-2.0）、`punct-multilingual-base`（高精度档，~675 MB，Apache-2.0）、`silero-vad`
- **多语种 / 通用 ASR**：`qwen3-asr`（0.6B 别名）、`qwen3-asr-0.6b`、`qwen3-asr-1.7b`、`faster-whisper-small`、`faster-whisper-large-v3`、`faster-whisper-large-v3-turbo`、`fun-asr-nano-2512`（中/英/日轻量，Apache-2.0）、`cohere-transcribe-2.0`（2B + 10 ms 对齐，Apache-2.0）、`cohere-transcribe-2.0-nano`（450M 轻量）、`moss-transcribe-diarize`（0.9B 转写 + 分人，Apache-2.0）
- **中文专精**：`funasr-paraformer-zh`、`funasr-fsmn-vad`、`funasr-campplus`（中文轻量说话人分离）
- **日语专精（无需 NeMo）**：`kanaria`（CPU INT8 ONNX，~275 MB，Apache-2.0）、`haas-ja-v1.5-int8`（高精度 ONNX，733 MB，Apache-2.0）
- **说话人分离（免 Hugging Face Token）**：`wespeaker-resnet293`（多语种 ONNX）、`nemotron-3-diarization`（端到端支持重叠语音，最多 8 人）

国内网络下载慢时，可在 `config.toml` 或环境变量中设置 `HF_ENDPOINT=https://hf-mirror.com`。

</details>
>
> **授权提示**：`align --aligner ctc` 使用的 `torchaudio.pipelines.MMS_FA` 默认权重遵循 **`CC-BY-NC 4.0`（仅限非商用）**。如需商用友好对齐方案，请优先选择 `--aligner qwen3`（Apache-2.0）或 `--aligner cohere`（Apache-2.0）；可选的歌声专用 `--aligner sofa` 仅源码为 MIT（权重协议以所选模型为准），且目前处于**实验性 / 单测覆盖**状态，需自行配置 `SUBHUE_SOFA_DIR` 与 `SUBHUE_SOFA_MODEL` 并配合 16 kHz 干声与默认词典布局使用。

### 按需安装推荐字幕字体（开源 / 免费商用）

仓库本身**不含任何字体文件**，避免授权与体积问题；[docs/fonts.md](./docs/fonts.md) 整理了 **87 款**适合字幕与歌词的中/日/英推荐字体（**68 款**开源直链可一键按需下载，支持 `.zip`/`.7z` + **19 款**免费商用官方页面指引）。

默认下载到 `~/.local/share/subhue/fonts/`（跨项目复用且不污染系统）；如需让 Aegisub / VLC / 剪辑软件也能直接使用，可加 `--install-system`（仅写入当前用户字体目录，免管理员权限）：

```bash
subhue fonts list -H                                   # 查看全部推荐字体与分包
subhue fonts pull --pack starter --dry-run -H          # 预览默认包（思源黑体 CN/JP + Poppins + 文渊圆体 + M PLUS Rounded 1c + 静态 Nunito + 得意黑，~107 MB）
subhue fonts pull --pack starter --install-system      # 下载并一并安装到系统用户字体目录
subhue fonts pull --pack starter --force               # 强制更新到上游最新版
```

> **提示**：预置字体包包括 `starter`（通用清晰 + 中日英圆体 + Live 强调，~107 MB）、`rounded`（圆体/Vlog/动漫，~90 MB）、`lyric`（宋体/明朝/楷体，~118 MB）、`variety`（POP/综艺花字，~13 MB）、`complete`（**精选全风格合集**，23 款 ~258 MB，覆盖全部 13 套内置预设）及 `all-direct`（全部 68 款直链，~947 MB）。Windows 默认 `msyh.ttc` 缺少 `♪` 音符，Live / 歌词字幕建议优先安装 `starter` 或 `complete`。

---

## 隐私与数据流向

处理未公开视频、私有演唱或商业素材前，请先确认数据会去往哪里。`config.toml` 中 `policies.allow_cloud_upload` 默认为 `true`（仅在配置了对应云端 API Key 且选中该后端时触发上传）：

| 后端 | 接收端点 | 实际上传内容 | 远程清理 / 离线关闭 |
| --- | --- | --- | --- |
| `gemini` / `gemini-transcribe`（默认云端 `provider_chain` 首位为 `gemini`） | `generativelanguage.googleapis.com` | 切分后的代理视频或音频切片、提示词（`gemini-transcribe` 仅传音频与可选词表） | `remote_files.json` 追踪；`subhue cleanup --for <video> --include-remote` 删除远程文件 |
| `moss`（`api.mosi.cn`） | `api.mosi.cn/v1/audio/transcriptions` | 16 kHz 单声道 WAV（≤ 512 MB）、可选 `--keyterms` / `--ref` 提取的最多 20 个热词 | 同步直传无本地远程 ID；数据留存与训练政策以服务商条款为准 |
| `deepgram` | `api.deepgram.com/v1/listen` | 16 kHz 单声道 WAV | 数据留存与训练政策以服务商条款为准 |
| `assemblyai` | `api.assemblyai.com/v2/*` | 16 kHz 单声道 WAV | 数据留存与训练政策以服务商条款为准 |
| `host_agent` | 你的宿主 AI 客户端 | 切片视频 / 音频 / 关键帧拼图 | 由宿主客户端的隐私政策决定 |
| 本地离线（`qwen3-asr` / `faster-whisper` / `funasr` / `demucs` / `ctc` / `qwen3`） | 无（纯本机子进程） | **零媒体上传**（仅首次拉取模型权重访问 HF 或镜像源） | 全程离线运行 |

- **彻底禁用上传**：运行命令时传 `--offline`，或在 `config.toml` 中设置：
  ```toml
  [policies]
  allow_cloud_upload = false
  ```
  开启后，任何云端后端调用都会被 CLI 硬拦截并返回 exit `25`（`CLOUD_UPLOAD_DISABLED`）。
- **代理网络排查**：使用 `api.mosi.cn` 等第三方云端 API 上传大体积 WAV 时，若因本地代理触发 TLS 断连（exit `20`），请检查代理规则或加 `--offline` 改用本地引擎。
- **第三方留存政策**：`subhue` 本身不收集任何遥测数据；各云端 API 的数据留存时长、是否用于训练等条款完全取决于对应服务商，请在上传敏感素材前自行查阅其最新隐私政策。

---

## 核心特色

- **三条转写路径与自动选型**：统一输出同一份 Canonical IR，可切换 5 款云端后端（`gemini`、`gemini-transcribe`、`deepgram`、`assemblyai`、`moss`）、免 API Key 的宿主 Agent 直读模式（`host_agent` 三段式 `prepare`/`ingest`/`assemble`）以及 8 款纯本地离线 ASR（`qwen3-asr`、`faster-whisper`、`funasr`、`funasr-nano`、`cohere-asr`、`moss-local`、`kanaria`、`haas-ja`）。`subhue plan` 会在执行前展示各层级方案、缓存状态、许可证与隐私流向，按 CUDA 显存与语种自动选型，并将选型记录写入 `manifest.json`。
- **Live 歌词对账、声纹分离与多后端对齐**：支持 `[color=#HEX,...]` 应援色标记、跨脚本音素归一（`pypinyin` + `pykakasi`）与重复副歌对账；内置离线说话人分离（`funasr-campplus`、`wespeaker-resnet293`、`nemotron-3-diarization`，后者支持最多 8 人的重叠语音）与跨分片声纹重连；声学对齐按轨道分组执行，可选 `MMS_FA` CTC（20 ms）、`Qwen3-ForcedAligner`（80 ms）、`cohere`（10 ms，Apache-2.0）、实验性歌声专用 `sofa`（源码 MIT，需外置模型/词典且待真机实测）及 `dtw` / `anchor` 回退，并自动复用干声缓存。
- **语言无关全局 DP 断句与交叉复核**：`resegment --strategy auto` 内置全局动态规划（融合可选 88 语种 `punct-multilingual-small`/`base` CPU ONNX 边界概率、70 ms 能量谷值 + 有声基频重置及 SNR/BGM 自适应衰减、密度衰减的缓存镜头切点、通用成对括号保护）；`resegment --strategy agent --prepare` 直接输出可应用的 `suggested_groups` 与 `boundary_warnings`；冻结后支持 `proofread` 原位修字、`patch --realign-stale` 同进程重对齐、`drop-keyterm-echoes` 一键清幻觉与 `subhue serve` 常驻 NDJSON 会话；`review-clips --cross-check` 与 `transcribe --compare` 支持双后端交叉复核。
- **Oklab 渐变与 `libass` 原生舞台特效**：多色应援渐变在 Oklab 空间插值（避免发灰过渡），兼容 `libass` 原生渲染；支持 `fontTools` 双语字面框等重匹配（`suggest-fx --match-bilingual`）、`sample-region` 画面取色、卡拉 OK（`kf` / `swap` / `pop`）、逐字转场（`fade` / `wipe` / `focus`）、连续同轨淡入淡出抑制、闪烁粒子、同色系描边（`fixed` / `tint` / `match`）、MC 描边区分、入场标题卡（`title_card`）、顶部打 call 徽章（`calls`）与 `comment` 批注角色，并可通过 `style import-ass` 从已有 ASS 导入主题预设。全部 `.ass` 输出均带 UTF-8 BOM。
- **成片交付、质量门控与可逆精修**：`preview-frame` 输出拼图 PNG 与排版遥测 JSON；`burn` 支持原片直喂 `-i`、原子写入、安全区检测与 **HDR10 203 nits PQ** / HLG 透明层叠加；`mux` 支持 `.ttc` 字体集子集化零重编码封装 MKV；`translated_only` 缺译会直接拦截（`INCOMPLETE_TRANSLATION`），支持 `verify --strict` / `--require-ready` 回读验收、`import-sub --init` 无 ASR 建项与 Aegisub 往返三方合并保护、`import-transcript` 导入结构化 JSON、`relink` 重定位原片及 `stats` 统计耗时 / RTF / 峰值显存。
- **工作区隔离、批处理与自动回收**：每个视频独立存放在 `.subwork/runs/{slug}_{fingerprint8}/`（可通过 `[workspace].root` 迁出视频目录），各阶段带哈希脏检测、乐观锁、覆写前自动备份与 `rollback --to-rev N` 无损回退；支持按窗口筛选待译句、`glossary.json` 术语表提示、`batch --manifest` 失败隔离续跑、`gc` 按 TTL/LRU 清理暂存与过期切片（不会删除 IR 状态与补丁记录），以及云端白名单、故障切换和 Token 预算上限保护。

---

## 典型场景与差异化优势

### 典型使用场景

| 场景 | 推荐入口 / 预设 | 核心能力组合 |
| --- | --- | --- |
| **多歌手 Live / 音乐现场** | `live_concert` / `live_concert_local` + `live_concert_*` 预设 | 干声分离复用、`[color=...]` 应援色与重复副歌对账、分轨防撞、Oklab 渐变与舞台特效 |
| **番剧 / 动画（对白 + OP/ED）** | `anime` Profile + `anime.json` | `tr_top` + `split_orig_top` 上下分轨、`sample-region` Staff 表取色、`comment` 批注与标点清理 |
| **播客 / 访谈 / 会议** | `speech` / `zh_meeting_local` / `ja_speech_local` | 本地免上传、`campplus` / `wespeaker-resnet293` 声纹分离、重叠语音 `nemotron-3-diarization` |
| **解说 / 录屏 / 竖屏切片** | `commentary` / `screencast` / `short_clip` | 低 FPS 视觉抓 PPT 与术语、安全区检测、竖屏紧凑排版与 `web` 档输出 |
| **已有字幕精修 / 批量队列** | `import-sub --init` / `import-transcript` / `batch` | 免 ASR 建项、Aegisub 三方并发往返、无人值守 `plan --check` 预检与失败隔离续跑 |

### 差异化优势

- **解耦架构而非一次性脚本**：以版本化 Canonical IR 隔离“识别”与“对账 / 对齐 / 翻译 / 渲染 / 封装”，换后端、改画幅、调样式或补译文均无需从头重跑全片。
- **确定性边界与可逆审计**：重型推理在独立 venv 短生命周期子进程中运行，高风险操作（覆写、过期快照、缺译、云端上传、非商用权重）由 CLI 代码级拦截，并保留 `manifest.json` 决策日志、乐观锁与无损回滚。
- **不绑定单一模型或厂商**：同一套工作流既可用云端多模态，也可由宿主 Agent 直接读取音视频，或全本地离线推理；支持 `provider_chain` 回退与双引擎交叉对照。
- **工程级成片交付而非裸文本**：原生适配旋转/SAR、VFR、5.1 中置声道提取、HDR10 203 nits PQ / HLG 透明叠加、`.ttc` 字体集子集化 MKV 封装、排版遥测与回读校验。

---

## 架构与数据流

```text
probe (可选) ──▶ transcribe ──▶ [reconcile --propose ──▶ view --with-ref ──▶ patch: reconcile_resolve]
                                      │
                                      ▼
                align ──▶ refine-timing (冻结 seg_id) ──▶ [view --compact ──▶ patch: translate_only]
                                      │
                                      ▼
                format-layout ──▶ suggest-fx ──▶ lint --fx-plan --strict ──▶ preview-frame ──▶ burn / mux
```

### 三条转写路径

| 路径 | 典型 Profile | 凭证 / 依赖 | 适用场景 |
| --- | --- | --- | --- |
| 云端多模态 / 音频 API | `live_concert` / `commentary` / `variety_drama` / `anime` / `screencast` / `short_clip` | `GEMINI_API_KEY` / `MOSS_API_KEY` / `DEEPGRAM_API_KEY` / `ASSEMBLYAI_API_KEY` | 需要视觉线索或免本地显存，`provider_chain` 自动回退 |
| 宿主 Agent 原生多模态 | `live_concert_agent`（`extends`） | 无（免 API Key） | 宿主支持直接读视频或「音频 + 关键帧拼图」（`prepare` 自动复用已有干声，也可先走本地 ASR 再用 `review-clips` 导出疑难短切片复核） |
| 纯本地离线 | `studio_mv` / `speech`（别名 `podcast`） / `fast_draft` / `live_concert_local` | 托管 venv + 本地模型 | 无 Key、禁用上传或传入 `--offline` |

内置 **9 个场景预设（Profile）**（支持 `extends` 继承与 `provider_chain` 有序回退）：`live_concert`、`studio_mv`（纯录音室附完整歌词时支持 `--skip-transcribe --ref`）、`variety_drama`（5.1/7.1 自动提取中置声道）、`anime`（对白 + OP/ED 混排）、`commentary`（0.5 FPS 视频口播/解说/Vlog）、`speech`（纯音频口播/访谈，旧名 `podcast` 保留为兼容别名）、`screencast`（0.3 FPS）、`short_clip`（默认 `web` 档）、`fast_draft`。另附常用预设别名与本地专精 Profile：`live_concert_agent`、`live_concert_local`、`zh_meeting_local`、`ja_speech_local`。

> 内置默认 `provider_chain` 中的云端后端仅包含 `gemini`（缺 Key 时自动回退到 `host_agent` / 本地后端）；`gemini-transcribe`、`deepgram`、`assemblyai` 与 `moss` 不在默认链中，需显式传 `--provider <name>` 或在 `config.toml` 自定义 Profile 中启用。未禁用上传且非 `--offline` 时，`subhue doctor` / `subhue plan` 会在 `recommendations` 中按需提示可选的 `GEMINI_API_KEY` / `MOSS_API_KEY` 升级项。

### 内置 13 套样式预设（`skill/templates/styles/`）

| 预设 | 适用场景 | 风格特点 |
| --- | --- | --- |
| `anime.json` | 动画 / 混排对白 + OP/ED | `M PLUS Rounded 1c` + `WenYuan Rounded SC`、`tr_top` + `split_orig_top` 分轨、副轨 `0.89x` |
| `landscape.json` | 通用横屏 | `WenYuan Rounded SC`、`tr_top`、`solid` 纯白译文 |
| `portrait.json` | 通用竖屏 | `Source Han Sans CN`、`82/58`、`fill` 描边、`bottom: 520` 安全区 |
| `square.json` | 通用方屏 | `Source Han Sans CN`、`70/48`、`bottom: 160` 安全区 |
| `live_concert_multi.json` | 通用多人 Live | `Source Han Sans CN`、`render_mode: "clip"`、`68/46`、中性多色 |
| `live_concert_amber.json` | 暖金清爽 Live | `M PLUS Rounded 1c` + `WenYuan Rounded SC`、`#663618` 描边、`glow_fx: false`、纯白 `\kf` 预扫色、`note8` 音符 |
| `live_concert_starry.json` | 粉紫星空 Live | `#480634` 主描边、`#901466` 副歌柔光、`#144672` MC 描边、`bezier_star4` 粒子、`accent_font: WenYuan Rounded SC` |
| `live_concert_kfx.json` | 番剧 OP / Live 逐字特效 | `karaoke_style: "swap"` 主边换色、`bezier_star4` 粒子、`hook_split_tone: true`、`accent_font: Smiley Sans` |
| `neon_flash.json` | 电子摇滚 / 霓虹 MV | 青粉色差重影（`chromatic_ghost`）、混排英文自动着色（`auto_latin_accent`）、菱形装饰横线（`accent_bar`）、`Source Han Sans JP/CN` + `Smiley Sans` |
| `rounded_soft.json` | 圆体 / Vlog / 轻松日常 | `Zen Maru Gothic` + `WenYuan Rounded SC`（对应 `rounded` 字体包） |
| `rounded_rose.json` | 番剧字幕组风圆体 | 纯白 + `#C77A77` 豆沙玫瑰描边、无阴影、无柔化淡入淡出、贴底 `24px`（对应 `rounded` 字体包） |
| `lyric_cinema.json` | 电影感 / 抒情歌词 | `Source Han Serif JP/CN` 柔和淡入淡出（对应 `lyric` 字体包） |
| `variety_pop.json` | 综艺 / 吐槽花字 | `Source Han Sans CN` + `accent_font: Smiley Sans` 高对比粗边（对应 `starter` / `variety` 包） |

> `subhue suggest-fx` 会按有效彩色像素面积采样画面主色自动推荐 `amber` / `starry` / `multi`，并按画面亮度自适应描边与柔光。所有内置预设仅引用清单中的 `SIL OFL 1.1` 开源字体（无商用字体授权隐患）；执行 `subhue fonts pull --pack starter`（~107 MB）即可覆盖默认与 Live 强调字体。

---

## 常用工作流

### 云端或离线流水线

```bash
# 1. 探测并建区（也可跳过，transcribe --for 会自动初始化）
subhue probe ./song.mp4

# 2. 转写（5.1/7.1 加 --center-channel；MOSS 等可加 --keyterms 或配合 --ref 自动提取热词）
subhue transcribe --for ./song.mp4 --profile auto --keyterms "MyGO!!!!!,Ave Mujica" --ref ./lyrics.txt

# 3. 参考歌词对账（不跳过转写，保留 MC 与现场变动；只提议不覆盖）
subhue reconcile --for ./song.mp4 --ref ./lyrics.txt --propose
subhue view --for ./song.mp4 --with-ref
subhue patch --for ./song.mp4 --file ./resolve_patch.json --dry-run
subhue patch --for ./song.mp4 --file ./resolve_patch.json

# 4. 分轨对齐并冻结结构（上游若为 MOSS / Gemini 等无词时间戳后端，演唱类建议显式 --aligner ctc）
subhue align --for ./song.mp4 --aligner auto
subhue refine-timing --for ./song.mp4

# 5. 滑动窗口 1:1 顺译（mode 写在 patch.json 内）
subhue view --for ./song.mp4 --compact --window 0:40
subhue patch --for ./song.mp4 --file ./tr_patch.json

# 6. 非破坏性折行、自动样式推荐（默认写入 .subwork/runs/<run>/fx_plan.json，含 review_items 与可选标题卡）、分字段字体体检与预览遥测
subhue format-layout --for ./song.mp4
subhue suggest-fx --for ./song.mp4 --title "Song Title" --subtitle "Artist"
subhue lint --for ./song.mp4 --strict
subhue preview-frame --for ./song.mp4 --scale 720p --contact-sheet 2x2

# 7. 试烧验收 -> 全片烧录 / 无损 MKV 封装（自动读取工作区内的 fx_plan.json；试烧与正式输出默认路径分离，默认不覆盖已有文件）
subhue burn --for ./song.mp4 --range 00:40-00:55
subhue burn --for ./song.mp4 --quality high --async
subhue wait --check
subhue mux --for ./song.mp4
subhue verify --for ./song.mp4 --file ./song.subhue.mp4 --strict
```

### 已知完整歌词的 MV / 自带特效 ASS 最短路径

`transcribe --ref` 中的 `--ref` 仅用于 ASR 提示/热词偏置（不会把文本强锁为歌词；本地 `qwen3-asr` 等引擎已默认不再从 `--ref` 自动注入全量热词，以免在片头/片尾纯器乐段产生回显幻觉）。对于已知完整歌词的 MV 或手写/自生成 `.ass`，直接走轻量路径：

```bash
# A. 已知完整歌词（歌词优先对齐 + 自动跳过静音片头/片尾 + 能量 QA；可选 --scan-unmatched auto 扫描未收录口白/ad-lib 候选）
subhue align-lyrics --for ./mv.webm --ref ./lyrics.txt --language ja --energy-report --scan-unmatched auto
subhue export --for ./mv.webm --format json --out ./lyrics_timed.json

# B. 自带/外部 .ass（免 .subwork 工作区，直接字体预检、结构校验、抽帧预览、烧录）
subhue fonts check-ass ./custom.ass --strict
subhue lint-ass ./custom.ass --audio ./mv.webm --energy-report
subhue preview-ass --for ./mv.webm --ass ./custom.ass --contact-sheet 2x2 --scale 720p
subhue render-ass --for ./mv.webm --ass ./custom.ass --quality high --dry-run
```

> 快速排错时可给 `doctor` / `plan` 加上 `--brief`，只输出关键决策与门禁摘要。

### 无云端凭据 / 已有字幕快速开始

无需 API Key 或 ASR 模型，即可从已有字幕直接排版、预览、导出、烧录或封装：

```bash
subhue probe ./video.mp4
subhue import-sub --for ./video.mp4 --file ./existing.srt --init --language en
subhue format-layout --for ./video.mp4
subhue preview-frame --for ./video.mp4 --scale 720p --contact-sheet 2x2
subhue verify --for ./video.mp4 --strict
```

执行前可先用 `subhue plan --for ./video.mp4 --profile auto` 查看最终路由、是否上传媒体、许可提醒（如 `MMS_FA` 的 `CC BY-NC 4.0`）与建议时长阈值；外部精修回传前可用 `subhue import-sub --for ./video.mp4 --file ./edited.ass --dry-run` 预览差异与三方并发冲突。

### 宿主 Agent 三段式（`host_agent`，免 API Key）

把大视频按目标 MB 压制切片，由宿主 Agent 逐片读入、经 Pydantic 强校验后拼回 `01_raw.json`：

```bash
# modality: video | audio | audio+keyframes（后者附带带时间戳的关键帧拼图）
subhue transcribe prepare --for ./song.mp4 --provider host_agent --modality audio+keyframes --max-chunk-mb 12
subhue transcribe ingest  --for ./song.mp4 --chunk 0 --input ./draft_000.json
subhue transcribe assemble --for ./song.mp4
```

如果某一分片触发策略拦截，可加 `--local-fallback` 用本地引擎补齐该分片。中断后重跑 `prepare` 会复用媒体输入和分片范围均匹配的草稿，可用 `resume-brief` 查看待处理分片。切换音轨或改变分片范围后，受影响的草稿需要重新导入，旧草稿会保留；从旧版升级后，已有计划仍可继续完成，若重新运行 `prepare`，受影响的分片可能需要重新导入草稿。

---

## 命令与退出码速查

配置优先级：`CLI 参数 > ./config.toml > ~/.config/subhue/config.toml > 内置默认`（模板见 [config.example.toml](./config.example.toml)）。密钥仅走环境变量、项目 `./.env` 或全局用户 `.env`（Windows：`%APPDATA%\subhue\.env`；Linux/macOS：`~/.config/subhue/.env`；模板见 [.env.example](./.env.example)），严禁写入 `config.toml`。

**输出格式**：默认 `auto`（TTY 终端自动使用 `human` 精简排版与字体下载进度条；管道、重定向或 `CI=true` 时自动输出紧凑单行 `json`）。可显式传 `--output-format auto|json|pretty|human`，或快捷开关 `--json`、`--pretty`、`--human` / `-H`（优先级：`CLI 参数 > 环境变量 SUBHUE_FORMAT > config.toml [cli] format > auto`）；AI Agent 若运行在 PTY 伪终端宿主中，建议显式加 `--json` 或设 `SUBHUE_FORMAT=json`。`human` 模式支持 `doctor`、`env status`、`models status`、`fonts`、`status` / `wait`、`resume-brief`、`lint`、`install-skill` / `update-skill`、`--version` 与错误输出，其余命令默认输出缩进 JSON。仅在 TTY 且未设 `NO_COLOR` 时启用极简 ANSI 颜色。

| 类别 | 命令 |
| --- | --- |
| 环境与依赖 | `doctor [--brief]`、`env status\|install\|remove`、`models status\|catalog\|pull`、`fonts list\|status\|pull\|install-system\|remove\|check-ass [--brief\|--strict]`、`install-skill`、`update-skill` |
| 工作区与运维 | `probe`、`plan [--brief]`、`batch`、`serve [--keepalive\|--no-keepalive]`、`resume-brief`、`stats [--diagnose] [--all]`、`status`、`wait [--check]`、`cancel`、`relink`、`cleanup [--level scratch\|media\|stems\|all] [--dry-run] [--include-remote] [--include-previews]`、`gc [--dry-run]` |
| 流水线 | `transcribe [prepare\|ingest\|assemble] [--overwrite\|--run-name\|--compare\|--prefetch-shots]`、`align-lyrics [--energy-snap\|--energy-report\|--detect-adlibs\|--scan-unmatched\|--cross-aligner]`、`diarize`、`reconcile`、`resegment [--strategy auto\|agent] [--regroup\|--no-regroup] [--boundary-model <dir>\|--no-boundary-model] [--use-prosody\|--no-prosody] [--only-long] [--dry-run]`、`align [--scoped\|--only-stale\|--seg-ids\|--stage\|--allow-invalidate-downstream\|--force]`、`prefetch-shots [--fps] [--async]`、`refine-timing [--preserve-cues\|--pause-ms\|--shots-fps\|--async]`、`unfreeze`、`format-layout [--cps-relief]`、`shift` |
| 交互与体检 | `view [--stage] [--untranslated-only --limit N]`、`inspect [--emit-patch\|--unmatched-emit-patch]`、`review-clips [--range]`、`translate export\|import [--auto-split-punct]`、`patch --file <path\|-> [--rebase] [--realign-stale]`、`waive --seg <id> [--code <code>] --reason <text> [--clear]`、`drop-keyterm-echoes [--dry-run]`、`rollback`、`diff`、`lint [--fail-on-warning] [--energy-qa] [--energy-report] [--compare-ir]`、`lint-ass [--audio] [--energy-qa] [--energy-report] [--fix-floats] [--verbose-fonts]`、`verify [--bilingual-order] [--require-ready] [--energy-qa]` |
| 交付 | `style list\|save\|import-ass`、`fx-plan accept-baseline`、`suggest-fx [--bilingual-order]`、`sample-region`、`export [--bilingual-order] [--allow-incomplete] [--plain-name]`、`import-sub [--init\|--dry-run]`、`import-transcript [--dry-run\|--overwrite]`、`preview-frame [--bilingual-order] [--sample-strategy even\|bright]`、`preview-ass [--contact-sheet] [--strict-fonts]`、`render-ass [--range] [--strict-fonts] [--dry-run]`、`burn [--codec auto\|h264\|hevc\|av1] [--crf N] [--maxrate] [--dry-run] [--bilingual-order] [--overwrite]`、`mux [--bilingual-order] [--overwrite]` |

| 退出码 | 含义 | 处理建议 |
| --- | --- | --- |
| `0` | 成功 | 读取输出并继续（非 TTY 或 `--json` 模式为 JSON） |
| `2` | 参数 / Schema / `REVISION_CONFLICT` / `STALE_SNAPSHOT` | 修正字段，重跑 `view` 取新版本，或重跑下游阶段 |
| `10` | 依赖 / FFmpeg / 权重 / 密钥 / 字体缺失 | 按提示安装依赖或切换降级方案 |
| `20` | 网络 / 限流 | 稍后配合 `--resume` 重试（上传 `api.mosi.cn` 若遇代理 TLS 断连可检查代理规则或改用 `--offline`） |
| `25` | 策略 / 版权拦截 | 仅对被拦分片切本地补片（`--fill-blocked-chunks` / `--local-fallback`） |
| `30` | 磁盘 / 显存 / 硬件不足 | 清理空间（烧录需 `1.2×` 原片大小）或降档 |
| `40` | 云端 Token 预算熔断 | 停止云端调用，复用缓存或转本地 |

---

## Agent Skill

内置 Skill 位于 [skill/](./skill/)（精炼的 [SKILL.md](./skill/SKILL.md)、4 份 `references/` 手册与 13 套预设），发布包已自带无需克隆仓库：

```bash
subhue install-skill --detect               # 只读探测本机已有宿主 Skill 目录（加 --all 查看完整清单）
subhue install-skill                        # 默认装入 ~/.agents/skills/subhue
subhue install-skill --host workbuddy       # 直接按宿主 ID 安装（无需手动拼路径）
subhue install-skill --dest /path/to/skills/subhue
subhue update-skill --dry-run               # 预览所有已安装副本的变更（等价于 install-skill --update --dry-run）
subhue update-skill                         # 同步更新所有已安装副本并清理新版已移除的文件
```

默认安装到通用目录 `~/.agents/skills/subhue`；建议 Agent 先用 `--detect` 探测并向用户确认全局、项目级或自定义 `--dest`。`--detect` 内置覆盖 Claude Code、Codex、Cursor、CommandCode、Gemini / Antigravity、GitHub Copilot、OpenCode、Windsurf、Cline、Roo Code、Kilo Code、Kiro、Continue、Factory Droid、OpenClaw、WorkBuddy、CodeBuddy、Qoder、Trae、Qwen Code 等常见宿主的全局与项目级目录。

后续升级 `subhue` 后，只需执行：

```bash
uv tool upgrade subhue   # 或 pipx upgrade subhue / pip install -U subhue
subhue update-skill      # 自动发现并同步已安装的 Skill（含自定义 --dest 记录）
```

> 安装时会写入 `.subhue-skill-manifest.json` 并在 `~/.local/share/subhue/installed_skills.json` 记录路径；`update-skill` 仅清理 manifest 中记录且新版已移除的旧文件，不会误删用户自定义文件。

---

## 延伸阅读与开发

- [AGENT_INSTALL.md](./AGENT_INSTALL.md) — 面向 AI Agent 的安装规范与故障排查
- [ROADMAP.md](./ROADMAP.md) — 里程碑进度、后端验证矩阵与待办路线图
- [docs/fonts.md](./docs/fonts.md) — 中日英开源/免费商用字幕字体推荐清单与一键按需下载说明
- [docs/benchmarks.md](./docs/benchmarks.md) — 单机参考记录、可复现冒烟检查入口与跨平台兼容性说明
- [CHANGELOG.md](./CHANGELOG.md) — 版本变更记录
- [subhue.md](./subhue.md) — 初始架构设计方案

### 本地检查与发版

先安装 FFmpeg 和 ffprobe，确保 FFmpeg 提供 `ass`、`zscale` 滤镜及 `libx264`、`libx265` 编码器。以下命令使用 `uv.lock` 中的开发工具版本。

```bash
uv sync --locked --dev
uv run --locked ruff check .
uv run --locked ruff format --check .
uv run --locked ty check
uv run --locked pytest -q -ra
uv run --locked python scripts/smoke_repro.py --with-ffmpeg
```

[CI](./.github/workflows/ci.yml) 在 Ubuntu 上测试 Python 3.11 和 3.14，在 Windows 上测试 Python 3.14。测试覆盖单元测试、[黄金集指标](./tests/golden/)（WER / CER / 边界 MAE）、真实 FFmpeg 回归（旋转与 SAR 探测、5.1 中置提取、切镜检测、HDR10 203 nits PQ 叠加、异步试烧与封装）及 [合成冒烟检查](./scripts/smoke_repro.py)。

在分支上手动运行 [Release](./.github/workflows/release.yml) 可演练完整 CI、构建和 [wheel 安装检查](./scripts/smoke_wheel.py)。正式发版前同步提交 `pyproject.toml` 和 `uv.lock`，待分支 CI 通过后再推送与项目版本一致的 `v` 标签（推荐使用 `uv run --locked python scripts/release.py`）。工作流先发布到 PyPI，成功后再用同一批文件创建 GitHub Release。手动选择 `v` 标签运行也会触发发布。

> 项目目前处于 `0.x` Alpha 阶段，功能仍在持续迭代；重大改动会先通过 `rc` 预发布版本验证，详见 [ROADMAP.md](./ROADMAP.md)。

## 致谢

以下开源与社区项目在 ASS 卡拉 OK 特效设计、转场节奏与双语排版算法上给予了本项目重要启发（本项目仅借鉴其视觉设计与数学思路，所有功能均在 Python 中独立重写，兼容 `libass` 且未复制其源码或矢量路径常量）：

- [Seekladoom/Seekladoom-ASS-Effect](https://github.com/Seekladoom/Seekladoom-ASS-Effect) — 三段式主边换色卡拉 OK、逐字交错淡入淡出、遮罩分色与中日字体搭配经验。
- [Seekladoom/Aegisub-Karaoke-Effect-481-Templates](https://github.com/Seekladoom/Aegisub-Karaoke-Effect-481-Templates)（原整理自 `huyhuu.com`）— 音节弹性高亮、粒子闪烁与音乐符号矢量效果思路。
- [matsuzakasatou01/geometry](https://github.com/matsuzakasatou01/geometry)（库与脚本 GPL-3.0，模板与文档 CC BY-NC-SA 4.0）— 连续句淡入淡出抑制、双语渐变宽度对齐、散景对焦模糊转场、分层随机分布与双语字面框等重匹配公式思路。

## License

`MIT OR Apache-2.0` — 详见 [LICENSE-MIT](./LICENSE-MIT) 与 [LICENSE-APACHE](./LICENSE-APACHE)。
