# `subhue`：多引擎 ASR 字幕制作与烧录工具全面设计方案（Python CLI + Agent Skill）

> [!NOTE]
> 本文档为初始架构设计方案；最新 CLI 用法、样式预设、验证矩阵与基准数据请以 [README.md](./README.md)、[ROADMAP.md](./ROADMAP.md)、[docs/benchmarks.md](./docs/benchmarks.md) 及 [skill/SKILL.md](./skill/SKILL.md) 为准。

本文档定义一套面向 AI Agent 编排、兼顾人工精修与成品视频压制的字幕制作工具 **`subhue`** 完整架构。核心架构原则为：**以标准中间表示层（Canonical IR）彻底解耦上游识别引擎与下游加工链路；将媒体探测、多视频隔离、推理子进程调度、声学对齐、色彩渐变数学与视频烧录等确定性重活下沉至 Python CLI；将意图路由、参考歌词与应援色裁决、严格 1:1 顺译与特效审美决策沉淀至 Agent Skill。** 全链路原生兼容三种运行形态：**云端多模态 API**、**宿主 Agent 原生多模态（反转控制）** 以及 **纯本地离线音频 ASR + 纯文本 Agent**。

## 1. 总体架构与治理原则

### 1.1 端到端不可变快照流水线与下游失效感知

整条链路采用“不可变阶段快照 + 追加式补丁日志 + 哈希失效检测 + 结构冻结”设计，所有阶段产物均落在独立隔离工作区内，绝不原地覆盖原始媒体或破坏历史状态：

1. **环境与媒体探测（`doctor` / `probe`）：** 检测本机硬件（GPU/CUDA/硬编码器）、`ffmpeg`/`ffprobe` 及 `libass`/`zscale`/`scdet`/`dynaudnorm` 等关键滤镜、已装隔离环境、本地权重与字体库；探测素材音视频属性（PTS 偏移、VFR、旋转元数据 `displaymatrix`、SAR 非方像素、多声道、HDR、有效显示画幅），初始化隔离工作区并估算云端/压制成本。
2. **多源转写（`transcribe` / `transcribe prepare|ingest|assemble`）：** 支持本地 ASR、云端 API、原生多模态视频/音频模型，以及**宿主 Agent 原生多模态反转模式（`host_agent`）**；统一经 Adapter 或 `ingest` 闸门归一化，完成分片边界去重缝合与跨片新说话人归并后产出 `01_raw.json`。纯本地 Live 场景支持在转写前提前分离立体声干声并缓存至 `stems/` 供后续对齐复用。
3. **局部参考提案（`reconcile --propose`，可选）：** 针对普通或带 `[color=#HEX,...]` 应援色标记的参考歌词/台本，在打平的跨脚本读音流上做支持重复副歌的多对多（1:1 / 1:N / N:1）局部匹配，**只生成候选提案与冲突告警，不覆盖主数据**，产出 `02_proposed.json`。
4. **Agent 语义与颜色裁决（`view --with-ref` → `patch --mode reconcile_resolve`）：** Agent 结合转写原文、冲突信号与必要时的抽帧画面（无视觉能力时按需交由用户确认），逐维度裁决文本、应援色、译文及合并/拆分提案（1:N 拆分同步写入按字素占比分配的非重叠占位时间），产出 `03_resolved.json`。
5. **分轨声学对齐（`align`）：** 按 `track` 分组隔离执行声学对齐（默认主力 `Qwen3-ForcedAligner-0.6B`，优先复用 `stems/` 干声缓存），结合 VAD 有效发声区间约束防止长间奏“吸词”，为已拍板的真实文本赋予精准字/词级边界，产出 `04_aligned.json`。
6. **时序与结构定型（`refine-timing`）：** 执行停顿重断句（仅作用于 `speech`，默认锁定 `singing` 歌词行边界）、VAD 收口、切镜吸附与同轨消重叠，产出 `05_timed.json`。**自本阶段完成后，`segments` 数量与 `seg_id` 彻底冻结。**
7. **Agent 1:1 顺译与校对（`view --compact` → `patch --mode translate_only`）：** 按滑动窗口分批执行无剧透顺译，每次补丁经 `base_revision` 乐观锁校验并记入追加式 `patches/` 日志（支持 `rollback` 单步回退），产出 `06_translated.json`。
8. **非破坏性视觉排版与自动体检（`format-layout` → `lint`）：** 严禁增删合并句子，且**不改写逻辑原文 `text` 与 `translations`**；按有效显示画幅将字素安全折行结果写入独立派生字段 `layout`，执行防闪烁间隙吸附、最短时长补足，并完成幻觉、语速、重叠、漏翻与字体体检，产出 `07_formatted.json`。
9. **特效导出、视觉验收与安全回导（`export` + `preview-frame` / `import-sub`）：** 结合 Agent 编写的声明式 `fx_plan.json` 渲染 Oklab 多色渐变 ASS/SRT/VTT，支持 `--editable` 可编辑模式往返 Aegisub 精修与变更自动对账回导；`preview-frame` 同时输出单帧/拼图 PNG 与**结构化排版遥测 JSON**，兼顾视觉 Agent 看图与纯文本 Agent 指标自检 + 人工一眼确认。
10. **硬字幕烧录与无损软封装（`burn` / `mux`）：** 共享与 `preview-frame` 一致的 `libass` 管线与字体目录，支持片段试烧、无损音轨/章节直通、HDR 亮度衰减适配/色调映射、VFR 透传、纯音频配封面合成及支持 `.ttc` 字体集提取的子集化 MKV 封装。

### 1.2 四层决策优先级（防止 Agent 失控）

全系统执行自上而下的覆盖链，上一层永远覆盖下一层：

1. **当前对话中用户的显式指定（最高）：** 明确指定引擎、对齐器、编码器或参数（如 `--provider host_agent`、`--offline`）时必须遵从，仅在客观环境不满足时报错提示，绝不偷换。
2. **多级配置策略与预设 Profile：** 按 `CLI 参数 > 项目 ./config.toml > 用户全局 ~/.config/subhue/config.toml > 内置默认` 合并，支持 `extends` 继承与 `provider_chain` 有序回退链，固化隐私开关、确认门控、依赖安装策略、云端硬熔断上限、场景套餐与烧录默认参数。
3. **CLI 客观约束与确定性过滤：** 由 `doctor` / `probe` 自动处理硬件能力、云端密钥可用性、量化降级、PTS/VFR/旋转与 SAR 补偿、横竖屏排版参数及超 11 语种自动回退 CTC。
4. **Agent 内容感知路由（兜底）：** 仅在用户未指定且配置为 `auto` 时，由 Agent 根据素材特征选择 7 大正交内置场景 Profile 之一，并由 `provider_chain` 结合可用凭证与宿主多模态能力命中首选后端。

### 1.3 三方职责分工

| 决策与执行域 | 归属方 | 具体边界 |
| --- | --- | --- |
| **偏好、隐私与预算红线** | 用户 + 多级 `config.toml` | 云端上传开关、确认门控、自动安装策略、云端 Token 硬上限、自定义继承 Profile、共享色表 `palette.json`（密钥仅走环境变量/`.env`/系统凭据库） |
| **确定性计算与工程兜底** | Python CLI | 多视频隔离与锁管理、补丁日志与脏快照追踪、干声缓存复用、托管环境与便携 FFmpeg 安装、抽轨与 PTS/旋转校正、控体积代理分片与 `ingest` 强校验、隔离推理子进程、跨脚本多对多读音提案、分轨对齐与间奏约束、Oklab 渐变与自适应 `\clip` 计算、排版遥测计算、凭据脱敏、HDR/路径安全烧录与 `.ttc` 子集封装 |
| **语义、审美与异常裁决** | Agent + Skill | 方案汇报确认、（可选）利用自身原生多模态能力逐片转写并 `ingest`、跨片新说话人归并、歌词/颜色/译文冲突裁决、专有名词纠错、严格 1:1 顺译、编写 `fx_plan.json`、拼图/遥测验收（无视觉能力时引导用户确认）、版权拦截单分片补救调度 |

## 2. 多视频工作区隔离、并发、版本演进与异步生命周期

针对 Agent 工作目录下常存在多个视频并行或先后制作字幕的场景，采用“项目级共享资产 + `.subwork/` 内按视频物理隔离 + 追加补丁日志 + 无锁任务文件”结构：

```text
project_dir/
├── config.toml                       # 项目级配置（共享，严禁存 API Key）
├── palette.json                      # 歌手应援色与视觉特征映射表（多视频共享）
├── glossary.json                     # 专有名词与称呼术语表（多视频共享）
├── fonts/                            # 项目自带字体目录（多视频共享）
├── song01.mp4
├── song02.mp4
└── .subwork/
    ├── jobs/                         # 每异步任务独立 JSON，零写锁竞争
    │   ├── job_8a2f.json
    │   └── job_9c1d.json
    └── runs/
        ├── song01_a3f9c1bc/          # 视频 1 专属隔离工作区
        │   ├── .lock                 # 单视频写操作互斥锁（filelock）
        │   ├── manifest.json         # 阶段状态、revision、upstream_hash 脏检测账本
        │   ├── 01_raw.json
        │   ├── 02_proposed.json
        │   ├── ...
        │   ├── 07_formatted.json
        │   ├── patches/              # 追加式补丁审计日志（支持 rollback）
        │   │   ├── rev_0001.json
        │   │   └── rev_0002.json
        │   ├── stems/                # 立体声干声分离缓存（transcribe 与 align 跨阶段共享）
        │   │   └── vocals_stereo.wav
        │   ├── chunks/               # 代理切片、host_agent 草稿与哈希缓存
        │   ├── remote_files.json     # 仅登记该视频上传的云端 File API URI
        │   └── burn_stage/           # 仅暂存 ASS 与 fonts 的纯 ASCII 目录
        └── song02_8b2e04e1/          # 视频 2 专属隔离工作区（互不干扰）
            ├── .lock
            ├── manifest.json
            └── ...
```

* **子目录命名（`{safe_slug}_{fingerprint8}`）：** `safe_slug` 将原文件名清洗为纯 ASCII（小写字母、数字、下划线，上限 24 字符）；`fingerprint8` 采用**快速采样指纹**（`文件总字节数 + 头/中/尾各 1MB` 哈希前 8 位），毫秒级完成，既避免同名覆盖与片源重新导出后的缓存污染，又避免大文件全量哈希卡顿。同一视频需多版本分支时支持 `--run-name` 追加后缀。
* **并发与自动绑定：** 跨视频天然可并发（如 `song01` 后台 `--async` 烧录的同时，`song02` 前台转写与翻译）；同视频通过 `.lock` 防并发写冲突（只读命令不加锁）。所有子命令均支持 `--for VIDEO_PATH` 自动反查隔离区，或 `-w WORK_DIR` 显式绑定。
* **干声缓存跨阶段共享（`stems/`）：** 无论立体声 Demucs/MDX 干声分离是在 `transcribe` 阶段（如 `live_concert_local` 或 `provider_chain` 回退至本地 ASR 时）还是在 `align` 阶段首次触发，分离产物均按音频流指纹缓存至 `stems/vocals_stereo.wav`，后续步骤命中即复用，杜绝重复耗时分离。
* **追加式补丁日志、乐观锁与下游脏快照检测：**
  * 滑动窗口翻译等高频分批写入操作不直接破坏历史状态：每次 `patch` 必须校验 `base_revision`（乐观锁防并发/重试覆盖），先将增量操作持久化至 `patches/rev_XXXX.json` 再原子刷新目标快照，支持 `patch --dry-run` 预检与 `subhue rollback --to-rev N` 无损单步回退。
  * `manifest.json` 为每个阶段快照记录 `sha256` 与 `upstream_hash`。一旦用户或 Agent 回改上游快照（如回改 `03_resolved.json` 或执行 `shift`），所有依赖它的下游快照自动标为 `stale: true`；`export`、`burn`、`mux` 与 `resume-brief` 检测到 `stale` 时默认阻断或醒目告警，防止用过期产物压制成品。
* **异步任务生命周期与崩溃自愈：**
  * 每个 `job_xxxx.json` 记录 `pid`、`pgid`（进程组 ID）、工作区路径与心跳时间戳；
  * 提供 **`subhue cancel JOB_ID`**，终止整个进程树（防止主进程退出但底层 `ffmpeg` 或推理子进程残留吃满资源）并清理残余 `.part` 文件；
  * `status`、`wait` 与 `resume-brief` 内置 **PID 存活探活**：发现记录进程已退出但状态仍为 `"running"` 时，自动翻转为 `"crashed"`、释放僵尸锁并提示安全续跑。
* **跨会话续接（`resume-brief`）：** 不带参数时扫描所有运行区返回未完成视频总览表（含 `stale` 标记、已入库分片进度与异常任务）；带 `--for VIDEO_PATH` 返回该视频的详细恢复上下文，新开 Agent 会话几百 Token 即可无缝接力。

## 3. 技术栈、依赖隔离与托管环境管理

### 3.1 依赖分层与进程隔离（基于 `uv`）

* **轻命令极速响应：** 严禁在顶层模块导入任何重型推理库，确保 `probe`、`view`、`patch`、`rollback`、`lint`、`shift`、`resume-brief`、`transcribe ingest` 启动耗时维持在 **50 至 120ms**。
* **极轻纯 Python 并入 `core`：** 将体积仅十余 MB、无 C++/CUDA 坑的读音库（`pypinyin`、`pykakasi`）与 Unicode 字素切分库（`regex`）直接纳入默认 `core`。
* **重型引擎独立 venv + 短生命周期子进程：** 为防止 `torch`、`transformers`、`torchaudio`、`numpy` 版本冲突及 CUDA 显存碎片残留，重型扩展统一由 CLI 安装至 `~/.local/share/subhue/envs/EXTRA/` 独立环境，执行时由 `core/runner.py` 拉起子进程通过 JSON 交互，**子进程退出即由操作系统 100% 释放显存**。

| 依赖组 | 核心库 | 部署位置与职责 |
| --- | --- | --- |
| **`core`（默认必装）** | `typer`、`pydantic` (v2)、`httpx`、`pysubs2`、`rapidfuzz`、`tomllib`/`tomli`、`filelock`、`regex`、`Pillow`、`fonttools`、`pypinyin`、`pykakasi` | 主 CLI 环境：全套确定性命令、云端 API、`host_agent` 分片准备/入库/拼装、跨脚本多对多读音对账、字素安全折行、字体测量与 `.ttc` 子集化、Oklab 渐变 ASS 渲染、排版遥测、FFmpeg 调度 |
| **`align-qwen`** | `qwen-asr`、`torch`、`onnxruntime`（Silero VAD） | 独立 venv：主力对齐 `Qwen3-ForcedAligner-0.6B` 及本地 `Qwen3-ASR` |
| **`align-ctc`** | `torchaudio` / Meta MMS CTC / Wav2Vec2 | 独立 venv：超出 11 语种的小语种覆盖与 20ms 级超细歌词对齐回退 |
| **`local-asr`** | `faster-whisper`、`funasr` | 独立 venv：离线转写、Anchor ASR 与版权拦截单分片补片 |
| **`vocal-sep`** | `demucs` / `audio-separator` (MDX-Net) | 独立 venv：强 BGM 与 Live 立体声干声分离 |

### 3.2 托管依赖、模型权重与 FFmpeg 兜底

* **托管环境与权重（禁止 Agent 静默 `pip install`）：**
  * `subhue env status` / `subhue env install EXTRA --cuda auto --async` / `subhue env remove EXTRA`：根据 `doctor` 探测到的 NVIDIA CUDA 版本、Apple Silicon（MPS）或 CPU 自动匹配正确的 PyTorch Wheel 源，彻底杜绝装错 CPU 版或污染主环境。
  * `subhue models status` / `subhue models pull NAME --async`：显式管理本地权重（支持 `HF_ENDPOINT` 镜像与缓存目录），禁止转写或对齐阶段静默下载 GB 级权重触发超时。
  * 仅装 `core` 却触发重型能力时，返回退出码 `10` 与结构化 `DEPENDENCY_MISSING`（含预估体积、安装命令及免安装云端/宿主多模态/粗轴降级选项），按 `auto_install_policy`（默认 `ask`）交由用户二选一。
* **FFmpeg 深度体检与缺失兜底：**
  * `doctor` 不仅查 `ffmpeg`，还必须同时核验 **`ffprobe`、`libass`（`ass`/`subtitles` 滤镜）、`zscale`（HDR 色彩转换）、`scdet`、`dynaudnorm` 及可用硬编码器**。
  * 查找优先级：`config.toml 显式路径` → `托管便携版 (~/.local/share/subhue/bin/)` → `系统 PATH`。
  * 缺失或版本残缺（如无 `libass`）时，纯文本/IR 命令（`reconcile`、`view`、`patch`、`rollback`、`format-layout`、`lint`、`export`）照常放行；媒体命令返回退出码 `10`（`BINARY_MISSING`），支持通过 **`subhue env install ffmpeg --async`** 免管理员权限下载约 120MB 的完整静态构建（带 `ffprobe`、`libass` 与 `zscale` 并做 SHA-256 校验），或按 OS 提示使用 `winget` / `brew` / `apt` 全局安装。

### 3.3 代码仓库结构

```text
subhue/
├── pyproject.toml                  # uv 依赖分层与 CLI 入口（PyPI 包名与命令名统一为 subhue）
├── config.example.toml             # 策略、熔断、7 大正交内置 Profile（支持 provider_chain 与 extends）、烧录配置
├── src/subhue/
│   ├── cli/                        # Typer 薄壳（stdout 纯 JSON + Windows UTF-8 锁死）
│   │   ├── main.py
│   │   ├── env_cmd.py              # doctor / env / models / install-skill
│   │   ├── workspace_cmd.py        # probe / resume-brief / status / wait / cancel / cleanup
│   │   ├── pipeline_cmd.py         # transcribe (含 prepare/ingest/assemble) / reconcile / align / refine-timing / format-layout / shift
│   │   ├── edit_cmd.py             # inspect / view / patch / rollback / diff / lint
│   │   └── io_cmd.py               # export / import-sub / preview-frame / burn / mux
│   ├── schema/
│   │   ├── ir.py                   # Canonical IR v1.0.0、Pydantic 不变量、migrate_ir() 兼容钩子
│   │   ├── patch.py                # 3 模式补丁协议（含 base_revision 乐观锁与 1:N / N:1 提案采纳）
│   │   ├── fx_plan.py              # 声明式特效、输出模式、图层防撞与安全区 Schema
│   │   └── response.py             # 摘要 JSON、退出码、排版遥测与自愈错误模型
│   ├── media/
│   │   ├── ffmpeg.py               # 深度体检、ffprobe（含旋转/SAR/HDR/VFR/PTS）、安全抽轨、中置提取、dynaudnorm
│   │   ├── chunker.py              # VAD 静音谷底切片器、按目标 MB 控码率代理压制器、audio+keyframes 关键帧拼图导出
│   │   ├── vocal_sep.py            # 立体声干声分离（隔离 Worker 封装 + stems/ 缓存复用）
│   │   └── burner.py               # 共享 libass 管线、无软链暂存区、HDR 亮度适配/色调映射、VFR/封面烧录、无损 mux
│   ├── providers/
│   │   ├── base.py                 # Provider 抽象基类与能力位契约
│   │   ├── host_agent.py           # 宿主 Agent 原生多模态反转协议：prepare / 扁平草稿 ingest 强校验 / assemble 缝合
│   │   ├── gemini.py               # 原生多模态 API：角色锚定、并发切片与中点缝合、局部新说话人标记、RECITATION 捕获、熔断与清理
│   │   ├── qwen_asr.py             # Qwen3-ASR 本地 Adapter（含演唱与方言）
│   │   ├── whisper.py              # Faster-Whisper / WhisperX Adapter
│   │   ├── funasr.py               # FunASR / SenseVoice Adapter
│   │   └── cloud_asr.py            # Deepgram / AssemblyAI Adapter
│   ├── align/
│   │   ├── color_markup.py         # [color=#HEX,...] 应援色与成对双语解析器（字素索引）
│   │   ├── phonetic.py             # 中/日/英跨脚本读音归一（pypinyin + pykakasi + 假名/英文借词映射）
│   │   ├── reconcile.py            # 迭代遮罩 Smith-Waterman 多对多局部提案引擎（支持重复副歌与跨度惩罚）
│   │   ├── normalize.py            # CTC 专用非破坏性文本规范化与回映表
│   │   ├── qwen3.py                # 默认主力：Qwen3-ForcedAligner-0.6B（按 track 分组 + VAD 间奏护栏）
│   │   ├── ctc.py                  # 回退引擎：Meta MMS / Wav2Vec2
│   │   ├── anchor.py               # 路线 B：Anchor ASR + 序列比对嫁接
│   │   └── dtw.py                  # 路线 C：Cross-Attention DTW
│   ├── postprocess/
│   │   ├── timing.py               # refine-timing：停顿重断句（锁 singing）、VAD 收口、切镜吸附、消重叠
│   │   ├── layout.py               # format-layout：非破坏性横/竖/方屏字素安全折行、防闪烁吸附、最短时长补足
│   │   ├── shift.py                # 全局/分章节时间轴平移
│   │   └── linter.py               # 幻觉、复读、CPS、重叠、漏翻、脏索引、字体缺失体检
│   ├── export/
│   │   ├── color_math.py           # Oklab 色彩空间插值、相对亮度计算、RGB↔ASS BGR 转换
│   │   ├── fonts.py                # 本机字体扫描校验、FreeType 包围盒测量、支持 .ttc 的 fonttools 子集化
│   │   ├── ass_renderer.py         # 有效画幅 PlayRes、char/固定步数 clip 渐变、多层防撞、安全区避让、--editable
│   │   ├── srt_vtt.py              # SRT / WebVTT 导出
│   │   └── importer.py             # 识别 #orig / #tr:* 忽略 #fx 的 Aegisub/SRT 变更对账回导
│   └── core/
│       ├── workspace.py            # 采样指纹、隔离区定位、filelock 写锁、manifest 脏状态账本、patches 日志
│       ├── env_manager.py          # 独立 venv 与便携 FFmpeg 托管安装、CUDA 自动匹配
│       ├── runner.py               # 短生命周期隔离推理子进程调度器
│       ├── jobs.py                 # 单文件任务队列、PID 探活、进程树 cancel
│       ├── cache.py                # 内容哈希缓存、stems 缓存与 --resume
│       ├── sanitize.py             # 强制凭据与敏感 URL 脱敏过滤器
│       └── config.py               # 四层合并配置加载（隔离密钥）、extends 继承解析、provider_chain 路由、熔断与重试
├── skill/
│   ├── SKILL.md                    # 精炼核心指令（不超过 200 行）
│   ├── references/
│   │   ├── ir-and-patch.md
│   │   ├── providers-and-profiles.md
│   │   ├── translation-and-reconcile.md
│   │   └── fx-and-burn.md
│   └── templates/
│       └── styles/                 # 横屏/竖屏/方屏与多歌手 Live ASS 预设模板
└── tests/
    ├── unit/
    └── golden/                     # 7 类真实切片黄金回归集 + 宿主多模态/离线/并发/取消/HDR/回导一致性测试
```

## 4. 核心数据契约与演进机制

### 4.1 Canonical Transcript IR（v1.0.0）

兼容横屏、竖屏（含旋转元数据与非方像素 SAR）及纯音频输入，采用逻辑文本与排版视图分离设计，支持译文独立接力色标、revision 乐观锁与多对多对账提案：

```json
{
  "schema_version": "1.0.0",
  "revision": 7,
  "media": {
    "file_name": "live_clip.mp4",
    "fingerprint": "a3f9c1bc",
    "has_video": true,
    "duration_ms": 185400,
    "coded_width": 1920,
    "coded_height": 1080,
    "rotation": 0,
    "sar": "1:1",
    "display_width": 1920,
    "display_height": 1080,
    "aspect_profile": "landscape",
    "fps": 29.97,
    "is_vfr": false,
    "pix_fmt": "yuv420p",
    "color_space": "bt709",
    "color_transfer": "bt709",
    "color_primaries": "bt709",
    "is_hdr": false,
    "audio_stream_index": 0,
    "audio_codec": "aac",
    "audio_start_offset_ms": 0,
    "audio_channels": 2,
    "sample_rate": 48000
  },
  "source": {
    "provider": "gemini",
    "model": "gemini-2.5-pro",
    "modality": "video",
    "primary_language": "ja",
    "created_at": "2026-12-20T06:20:00Z",
    "capabilities": {
      "has_word_timestamps": true,
      "has_diarization": true,
      "has_confidence": false
    }
  },
  "chapters": [
    { "id": "ch_01", "title": "Opening MC", "start_ms": 0, "end_ms": 35000, "kind": "mc" },
    { "id": "ch_02", "title": "Song 1", "start_ms": 35000, "end_ms": 185400, "kind": "song" }
  ],
  "speakers": {
    "spk_0": {
      "name": "Singer A",
      "visual_cue": "左侧黄色演出服",
      "style": { "color": "#FFEE22", "ass_style": "SingerA" }
    },
    "spk_1": {
      "name": "Singer B",
      "visual_cue": "右侧浅黄演出服",
      "style": { "color": "#FFEE55", "ass_style": "SingerB" }
    }
  },
  "reconcile_proposals": [
    {
      "proposal_id": "prop_012",
      "mapping_type": "N:1",
      "source_segment_ids": ["seg_0015", "seg_0016"],
      "match_score": 0.91,
      "flags": ["color_speaker_count_mismatch"],
      "proposed_lines": [
        {
          "ref_line_id": "ref_012",
          "text": "(キラキラ キラキラ)",
          "kind": "singing",
          "color_spans": [
            { "start_grapheme": 0, "end_grapheme": 11, "colors": ["#AA33CC", "#FF9922", "#44DDFF", "#DD33CC"] }
          ],
          "translation": "（闪闪发光 闪闪发光）",
          "translation_color_spans": null
        }
      ]
    }
  ],
  "segments": [
    {
      "id": "seg_0015",
      "chapter_id": "ch_02",
      "start_ms": 42100,
      "end_ms": 45600,
      "text": "(キラキラ キラキラ)",
      "raw_text": "きらきらきらきら",
      "language": "ja",
      "kind": "singing",
      "text_source": "reference",
      "speaker_ids": ["spk_0", "spk_1"],
      "track": 1,
      "confidence": null,
      "color_spans": [
        { "start_grapheme": 0, "end_grapheme": 11, "colors": ["#FFEE22", "#FFEE55"] }
      ],
      "words": [
        { "text": "キラキラ", "start_ms": 42160, "end_ms": 43680, "confidence": null, "speaker_id": "spk_0", "is_punctuation": false }
      ],
      "translations": { "zh-CN": "（闪闪发光 闪闪发光）" },
      "translation_color_spans": {
        "zh-CN": [
          { "start_grapheme": 0, "end_grapheme": 11, "colors": ["#FFEE22", "#FFEE55"] }
        ]
      },
      "layout": {
        "orig_breaks": [],
        "tr_breaks": { "zh-CN": [] }
      },
      "fx": { "preset": "chorus_backing" },
      "ext": {
        "provider": "gemini",
        "aligner": "qwen3-forced-aligner-0.6b",
        "alignment_status": "aligned",
        "color_spans_dirty": false,
        "overlapping_tracks": true,
        "orig_start_ms": 41900,
        "orig_end_ms": 45900
      }
    }
  ]
}
```

### 4.2 强校验不变量、逻辑与排版分离及版本兼容

* **硬校验不变量：** 全链路强制非负整数毫秒；`start_ms` 大于等于 `0` 且小于等于 `end_ms` 且小于等于 `media.duration_ms + 500`；纯音频时 `has_video: false` 且宽高/帧率/HDR 允许为 `null`；置信度处于 `[0.0, 1.0]` 或 `null`；`kind` 限 `speech | singing | sound_event | music`；`text_source` 限 `asr | reference | manual`；`speaker_ids` 引用均已注册于顶层 `speakers`；`alignment_status` 限 `aligned | interpolated | coarse | stale`。
* **逻辑原文与软折行彻底分离：** `segments[].text` 与 `translations[lang]` 永远只保存无自动软折行的逻辑文本，`color_spans` 与 `translation_color_spans` 严格以逻辑文本的 Unicode 字素簇（`regex` 的 `\X`）计索引（杜绝劈开 `❤️`、`♪️` 或复合 Emoji）。`format-layout` 产生的折行断点仅写入 `layout.orig_breaks` / `layout.tr_breaks[lang]`（字素断点偏移数组），既彻底消除 `\n` 是否计入字素索引的歧义，又允许随时更换画幅或字号后无损重排。
* **向前兼容迁移钩子：** `schema/ir.py` 内置 `migrate_ir(raw_dict)`，读取旧版本 `schema_version` 的历史工作区时自动补全缺省字段（如从旧宽高推算 `display_width/height` 与初始化 `revision`），确保升级 CLI 不破坏进行中的项目。
* **共享元数据与三模式安全补丁：**
  * `palette.json`（`#HEX ↔ 歌手/角色名 ↔ 视觉特征 ↔ 备注`）与 `glossary.json` 供项目下全部视频共享。
  * `patch.json` 必须携带 `base_revision`（不匹配即拒绝以防误覆盖），严格划分 3 种模式：`reconcile_resolve`（按 `proposal_id` 一键采纳含 1:N / N:1 重组的提案、字段级 `accept_ref`、单字段覆写或 `reject_proposal`）、`translate_only`（结构冻结后的翻译锁死模式，仅允写 `translations`、`translation_color_spans` 与说话人显示名，严禁增删改句或动时间轴）、`proofread`（校对改字、合并跨片局部说话人及结构冻结前的碎片合并/拆分）。

## 5. 核心流水线子系统详细设计

### 5.1 媒体探测、多形态适配与极端音质预处理（`media/`）

* **旋转元数据与 SAR 有效画幅计算：** `probe` 同时解析视频流的 `coded_width`/`coded_height`、`side_data_list` 中的 `displaymatrix` 旋转角（`±90°` / `180°`）与 `sample_aspect_ratio`（SAR），计算真实的 `display_width` / `display_height` 后再归类 `aspect_profile`（`landscape` / `portrait` / `square`），彻底杜绝手机竖拍（`1920x1080` + `90°`）或广播 `1440x1080`（`4:3` SAR）画幅误判。纯音频时跳过切镜吸附并采用配置默认画布（如 `1920x1080`）。
* **PTS 偏移与 VFR 兜底：** 检测音视频流 `start_time` 差值记入 `audio_start_offset_ms`，抽音轨时按视频时间基对齐防全片固定偏移；检测 `r_frame_rate != avg_frame_rate` 标记 `is_vfr: true`，自动禁用固定帧率取整。
* **蓝光多声道与大动态音质适配：** 5.1/7.1 环绕声支持提取或加权 **Center（中置）声道**突出人声与 MC；仅用于 VAD/ASR/对齐的临时分析音轨支持开启 `dynaudnorm` 动态响度均衡，拉平轻声 MC 与高响度副歌的音量差。
* **立体声人声分离优先与缓存复用：** 启用 `--vocal-sep`（或在 `vocal_sep_stage = "auto"` 下路由至本地 ASR 时于转写前自动触发）时，严格执行**原始立体声抽轨 → Demucs/MDX 抠取干声并缓存至 `stems/vocals_stereo.wav` → 降采样为 16kHz 单声道送入下游**，绝不先混单声道再分离，且 `transcribe` 与 `align` 自动共享缓存。

### 5.2 多模型转写、宿主 Agent 反转链路与纯本地离线链路（`providers/`）

* **传统音频与离线引擎 Adapter：** 统一封装 `Qwen3-ASR`（支持演唱与 22 种中文方言）、`Faster-Whisper`/`WhisperX`、`FunASR`/`SenseVoice`、`Deepgram`/`AssemblyAI`，忠实映射并声明 `source.capabilities`。无多模态模型或禁止云端上传时，`provider_chain` 自动回退至本地引擎（Live 场景提前立体声干声分离 + `Qwen3-ASR` / `Faster-Whisper`），零版权拦截且支持直接对齐（`direct`）。
* **原生多模态 API（如 Gemini）流水线：**
  1. **模态瘦身：** 需视觉线索（多歌手站位、口型、PPT、底部字幕条）时转码 `480p/360p + 0.3~1 FPS` 代理视频（自动应用旋转校正）；无视觉价值则仅抽压缩音频；原高清音轨留在本地供对齐。
  2. **VAD 谷底切片与确定性重叠缝合：** 结合 Silero VAD 与切镜在静音谷底切出 **5 至 8 分钟 + 5 至 10 秒重叠**的分片，强制 Structured Output 与分片内相对时间戳（`MM:SS.mmm`）。合并分片时，在重叠区内以**时间中点**为基准切分归属，并对跨边界短句执行时间 IoU + 模糊文本相似度去重与缝合，杜绝重复或丢词。
  3. **视觉角色锚定与跨片新说话人归并：** 首片或加载 `palette.json` 建立视觉特征角色表注入所有分片 System Context，实现并发执行且已知角色 `spk_id` 跨片不漂移。对于后续并发分片才新出场、未命中已知色表的嘉宾，统一签发分片局部 ID（如 `c3_spk_0`）并附带模型提取的视觉特征描述，全片拼合后由 CLI 列出未归并的局部说话人清单，交由 Agent 在一次 `proofread` 补丁中完成跨片合并。
  4. **版权拦截与混合引擎补片：** 检测 `RECITATION` / `SAFETY`，立即返回退出码 `25`（`CHUNK_BLOCKED_BY_POLICY`）并保留已成功分片缓存；支持仅对被拦分片切本地 `Qwen3-ASR` / `Faster-Whisper` 补齐后无缝拼回同一 `01_raw.json`。
  5. **云端文件自动回收：** 将上传的 File API URI 登记于该视频隔离区的 `remote_files.json`，退出信号自动清理并由 `cleanup --for VIDEO --include-remote` 兜底。
* **宿主 Agent 原生多模态反转链路（`host_agent`，免配置云端 API Key）：**
  当用户所在的 Agent 宿主本身具备原生多模态读取能力时，可通过三段式反转协作协议直接复用宿主模型完成转写，产出完全一致的标准 `01_raw.json`：
  1. **控体积切片准备（`transcribe prepare --provider host_agent`）：** CLI 在 Silero VAD 静音谷底切分 3 至 5 分钟（带 5 至 10 秒重叠）分片，按 `--max-chunk-mb`（默认 `12MB`）动态压制码率以适配宿主附件上限；支持 `--modality video`（压缩 `.mp4`）、`audio`（压缩 `.m4a`/`.opus`）以及 **`audio+keyframes`**（压缩音频 + 低分辨率关键帧拼图，兼容不吃视频容器但支持“音频 + 图片”的宿主）。返回分片清单、偏移量、精简 `palette.json` 与极简扁平草稿 Schema（仅需 `start`、`end`、`spk`、`track`、`text` 5 字段），自动跳过已 `ingest` 的分片支持断点续传。
  2. **逐片校验入库（`transcribe ingest --chunk N --input draft.json`）：** 宿主 Agent（推荐通过无状态 Sub-agent 隔离上下文防爆窗）原生读取单分片并输出扁平草稿后立即喂回 CLI；CLI 经 Pydantic 强校验时间戳合法性与结构完整，换算为全局毫秒落盘缓存（格式错误即返回退出码 `2` 并精确报错行号）。若某分片被宿主内容过滤拦截，可无缝仅针对该分片切本地 `Qwen3-ASR` / `Faster-Whisper` 补齐后同样 `ingest` 入库。
  3. **确定性拼装（`transcribe assemble`）：** 复用与 `gemini` Adapter 完全一致的重叠区中点去重缝合算法与跨片新说话人汇总机制，写出标准 `01_raw.json` 并强制标记 `source.provider = "host_agent"`、`has_word_timestamps = false`（下游默认接 `anchor` 或本地 `Qwen3-ForcedAligner` 精修时间轴）。

### 5.3 应援色标记解析与跨脚本多对多读音对账（`align/color_markup.py` & `reconcile.py`）

* **语法解析：** 支持单色 `[color=#FFEE55]文本[/color]`、多色渐变 `[color=#FFEE22,#FFEE55]文本[/color]`、句内接力变色及“带色原文 + 成对译文（同样可选携带 `[color=...]` 接力标记）”交替格式；保留色标声明顺序作为渐变方向，自动合并相邻同色区间，按逻辑文本字素簇记录索引。
* **绝不默认跳过转写：** 只要提供外部歌词/台本，默认仍执行全量转写以完整保留 MC、间奏喊话与返场（仅在 `studio_mv` 等用户明示无任何 MC/删改的纯录音室音源下允许 `--skip-transcribe` 直跑对齐）。
* **跨脚本读音归一化与重复副歌多轮匹配：**
  * 在 `pypinyin` 与 `pykakasi` 之外，增加 `align/phonetic.py` 轻量跨脚本归一化层（处理片假名与英文借词等价映射，如 `ラヴ` ↔ `Love`、`チェケラ` ↔ `Check it out`），大幅降低中/日混英歌词的假阳性告警。
  * 针对演唱会副歌重复 2 至 3 次的问题，在打平的全局读音流上运行**章节限定或迭代遮罩式多轮 Smith-Waterman 局部比对**，并引入**时间单调性与最大跨度惩罚**，防止相邻两句参考歌词被错配到相隔数分钟的两个副歌里。原生生成 1:1、1:N（拆分粘连长句）与 N:1（合并碎片歌词）的 `reconcile_proposals`，标注 `low_phonetic_score`、`color_speaker_count_mismatch`、`unmatched_ref_lines`、`repeated_ref_lines`。
* **Agent 终审裁决与 1:N 占位时间分配：** Agent 通过 `subhue view --with-ref`（必要时配 `preview-frame` 核对舞台站位；纯文本 Agent 遇疑点输出单帧路径请用户确认）裁决四类场景——吻合全采纳；现场改词/MC 拒绝提案；换人/减员唱采词覆写色；参考译文有误采词采色重写译文。当 `reconcile_resolve` 采纳 `1:N` 拆分提案时，CLI 立即按各子句逻辑字素长度占比分配不重叠的粗略占位时间戳并标记 `alignment_status: "coarse"`，确保即使后续走无对齐降级路线也不会发生多句重叠堆叠。

### 5.4 分轨隔离声学对齐与间奏护栏（`align/`）

在 Agent 拍板 `03_resolved.json` 之后执行，支持 `--scoped` 隔离演唱与 MC 区块及 `--section` 按章节局部重跑：

* **按 `track` 分组独立对齐：** 为防止 `track 0` 主唱与 `track 1` 和声重叠破坏单序列对齐器，CLI 按 `track` 分别执行对齐；对检测到跨轨时间重叠的区间自动附加 `overlapping_tracks: true` 告警标记供复核。
* **长间奏“吸词”防护：** 当 120 至 240 秒对齐窗口横跨 Live 30 至 60 秒纯器乐间奏时，强制对齐器极易将间奏前尾字异常拉长或把下一句首字提前“吸”进间奏。CLI 在分窗送入对齐器前结合 Silero VAD 人声活跃区间对对齐窗口做静音切分/掩码约束，并对每个词边界施加相对于粗时间锚点的最大漂移阈值（超出即截断并回退 VAD 边界）。
* **多后端路由矩阵：**

| 对齐后端 | 路由条件 | 工程兜底措施 |
| --- | --- | --- |
| **`qwen3`（默认主力）** | `Qwen3-ForcedAligner-0.6B`：中/日/英/粤/韩等 11 语种及混说、隔离环境就绪 | 窗口控制在 120 至 240 秒（低于 300s 上限）；VAD 静音切分防间奏吸词；强制单调性修正；80ms 分箱经 VAD 收口与切镜吸附平滑；演唱段优先复用 `stems/` 干声 + VAD 拖音包络校验 |
| **`ctc`（回退/超细）** | Meta MMS / Wav2Vec2：超出 11 语种，或需要 20ms 级超细歌词扫色 | 非破坏性文本规范化回映表 + 30 至 60 秒分层窗口防雪崩错位 |
| **`anchor`（路线 B）** | 原生多模态 API / `host_agent` 产物（`has_word_timestamps: false`）或严重漂移产物 | 本地极速 ASR 取时间锚点 → 序列比对嫁接文本与说话人 → 局部 `qwen3`/`ctc` 精修 |
| **`dtw`（路线 C）** | 轻量 Whisper 单模型部署 | 利用 Cross-Attention 权重执行 DTW 反推词边界 |

局部重混响或严重叠声导致得分过低时，自动按字素权重线性插值并标记 `"interpolated"`，不中断主流程。

### 5.5 两段式后处理、1:1 顺译、时间平移与自动体检（`postprocess/`）

1. **结构定型（`refine-timing`，位于翻译前）：**
   * 停顿重断句（仅重切 `speech` 段落，默认锁定 `singing` 歌词行边界；优先标点，无标点长句按 250 至 350ms 停顿切分）；
   * VAD 边界收口、非 VFR 视频 FFmpeg `scdet` 120 至 200ms 切镜吸附、同轨消重叠与跨轨保重叠；
   * 完成后**冻结全部 `seg_id` 与句数**。
2. **严格 1:1 顺译（Agent 环节）：**
   * 按 30 至 50 句滑动窗口调用 `view --compact`（附前 5 句已译上下文与 `glossary.json`），允许读前瞻以判断称呼和语气，**严禁写前瞻提前剧透**；
   * 经 `patch --mode translate_only`（携带 `base_revision`）强制 1:1 写入 `translations`；中英/中日语序倒置采用同传顺译加回指衔接，严禁跨句换序。若某句为句内多歌手接力变色，Agent 可同步输出 `translation_color_spans`（或在译文中标 `[color=...]`）以准确对应译文语序。
3. **非破坏性视觉排版（`format-layout`，位于翻译后）：**
   * 严禁增删或合并句子，**严禁修改 `text` 与 `translations` 原串**；
   * 按 `aspect_profile` 加载对应行宽阈值（如横屏中文 18 字、竖屏 11 至 13 字），执行中日英标点避头尾、防劈英文单词/数字、防第二行孤字的字素安全折行，结果仅写入 `layout.orig_breaks` 与 `layout.tr_breaks`；
   * 执行退场缓冲（120 至 200ms）、同轨短间隙防闪烁吸附（小于 200ms）与极短句补足（至少 600ms）。
4. **轻量时间平移（`shift`）与交付体检（`lint`）：**
   * `subhue shift --offset-ms +2000 [--section ch_02]`：更换片源或片头增减黑屏时毫秒级平移整轨或指定章节，免重跑对齐（自动刷新下游脏状态或直通下游）。
   * `subhue lint`：定位到 `seg_id` 报告 ASR 静音幻觉套话、复读循环、CPS 语速超标、极短闪烁句、同轨重叠、双语漏翻、`color_spans_dirty` / `alignment_status: "stale"` 异常及缺失字体。

### 5.6 ASS 渐变渲染、多轨防撞、排版遥测与变更对账回导（`export/`）

Agent 仅编写声明式 `fx_plan.json`（严禁手写 `&HBBGGRR&` 或 `\clip` 坐标），由 CLI 确定性渲染：

* **轨道输出模式与多轨防撞：** `fx_plan.json` 显式声明 `display_mode`（`bilingual` / `translated_only` / `original_only`）、渲染图层层级（`layer`：背景柔光层 < 主文本层 < 顶轨和声层）以及多轨同屏防撞策略（如底部双语超两行或顶部 `\an8` 和声并发时自动计算 `margin_v` 垂直避让），结合 `safe_zones` 避让原画面底部硬字幕条或短视频平台 UI 区。
* **色彩与自适应渐变：**
  * 多色渐变统一在 **Oklab 空间**插值防脏灰过渡，自动换算 ASS 反序 BGR。
  * 支持 `char`（默认逐字色阶，体积小、抗字体回退）与 `clip`（像素级平滑渐变）。为根除 FreeType 与 `libass`/HarfBuzz 度量微差导致的字符切残及 `Dialogue` 爆炸，`clip` 模式采用**固定步数自适应条带（默认每行 16 至 24 段）**，并强制将**最左条带左边界扩至 `0`、最右条带右边界扩至 `PlayResX`**；导出前强制体检字体，缺字则阻断或降级回 `char`。
* **对比度与译文配色：** 支持 `outline`（白字主体 + 应援色/渐变描边或柔光叠层，极度适配舞台荧光色）与 `fill`（按相对亮度自动压暗描边）；译文支持 `mirror` / `subtle_outline`——若存在 `translation_color_spans` 则按译文接力区间精准上色，若缺失则 `mirror` 自动降级为使用该句所有歌手色的整句平滑渐变，防止语序倒置错配颜色。`PlayResX/Y` 依据有效 `display_width/height` 与 `aspect_profile` 写入。
* **可编辑导出与变更对账回导（Round-trip）：**
  * 导出 ASS 的 `Effect` 字段采用复合标记协议：`seg_0015#orig`（原文主行）、`seg_0015#tr:zh-CN`（译文主行）、`seg_0015#fx`（柔光叠层、`\clip` 条带等派生行）；`import-sub` 仅读取 `#orig` 与 `#tr:*`，自动忽略 `#fx`，并剥离导入行中的 `\N` 自动重算或清空软折行标记。
  * 提供 `export --editable` 模式（跳过 `\clip` 切片与多叠层，仅出干净主行），支持**导出可编辑版 → Aegisub 手工微调 → `import-sub` 回导 IR → 烘焙最终特效 ASS**。
  * **`import-sub` 明确变更对账契约：**
    * *仅时间轴变动：* 自动平移或按比例缩放该句内部 `words` 时间戳，保持 `color_spans` 有效；
    * *文本发生修改：* 基于字符级 diff 尝试无损迁移 `color_spans`；若改动跨越变色边界无法无损迁移，自动标记 `color_spans_dirty: true` 与 `alignment_status: "stale"`；
    * *拆行或新增行（出现重复 `seg_id#orig` 或无 `Effect` 标记）：* 自动签发新 `seg_id`，输出结构化变更报告提示 Agent 复核配色或执行局部重对齐；
    * *删行：* 记录删除清单并在 `manifest.json` 标记下游派生快照为 `stale`。
* **视觉验收、拼图巡检与纯文本排版遥测：** `preview-frame` 复用烧录同款 `libass` 管线，支持单帧原图输出及 `--scale 720p --contact-sheet 2x2`（或 `3x2`）**拼图模式**（每格自动标注时间戳与 `seg_id`）；同时在 `stdout` JSON 中返回**结构化排版遥测指标**（每帧渲染的字幕包围盒像素区间 `y_min..y_max`、是否超 2 行溢出、是否触发字体回退、距画布边缘最小间距）。视觉 Agent 可直接看拼图自检；**纯文本 Agent 也能先凭遥测指标自动拦截排版越界，再把拼图路径交给用户 1 秒确认**。

### 5.7 硬字幕烧录与无损软封装（`media/burner.py`）

确保“在 `preview-frame` 里看到什么，最终烧录成片就是什么”：

* **渲染一致性与无软链路径安全化：** `burn` 与 `preview-frame` 共享 `libass` 滤镜构造器并显式传入 `fontsdir`。规避 Windows `os.symlink()` 权限报错（`WinError 1314`）及蓝光大文件拷贝陷阱：**原视频路径直接传入 FFmpeg `-i` 参数**（原生支持中文、空格与盘符），仅将极小的 `.ass` 与 `fonts/` 通过同盘硬链（`os.link`）或直接复制到运行区 `burn_stage/` 下，以纯 ASCII 相对路径喂给 `-vf ass=sub.ass:fontsdir=fonts`。烧录前强制体检 ASS 全部字体，缺字默认阻断（除非显式 `--allow-font-fallback`）。
* **编码、音轨、HDR 亮度安全与纯音频支持：**
  * 语义画质档位 `--quality`：`archival`（CRF 16）、`high`（默认 CRF 18）、`balanced`（CRF 21）、`web`（CRF 23 + `-movflags +faststart`）；`--hwaccel` 支持 `auto`/`cpu`/`nvenc`/`qsv`/`videotoolbox`/`amf` 并自动映射画质参数。
  * 默认 `-c:a copy -map_chapters 0 -map_metadata 0` 无损直通音轨与章节；若 `.mp4` 遇不兼容蓝光音轨（DTS/PCM/TrueHD），自动提示转高码率 AAC 或改 `.mkv`。
  * 显式透传 BT.709 色彩标签防偏色；检测到 **HDR10 / HLG** 时主动预警，提供 `--hdr-tonemap`（转 BT.709 SDR 压制）或 `--preserve-hdr`（10-bit 保留 HDR 元数据）。**启用 `--preserve-hdr` 时严禁直接把 SDR sRGB 字幕硬叠到 PQ 画面上（避免致盲高亮度白字）**，必须将 `libass` 渲染至独立透明层并经 `zscale` 将 SDR 参考白衰减至约 203 nits 对应的 PQ/BT.2020 码值后再 `overlay` 合成。
  * VFR 默认 `-fps_mode passthrough`（可选 `--cfr FPS`）；旋转视频烧录前统一校验自动旋转应用状态，保证字幕方向与成片一致。
  * 纯音频素材默认阻断普通烧录，支持传入 `--cover IMAGE_PATH` 合成带动态特效字幕的静态封面视频。
* **试烧、原子落盘与 `.ttc` 兼容的无损封装：** 支持 `--range 00:40-00:55` 几秒试烧动态片段验收；启动前预检至少 1.2 倍源片体积的剩余磁盘空间；先写 `.part` 文件校验时长无误后再原子重命名，严禁覆盖原片。`subhue mux` 调用 `fonttools` 子集化字体并将 ASS 与原流无损封装进 MKV——针对中日韩高频使用的 **`.ttc`（TrueType Collection）** 字体集，显式按样式家族名/字重定位并提取对应 `fontNumber`、完整保留 `name` 表匹配字段，确保各播放器内置 `libass` 精准命中内嵌字体不静默回退。

## 6. 面向 Agent 的 CLI 协议、安全与熔断

### 6.1 完整子命令矩阵

| 类别 | 子命令 | 核心作用 |
| --- | --- | --- |
| **环境与依赖** | `doctor` / `env` / `models` / `install-skill` | 深度检测硬件/FFmpeg+`libass`+`zscale`/字体/环境；托管安装隔离 venv 与便携 FFmpeg；显式拉取权重；部署 Skill |
| **工作区与运维** | `probe` / `resume-brief` / `status` / `wait` / `cancel` / `cleanup` | 探测媒体（含旋转/SAR/HDR/VFR）并初始化隔离区；单/多视频跨会话恢复与脏状态报告；异步轮询与探活；终止进程树并清理 `.part`；按视频回收本地与云端临时文件 |
| **主流水线** | `transcribe`（含 `prepare`/`ingest`/`assemble`） / `reconcile` / `align` / `refine-timing` / `format-layout` / `shift` | 多源转写（支持宿主多模态三段式协议、单分片补片与重叠缝合）、跨脚本多对多读音提案、分轨对齐（带 VAD 间奏护栏）、结构定型、非破坏性视觉折行排版、整轨/分章节时间平移 |
| **Agent 交互** | `inspect` / `view` / `patch` / `rollback` / `diff` / `lint` | 异常句抽检、低 Token 精简/对照视图、3 模式乐观锁补丁（支持 `--dry-run`）、按 revision 单步回退、快照对比、交付体检 |
| **导出与烧录** | `export` / `import-sub` / `preview-frame` / `burn` / `mux` | 渲染渐变或 `--editable` ASS/SRT/VTT、变更对账回导、单帧/拼图抽帧与排版遥测、HDR/路径安全硬烧录、`.ttc` 兼容字体子集无损封装 |

### 6.2 I/O、退出码、脱敏与熔断契约

* **双通道与 Windows UTF-8 锁死：** `stdout` 仅输出合法 JSON（非 TTY 自动关 ANSI 色与进度条），日志与进度走 `stderr`；入口强制 `reconfigure(encoding="utf-8")`。
* **固定退出码与自愈提示：** `0` 成功、`2` 参数/Schema/草稿校验/乐观锁或 `stale` 冲突错、`10` 依赖/FFmpeg/权重/字体缺失（附托管安装命令与降级选项）、`20` 网络/限流可重试、`25` 策略/版权拦截（`CHUNK_BLOCKED_BY_POLICY`）、`30` 硬件/显存/磁盘不足、`40` 触发云端消费硬熔断。
* **强制凭据脱敏与密钥隔离（`core/sanitize.py`）：** API Key 严禁写入 `config.toml`（仅读取环境变量、项目 `.env` 或系统凭据库）；所有进入 `stdout`、`stderr`、错误堆栈、`patches/` 与 `manifest.json` 的内容统一经过脱敏过滤器，彻底屏蔽 API Key、带认证信息的 `HTTP_PROXY` 及云端签名 URL，防止敏感信息泄露进 Agent 对话上下文。
* **云端消费硬熔断：** 除前置确认门控外，在 `config.toml` 硬约束单分片最大重试次数（`max_retries_per_chunk`）与单次运行 Token 上限（`max_cloud_tokens_per_run`），到达上限立即中断并保存已完成分片缓存，防止接口异常循环重试刷爆账单。

## 7. 配置体系与 Agent Skill 规范

### 7.1 四层配置合并、7 大正交内置 Profile 与 `config.toml` 模板

配置按 `CLI 参数 > 项目 ./config.toml > 用户全局 ~/.config/subhue/config.toml > 内置默认` 逐项覆盖合并；API Key 仅由环境变量（如 `GEMINI_API_KEY`、`DEEPGRAM_API_KEY`）或 `.env` 提供。

为避免“内容场景 × 执行后端”组合爆炸，Profile 采用 **7 大正交内置场景 + `provider_chain` 有序回退链 + `extends` 继承定制** 设计，覆盖从预处理、转写、对齐到烧录的全链路默认值：

| 内置 Profile | 典型素材 | 核心差异化流水线配置 |
| --- | --- | --- |
| **`live_concert`** | 演唱会、Live 演出、含 MC 与应援色合唱 | 1 FPS 视觉代理 + 立体声干声分离（`auto` 阶段）+ 锁定 `singing` 边界 + 分轨 `qwen3` 对齐 |
| **`studio_mv`** | 官方 MV、无 MC 删改的录音室音源/纯单曲音频 | 附带歌词时允许 `skip_transcribe_if_ref` 直跑干声分离 + 声学对齐；纯音频默认走 `--cover` 合成 |
| **`variety_drama`** | 影视剧、番剧、声优综艺、强 BGM 访谈 | 5.1/7.1 自动加权 Center 中置声道 + `dynaudnorm` 均衡 + 开启花字/底部字幕 `safe_zone_detect` 避让 |
| **`podcast`** | 播客、单人口播、干净双人访谈 | 纯音频免干声分离 + 本地 `qwen3-asr` 直出 + `direct` 模式对齐 |
| **`screencast`** | 技术录屏、课程讲解、发布会（中英混说） | 免干声分离 + 极低帧率视觉（`0.3 FPS`）抓 PPT/代码专有名词，省 Token 且术语准确 |
| **`short_clip`** | 9:16 竖屏切片、Shorts/短视频搬运 | 强制紧凑行宽（11\~13 字）、高 `margin_v` 避让平台 UI、烧录默认 `web` 档位（CRF 23 + `faststart`） |
| **`fast_draft`** | 临时粗看、快速打轴草稿、低配核显/纯 CPU 机 | `faster-whisper small` + `dtw` 轻量单模型，跳过重型分离与对齐，秒级出粗轴 |

```toml
[policies]
allow_cloud_upload = true
auto_install_policy = "ask"        # never | ask | light_only
confirm_cloud_over_minutes = 10
confirm_local_over_minutes = 30
confirm_burn_over_minutes = 5
max_retries_per_chunk = 3
max_cloud_tokens_per_run = 2000000

[defaults]
profile = "auto"                   # auto 或锁死为具体 profile 名
aligner = "auto"                   # auto: 11 语种内优先 qwen3，否则回退 ctc
fonts_dir = "./fonts"
audio_only_canvas = "1920x1080"

[binaries]
# 留空时按 显式路径 -> 托管便携版 -> 系统 PATH 顺序查找
ffmpeg_path = ""
ffprobe_path = ""

[models]
hf_endpoint = "https://hf-mirror.com"
cache_dir = "~/.cache/subhue/models"
env_root = "~/.local/share/subhue/envs"

# --- 7 大正交内置场景 Profile（均支持用户通过 extends 自由派生） ---

[profiles.live_concert]
provider_chain = ["gemini", "host_agent", "qwen3-asr"]
modality = "video"
fps = 1
vocal_sep = true
vocal_sep_stage = "auto"           # 云端/宿主转写时在 align 前跑；回退本地 ASR 时自动提前到 transcribe 前并复用 stems/
align_mode = "auto"                # 多模态走 anchor，本地 ASR 走 direct
aligner = "qwen3"
lock_singing_boundaries = true
burn_quality = "high"

[profiles.studio_mv]
provider_chain = ["qwen3-asr", "faster-whisper"]
modality = "audio"
vocal_sep = true
vocal_sep_stage = "pre_transcribe"
skip_transcribe_if_ref = true      # 仅在纯录音室且附带完整歌词时允许直跑对齐
align_mode = "direct"
aligner = "qwen3"
lock_singing_boundaries = true

[profiles.variety_drama]
provider_chain = ["gemini", "host_agent", "qwen3-asr"]
modality = "video"
fps = 0.5
vocal_sep = false
center_channel = "auto"            # 检测到 5.1/7.1 自动加权中置声道
dynaudnorm = true
safe_zone_detect = true
align_mode = "auto"
aligner = "qwen3"

[profiles.podcast]
provider_chain = ["qwen3-asr", "faster-whisper", "deepgram"]
modality = "audio"
vocal_sep = false
align_mode = "direct"
aligner = "qwen3"

[profiles.screencast]
provider_chain = ["gemini", "host_agent", "qwen3-asr"]
modality = "video"
fps = 0.3
vocal_sep = false
align_mode = "auto"
aligner = "qwen3"

[profiles.short_clip]
provider_chain = ["gemini", "host_agent", "qwen3-asr"]
modality = "video"
fps = 0.5
vocal_sep = false
align_mode = "auto"
aligner = "qwen3"
safe_zone_detect = true
burn_quality = "web"

[profiles.fast_draft]
provider_chain = ["faster-whisper"]
model = "small"
modality = "audio"
vocal_sep = false
aligner = "dtw"

# --- 基于 extends 的零冗余快捷别名 ---

[profiles.live_concert_agent]
extends = "live_concert"
provider_chain = ["host_agent"]
chunk_minutes = 4
max_chunk_mb = 12

[profiles.live_concert_local]
extends = "live_concert"
provider_chain = ["qwen3-asr", "faster-whisper"]
modality = "audio"
vocal_sep_stage = "pre_transcribe"

[burn]
default_quality = "high"           # archival | high | balanced | web
default_hwaccel = "auto"           # auto | cpu | nvenc | qsv | videotoolbox | amf
default_container = "mp4"
hdr_reference_white_nits = 203
prefer_soft_mux_hint = true
```

### 7.2 `SKILL.md` 核心护栏清单（精炼至 200 行内，细则沉入 `references/`）

1. **强制前置探测与显式工作区绑定：** 首步必跑 `doctor` + `probe`（续接任务跑 `resume-brief`），严禁猜测本机 GPU、`libass`、字体、云端密钥、画幅旋转或 `stale` 状态；多视频目录所有后续命令必须显式传 `--for VIDEO_PATH` 或 `-w WORK_DIR`。
2. **四道门控确认（Plan-before-Execute）：**
   * **二进制与依赖门控：** 严禁 Agent 自行执行 `pip`/`uv pip`/`conda`/`sudo`；缺 FFmpeg（或 `libass`/`zscale`）或重型扩展时，汇报体积并给出“托管异步安装 vs 免安装降级”选项待用户确认。
   * **转写门控：** 涉及付费云端 API、宿主多模态分片或超长重型本地推理前，汇报 4 至 5 行方案卡片（含所选场景 Profile、命中的 `provider_chain` 后端、分片数、预估 Token/耗时）待用户确认。
   * **烧录门控：** 全片烧录前汇报源片规格（有效显示分辨率、帧率、是否 HDR/VFR/纯音频）、编码器与画质档位；HDR 明确询问 `--hdr-tonemap` 或 `--preserve-hdr`；带复杂特效的视频优先建议 `--range` 试烧 15 秒验收后再全片 `--async`。
3. **宿主多模态转写护栏（`host_agent` 专用）：**
   * 先自检宿主支持读取的媒体形态（视频容器 vs 音频+图片），据此向 `transcribe prepare` 传 `video`、`audio` 或 `audio+keyframes`；
   * 严禁跳过 `transcribe ingest` 直接手写 `01_raw.json`，所有分片草稿必须经 `ingest` 校验入库后统一 `assemble`；
   * 长视频优先为每个分片派发无状态 Sub-agent 完成“读取 → `ingest`”，防止多段视频撑爆主会话上下文；不支持 Sub-agent 时按分片落盘并支持跨会话 `resume-brief` 续接。
4. **参考歌词裁决、归并与冻结顺序铁律：** 附带普通或 `[color=...]` 歌词时严禁跳过转写（仅 `studio_mv` 等纯录音室音源例外）；必须按 `transcribe`（若有跨片局部新说话人先归并）→ `reconcile --propose` → Agent `reconcile_resolve` 裁决 → 分轨 `align` → `refine-timing` 冻结 `seg_id` → 滑动窗口 `translate_only`（携带 `base_revision`）严格 1:1 顺译 → `format-layout` 的顺序执行，严禁跨句换序剧透。
5. **声明式特效、拼图/遥测验收与安全交付：** 多色标记强制走渐变且保序；严禁 Agent 手写 `&HBBGGRR&` 或 `\clip` 坐标，全部通过 `fx_plan.json` 声明（含 `display_mode` 与多轨防撞）；需进 Aegisub 精修时使用 `export --editable`，回导后优先处理 `color_spans_dirty` 与 `stale` 提示；最终交付与烧录前必过 `lint` 并调用 `preview-frame --contact-sheet 2x2`——视觉 Agent 直接看图验收，**纯文本 Agent 先核对结构化排版遥测指标无越界，再将拼图路径交由用户一眼确认**。
6. **异常自愈闭环：** 多模态 API 或宿主多模态遇策略/版权拦截（`CHUNK_BLOCKED_BY_POLICY`）仅针对被拦分片切本地引擎补片并 `ingest`；批量补丁出错使用 `rollback` 立即回滚；异步任务超时或卡死时支持 `status` 探活与 `cancel` 干净终止；烧录遇缺字默认阻断并提示补装字体或降级 `char` 渐变。

## 8. 黄金回归测试集与分阶段实施路线图

### 8.1 黄金回归测试集（`tests/golden/`）

沉淀 7 类真实测试样本及自动评测脚本，覆盖边界误差（MAE）、词错率（WER/CER）、字素安全、宿主多模态/离线链路、并发隔离、回导一致性与烧录还原度回归：

1. **纯人声中/英访谈（含纯音频样本）：** 基准 WER/CER、`Qwen3-ForcedAligner` 边界误差及纯音频配 `--cover` 烧录。
2. **Live 演唱 + 长间奏 + 重复副歌 + MC + 删段/换人 + 跨行粘连（附 `[color=...]` 歌词，覆盖云端多模态、`host_agent` 与 `live_concert_local` 三链路）：** 控体积分片与 `audio+keyframes` 导出、`ingest` 强校验、立体声干声分离与 `stems/` 缓存复用、跨脚本借词与重复副歌迭代匹配、1:N / N:1 提案（含占位时间）、VAD 间奏防吸词护栏及 Oklab 多色/接力译文渐变渲染。
3. **多人抢话 / 多声部重叠合唱：** 分轨隔离对齐、`overlapping_tracks` 告警、`track` 顶部/底部分轨防撞与自适应 `clip` 渐变防切边。
4. **中英/中日混说录屏（含横屏、手机旋转 9:16 竖屏与非方 SAR）：** 旋转/SAR 有效画幅探测、原生多模态低帧率（`0.3~1 FPS`）重叠缝合与新说话人归并、冻结 ID 后 1:1 顺译、非破坏性 `layout` 折行、`safe_zones` 避让与排版遥测校验。
5. **VFR + 非零 PTS 偏移 + 5.1 环绕声 / HDR10 容器：** 底层防漂移兜底、中置声道/响度均衡、`--preserve-hdr` 203 nits PQ 叠加亮度验收、`.ttc` 字体集 MKV 子集封装与 `preview-frame` / `burn --range` 一致性。
6. **Aegisub 双向回导压力测试：** `export --editable` 经时间微调、改字、拆行、删行后 `import-sub` 对账、`color_spans_dirty` / `stale` 标定及 `rollback` 恢复。
7. **并发与故障注入测试：** 同目录双视频并发隔离、Windows 非管理员路径安全烧录（无 `symlink`）、`base_revision` 乐观锁冲突拦截、`subhue cancel` 进程树清理、僵尸锁探活恢复、凭据脱敏与云端硬熔断校验。

### 8.2 分阶段实施里程碑

| 阶段 | 核心交付物 | 阶段验收标准 |
| --- | --- | --- |
| **Phase 1：骨架、隔离区、宿主多模态与云端闭环** | `uv` 工程、`core` 依赖（含读音与 `regex` 字素库）、四层配置与密钥隔离（含 `extends` 与 `provider_chain` 解析）、多视频隔离区与 `manifest` 脏检测、Canonical IR v1（含旋转/SAR 与 `layout` 分离）及 `migrate_ir()`、追加式 `patches/` 日志 + 乐观锁 3 模式 `patch` + `rollback`、凭据脱敏与硬熔断、`doctor`（含 FFmpeg/`libass`/`zscale` 体检）、`probe`/`view`/`lint`/`shift`/`export`、`host_agent` 三段式协议（`prepare`/`ingest`/`assemble` + `audio+keyframes`）与 Gemini 多模态 Adapter（含谷底切片中点缝合、局部新说话人、`RECITATION` 捕获与清理） | 单目录多视频互不冲突；10 分钟视频经 Gemini 或宿主 Agent 原生多模态转写、Agent 1:1 顺译到导出双语 ASS 跑通；补丁可无损 `rollback`；上游修改正确触发下游 `stale`；轻命令冷启动小于 120ms；日志零凭据泄露 |
| **Phase 2：托管环境、离线 Live 与分轨精准对齐** | `subhue env`（隔离 venv + 便携 FFmpeg）与 `models` 托管安装器、短生命周期子进程调度器、立体声 Demucs + `stems/` 跨阶段缓存、`live_concert_local` 离线预设、Silero VAD、按 `track` 分组且带 VAD 间奏防吸词护栏的 `Qwen3-ForcedAligner-0.6B`（主力）+ Meta MMS CTC（回退）+ `Qwen3-ASR`/Faster-Whisper 与 Anchor 路线 B、`refine-timing` 结构定型 | 仅装 `core` 或无 FFmpeg 机器可平滑引导托管安装或降级；无多模态密钥时可全离线跑通 Live 干声转写与对齐（零重复分离）；多轨重叠与长间奏不致对齐错乱；连续跑多模型零显存残留 |
| **Phase 3：应援色多对多对账与特效闭环** | `color_markup.py`（字素索引 + 译文接力色）、`phonetic.py` 跨脚本归一与迭代遮罩 `reconcile --propose`（重复副歌 + 1:N 占位时间）、`palette.json`、非破坏性 `format-layout`（横/竖/方屏折行）、Oklab 渐变引擎（`char` + 固定步数夹紧边界 `clip`）、`fx_plan` 多轨防撞、字体校验、`preview-frame`（含 `--contact-sheet` 与排版遥测 JSON）、`--editable` 导出与变更对账 `import-sub` 回导 | 含 MC、重复副歌、换人与粘连断句的 Live 视频能准确提案裁决并渲染无脏灰多色渐变；Aegisub 改字/拆行往返编辑零污染且脏状态准确告警；视觉 Agent 看图与纯文本 Agent 遥测验收闭环均跑通 |
| **Phase 4：烧录封装、任务治理与 Skill 完备** | `burn`（无软链路径安全、HDR 203 nits PQ 适配/色调映射、VFR/纯音频封面/编码适配、试烧 `--range`、原子落盘）、`mux`（支持 `.ttc` 字体子集 MKV）、无锁 `--async` 队列 + PID 探活 + `cancel` 进程树终止、`resume-brief`、`SKILL.md` 及 7 类黄金集自动回归 | Agent 在多视频目录中仅凭自然语言即可自主完成探测、四道门控确认、裁决对齐、顺译排版、拼图/遥测验收、片段试烧到全片烧录交付的完整闭环 |