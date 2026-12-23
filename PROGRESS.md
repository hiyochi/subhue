# `subhue` 开发进度总结

> 更新时间：2026-12-24  
> 当前分支：`master`（已发布 **`v0.1.0`** 至 [PyPI](https://pypi.org/project/subhue/)，tag 指向 `6fd798d`；含 `.github/workflows/release.yml` OIDC 自动发布、默认 `~/.agents/skills/subhue`、`AGENT_INSTALL.md` 与 `hf_endpoint` 默认走官方）  
> 测试与静态检查：`uv run ruff check .` / `uv run ty check` / `uv run pytest -q`（`170` 条）

---

## 1. 总体进度概览

对应 [subhue.md](subhue.md) 中的 Phase 1 ~ Phase 4 里程碑，核心代码骨架、CLI 矩阵、多引擎转写、双对齐后端（`ctc` + `qwen3`）、参考歌词对账、Oklab 渐变渲染、安全区探测、硬烧录封装、Agent Skill 规范及真机 Live 演唱回归均已落地并验证。

| 模块 / 阶段 | 状态 | 说明 |
| --- | --- | --- |
| **Phase 1：骨架、隔离区、宿主多模态与云端闭环** | ✅ 已完成 | 多视频隔离区、`manifest` 脏检测、IR v1、追加式 `patches/` + 乐观锁 + `rollback`、脱敏与硬熔断、`doctor`/`probe`/`view`/`lint`/`shift`/`export`、`host_agent` 三段式协议、Gemini 适配器 |
| **Phase 2：托管环境、离线 Live 与分轨对齐** | ✅ 主力链路已真机跑通 | `align-qwen`、`align-ctc`、`vocal-sep`（Demucs `htdemucs`）、`local-asr`（`faster-whisper` / `funasr`）均已在 RTX 3060 Ti 真机实测与合成语音端到端回归 |
| **Phase 3：应援色对账与特效闭环** | ✅ 已完成并经真片验收 | `[color=...]` 字素级解析、显式 `--ref-format`、`phonetic.py` 跨脚本归一与迭代 Smith-Waterman 对账、非破坏性 `format-layout`、Oklab 渐变引擎、`preview-frame` 拼图与遥测、`--editable` 导出与 `import-sub` 回导 |
| **Phase 4：烧录封装、任务治理与 Skill** | ✅ 主力链路已真机跑通 | `h264_nvenc` / `libx264` 烧录、HDR10 叠加、VFR/5.1 适配、`safe_zone_detect`、`.ttc` 字体子集 MKV 封装、`--async` / `status` / `wait` / `cancel`、`SKILL.md` 及 references |

---

## 2. 本机环境与模型状态（实测）

- **硬件 / FFmpeg**：`NVIDIA GeForce RTX 3060 Ti`（CUDA 13.5）；系统 FFmpeg 9.1 full_build（`libass` / `zscale` / `scdet` / `dynaudnorm` / `nvenc` 可用）。
- **已安装托管环境**（`~/.local/share/subhue/envs`）：
  - `align-qwen`：✅ `torch 2.14.1+cu130` + `qwen-asr 0.0.6` + `onnxruntime`
  - `align-ctc`：✅ `torch 2.14.1+cu130` + `torchaudio 2.11.0+cu130` + `soundfile` + `numpy`
  - `vocal-sep`：✅ Python `3.13.11`，`torch 2.14.1+cu130` + `torchaudio 2.11.0+cu130` + `demucs 4.1.0` + `audio-separator 0.49.1`（`diffq-fixed 0.2.4` + `onnxruntime-gpu 1.32.0` + `audioread 3.1.0`）+ `numpy` + `soundfile`
  - `local-asr`：✅ `torch 2.14.1+cu130` + `torchaudio 2.11.0+cu130` + `faster-whisper 1.2.1` + `funasr 1.4.30`
- **已缓存模型**（`~/.cache/subhue/models`）：
  - ✅ `Qwen/Qwen3-ForcedAligner-0.6B`、`Qwen/Qwen3-ASR-0.6B`、`Qwen/Qwen3-ASR-1.7B`、`onnx-community/silero-vad`
  - ✅ `Systran/faster-whisper-small`、`Systran/faster-whisper-large-v3`、`funasr/paraformer-zh`、`funasr/fsmn-vad`
  - ✅ PyTorch Hub 已缓存 `torchaudio.pipelines.MMS_FA`；`audio-separator` 已缓存 `UVR-MDX-NET-Voc_FT.onnx`
- **云端密钥**：`MOSS_API_KEY` 已配置并完成 `samples/live/live.mp4` 与 `samples/live2/live2.mp4` 真机直连实测（见第 5 节）；`GEMINI_API_KEY`、`DEEPGRAM_API_KEY`、`ASSEMBLYAI_API_KEY` 当前未配置。
- **兼容性备忘**：`audio-separator 0.49.1` 在 Windows 上依赖 `diffq-fixed 0.2.4`（仅提供 `cp310–cp313` 轮子）、`onnxruntime-gpu`/`onnxruntime` extra 与上游漏声明的 `audioread`；现已将 `ENV_GROUPS["vocal-sep"]` 固定为 Python `3.13`（版本不匹配时自动重建），按 CUDA 自动选择 `[gpu]`/`[cpu]` extra 并显式安装 `audioread`，`Separator` 与 `demucs` 均已真机验证可用。`faster-whisper 1.2.1` 与 `av 19.1.0` 存在 `av.open(metadata_errors=...)` 不兼容，worker 改为经 `wave` + `numpy` 直接读取 16 kHz PCM16 WAV 绕开 PyAV 解码；FunASR 模型统一走 HF 缓存并在 `models pull` 中默认禁用 Xet（兼容 `hf-mirror`）。

---

## 3. ASR 与对齐支持现状

### 3.1 ASR 转写后端（`src/subhue/providers/`）

- `gemini`：云端多模态视频/音频分片、谷底缝合、`palette.json` 提示、策略拦截本地补片（`--fill-blocked-chunks`）。
- `deepgram` / `assemblyai` / `moss`：云端音频 ASR。`deepgram` / `assemblyai` 返回词时间戳、说话人分离与置信度；`moss`（`MOSS_API_KEY`，`moss-transcribe-diarize-pro`，支持 `keyterms` / `max_new_tokens`）返回 `diarize=true` 说话人句段时间戳（`has_word_timestamps=false`，需接 `subhue align`）。
- `host_agent`：免 Key 三段式协议（`prepare` → `ingest` → `assemble`，支持 `video` / `audio` / `audio+keyframes` 与 `--local-fallback`）。
- `qwen3-asr`：本地离线，复用 `stems/vocals_stereo.wav`；支持 `qwen3-asr-0.6b`（默认，`Qwen/Qwen3-ASR-0.6B`）与 `qwen3-asr-1.7b`（`Qwen/Qwen3-ASR-1.7B`，需先 `models pull`），可通过 `--provider qwen3-asr --model qwen3-asr-1.7b`、Profile `qwen_asr_model` 或 `defaults.qwen_asr_model` 选择；用户未指定时默认 0.6B，由 Agent 在转录方案卡片中声明所选模型。超过 60s 自动切换 `transcribe_qwen_asr_chunks`（默认 **15s** 目标窗，`energy_valley` 能量谷底切分 + 高活跃人声极短输出塌缩检测与谷底二分重试，残余塌缩或未传 `--language` 会写入 `report.warnings`）。实测整段 5 分钟无论 0.6B 还是 1.7B 都会早停塌缩成 2 字，且未传 `--language` 都会严重串语/英译。
- `faster-whisper`：已真机验证（合成中文语音 4.69s 正确识别），统一经 `prepare_analysis_audio()` 复用 `stems/vocals_stereo.wav`（`mtime` 失效重建）；模型权重命中 `models pull` 本地缓存并阻断静默下载（`MODEL_NOT_CACHED`）；绕过 `av 19` 解码不兼容后把 16k PCM16 WAV 直接转 `float32` 送入模型。
- `funasr`：已真机验证（`paraformer-zh` + `fsmn-vad`，合成中文语音识别正确并返回字级时间戳）；统一走 HF 缓存（`funasr-paraformer-zh` / `funasr-fsmn-vad`），`AutoModel(..., hub="hf", disable_update=True)` + `pred_timestamp=True`，provider 自动还原空格化中文文本并输出 `words`；同样复用 `stems/vocals_stereo.wav`。
- `reference`（`--skip-transcribe --ref`）：纯录音室 + 完整歌词场景直跳对齐，非 `skip_transcribe_if_ref` Profile 会返回非阻断 `warnings`。

### 3.2 对齐后端与默认路由（`src/subhue/align/`）

- **`ctc`（`torchaudio.pipelines.MMS_FA`，20ms 帧）**：**`live_concert` / `studio_mv`（含 `live_concert_agent` / `live_concert_local`）默认首选**；通过 `phonetic_tokens()` 自动将日/中/英转写为小写罗马音，走 `soundfile` + 整窗联合对齐，避免 Windows `torchcodec` 依赖。
- **`qwen3`（`Qwen3-ForcedAligner-0.6B`，80ms 帧）**：**`podcast` / `variety_drama` / `screencast` / `short_clip` 默认首选**；支持 12s/16s ASR 分窗粗锚点 + `phonetic` 单调 DP + 单次 GPU 加载多窗联合对齐 + 塌缩区间邻居借时修复。
- **`auto` 路由规则**（`resolve_aligner`）：演唱段数量 `> 0` 且 `>=` 语音段数量时优先 `ctc`；语音为主且在 `qwen3` 11 语种内优先 `qwen3`；其余回退 `ctc`。
- **`anchor` / `dtw`**：基于 `faster-whisper` 词锚点做嫁接或字符级加权 DTW（`fast_draft` 默认 `dtw`），锚点模型可通过 Profile 的 `model` 字段配置（默认 `small`），两者均已在合成语音上端到端验证。
- **通用保护措施**：
  - 干声 WAV 缓存隔离（`align_16k_vocals.wav` / `analysis_16k_vocals.wav` + `mtime` 失效重建）。
  - `singing` 段禁用语音向 Silero VAD 钳位，避免漏检与误切拖音；`speech` 钳位后同步段首/段尾。
  - 窗口边界越界钳位、`bridge_singing_gaps()` 无真休止微间隙桥接、`trim_singing_tail()` 尾声静音/欢呼自动裁尾。
  - `subhue lint` / `inspect` 新增 `ALIGN_COLLAPSED`、`ALIGN_LONG_CUE`、`LOW_CPS` 告警。
  - `subhue patch`（`proofread` 模式）新增 `set_timing` 操作，用于可审计、可回滚的手动精修。

---

## 4. 近期关键提交记录

| Commit | 摘要 |
| --- | --- |
| `c84d895` | 统一本地 ASR 复用 `stems/vocals_stereo.wav`，模型权重强制命中 `models pull` 本地缓存并阻断静默下载 |
| `7d7fe7f` | 将 `live_concert` / `studio_mv` 默认对齐器切换为 `ctc`，`auto` 下演唱段优先 `ctc`、语音段优先 `qwen3` |
| `23c862c` | 固化尾声裁尾 `trim_singing_tail()`、对齐体检告警、Live 精修 SOP 与罗马音化 `MMS_FA` CTC |
| `3883b9f` | `subhue patch`（`proofread` 模式）新增 `set_timing` 操作 |
| `58d4d15` | 演唱段跳过语音向 Silero VAD 钳位、新增 `bridge_singing_gaps()` 与窗口越界钳位 |
| `e1a2f56` | 修复干声与混音 WAV 缓存文件名冲突（`align_16k_vocals.wav` / `analysis_16k_vocals.wav`） |
| `47c95a4` | 调整锚点窗口、跨窗重叠中点切分与零间隙邻居借时 |
| `ef93560` | 新增 ASR 分窗粗锚点 + `phonetic` 单调 DP + 多窗联合对齐 + 塌缩修复；修复 `tr_lang` 误覆盖 |
| `8683a36` | 对齐 `qwen-asr 0.0.6` 真实 API、补设 `HF_HUB_CACHE`、保留显式 `HF_ENDPOINT` 与塌缩保护 |
| `aad607c` | 新增显式 `--ref-format`（`inline` / `interleaved` / `monolingual`）与全局 `utf-8-sig` JSON 读取 |
| `3319926` | 落地 `safe_zone_detect`、`align_mode` 路由与端到端黄金流程测试 |
| `2abeed8` | 完成 7 大正交内置 Profile、`extends` 继承与 `provider_chain` 回退链 |

---

## 5. 真机素材实测结果（`samples/live/live.mp4`，已 gitignore）

- **素材规格**：48.683s、1920x1080、23.976 fps、SDR `bt709`、立体声 48 kHz；参考歌词 `live.txt` 为 18 句交替双语（含单色、2 色、4 色 Oklab 渐变与同行接力色）。
- **Demucs 干声分离**：首次含权重下载 31s，输出 `vocals_stereo.wav`（8.19 MB，48.683s 精确匹配）。
- **`MMS_FA` CTC（20ms 帧 + 罗马音）vs 人工复核真值**：
  - 零人工微调即达成 **18/18 `aligned`、0 插值**。
  - 绝大多数句子起止误差在 **±50~300ms** 内（如 `seg_0004` `+43/-36ms`、`seg_0006` `-36/+85ms`、`seg_0007` `+85/+46ms`、`seg_0018` 自动收在 `40.84s` 无拖尾）。
  - 唯一较大偏差为 `seg_0009 同じなんだ！` 长音提前切至 `17.53s`。
- **成片交付**：`samples/live/live_final.mp4`（91.51 MB，`h264_nvenc` `high` 档，48,683 ms，`warnings: []`，已换用本地 `./fonts/SourceHanSansCN-Bold.otf` 消除 `♪` 缺字，`lint` `error: 0 / warning: 0 / info: 0`）。
- **动态特效试烧与舞台演出验收（2026-12-23 / 24，`samples/live`）**：已完成 `glow_fx` / `glow_blur` / `fade` / `\kf` 动态试烧验收、清爽版琥珀金预设 [live_concert_amber.json](skill/templates/styles/live_concert_amber.json)（`Source Han Sans JP 46 Bold` + `Source Han Sans CN 52 Bold` + `#663618` 描边 + `\blur0.8` + 关闭全局外晕 + 纯白 `\kf` 预扫色）以及全套声明式舞台特效成品 `samples/live/live_fx_stage.mp4`（`92.05 MB`、`48,683 ms`、`h264_nvenc` `high`、`warnings: []`，含 `FOT-Yuruka Std UB` `title_card` / `calls` / `segment_roles` 分级发光与双旋转五角星；3 个中间对比视频已清理）。
- **卡拉 OK 与 `host_agent` 健壮性修复**：修复 `seg_0015`（`世界はひとつになる`）因上游 `0ms` 塌缩词 + `2.67s` 断层导致的 `\kf278` 卡顿（`_words_timing_healthy` 自动回退平滑分配）；修复 `chunker.py` 在 `1920x1080` 下输出 `853x480` 奇数宽度导致 `libx264` 必崩的 bug（`force_divisible_by=2`）；`host_agent` 补充 `--profile` 继承、参数变更失效重编与 `--fallback-provider qwen3-asr`；`ass_renderer.py` 已拆分出 `src/subhue/export/ass_fx.py`。
- **`audio-separator` vs `demucs` 同源实测（2026-12-23，RTX 3060 Ti，`MMS_FA` CTC + `qwen3-asr-1.7b`）**：
  - **耗时与干声规格**（`transcribe --skip-transcribe` + 分离 + CTC 对齐）：
    - `audio-separator`（`UVR-MDX-NET-Voc_FT.onnx`）：冷缓存首跑（含下载 ONNX 权重）**`53.56s`**，热缓存（权重已命中，`stems.cached=false`）**`37.52s`**；干声 `8,587,698` B、`44100 Hz` / 2ch / 16-bit / `48.683s`、`rms=0.1319`、`peak=0.8689`；`18/18 aligned`、`0` 插值。
    - `demucs`（`htdemucs`）：**`20.63s`**；干声 `8,587,664` B、`44100 Hz` / 2ch / 16-bit / `48.683s`、`rms=0.1522`、`peak=0.9901`；`18/18 aligned`、`0` 插值。
  - **CTC 时间戳差异（`audio-separator - demucs`）**：平均绝对偏差 `start = 51.2ms`、`end = 131.2ms`；多行边界完全一致（`0ms`）。显著差异：`seg_0001` end `-340ms`（`1.52s` vs `1.86s`）、`seg_0002` end `-320ms`（`3.52s` vs `3.84s`）、`seg_0003` end `+360ms`（`5.80s` vs `5.44s`）、`seg_0007` end `+320ms`（`12.73s` vs `12.41s`）、`seg_0009` end `+260ms`（`17.79s` vs `17.53s`）、`seg_0012` end `+440ms`（`27.75s` vs `27.31s`，连锁 `seg_0013` start `+440ms`）。
  - **`qwen3-asr-1.7b`（`ja`）整段对比**：两者互有胜负——`demucs` 电平更高，对 `絆の色、地球の色同じなんだ` 与 `大きな羽になって` 识别更完整；`audio-separator` 干声更干，保留了 `星のリズム`、`世界は一つになる`，但在密集和声处仍有失真（如 `絆のイラチキョのイラオリジナル`）。默认引擎保持 `demucs`（速度更快约 1.8x），`audio-separator` 作为 `--vocal-sep-engine audio-separator` 可选切换已验证可用。
- **MOSS 云端 ASR 直连实测（2026-12-23，`moss-transcribe-diarize-pro`，`ja`）**：
  - **原始混音（未分离，`live_concert`）**：耗时 **`15.43s`**，`usage`: `prompt_tokens=712`、`completion_tokens=396`、`total_tokens=1108`；输出 **`17` 段**（`S01` / `S02` / `S03`，`0.12–41.98s`）；`reconcile` 命中 **`15/18`** 句（`1:1: 7`、`1:N: 4`、`N:1: 0`，漏 `ref_011` / `ref_013` / `ref_014`）。
  - **Demucs 干声（复用 `stems/vocals_stereo.wav`，`studio_mv` + `--vocal-sep`）**：耗时 **`13.89s`**，`usage`: `prompt_tokens=712`、`completion_tokens=491`、`total_tokens=1203`；输出 **`23` 段**（自动把几乎全部伴唱/呼喊拆到 `S02`），主歌与副歌明显更准（如 `せーのでできた`、`つないだ手を`、`つないでこう`、`ハイハイ`、`僕らで作りなそうよ`）；`reconcile` 命中 **`18/18`** 句（**100%**，`unmatched_ref_lines: []`，`1:1: 13`、`1:N: 1`、`N:1: 3`）。
  - **实测结论**：`moss` 作为免本地显存的带说话人转录后端已完全跑通；在 Live 演唱场景下强烈建议先做人声分离（`vocal_sep_stage="pre_transcribe"`）再送 MOSS，并继续配合 `reconcile` + `align` 与短音频复核。
  - **长歌 `live2`（`5:12`，Demucs 干声，复用 `cloud_16k_vocals.wav` 10.0 MB，`ja`）**：耗时 **`34.05s`**（略快于 `qwen3-asr-1.7b` 的 `35.77s`），`usage`: `prompt_tokens=4161`、`completion_tokens=1349`、`total_tokens=5510`；输出 **`44` 段**、`20` 个说话人标签（`S01`–`S20`），主歌独唱/副歌合唱/`ララララ` 段**零塌缩**，且开场（`0.03s`）、中段喊麦（`106.41s`、`223.01s`）与结尾（`306.80s`）MC **全部干净归到 `S01`**（注意人名/专有名词如 `阿部美樹か` 仍需短音频复核）；`reconcile` 命中 **`49/52`** 句（`30` 提案：`1:1: 11`、`1:N: 19`、`N:1: 0`，仅漏 `ref_021` / `ref_042` / `ref_052`），优于 `qwen3-asr-0.6b`/`1.7b` 的 `48/52`。

### 5.2 合成中文语音本地链路回归

- **素材**：Windows TTS（Huihui zh-CN）生成 "今天天气很好，我们一起去公园散步。"，转 16 kHz 单声道 PCM16（4.693s）。
- **`faster-whisper`（`small`）**：识别 "今天天氣很好,我們一起去公園散步"，`01_raw` 0–3860ms；`--provider faster-whisper` 与 `fast_draft` Profile（`offline` + 默认 `dtw`）均跑通。
- **`funasr`（`paraformer-zh` + `fsmn-vad`）**：识别 "今天天气很好我们一起去公园散步"，句段 150–4350ms，返回 15 个字符级时间戳并转成 `words`。
- **对齐**：`anchor`、`dtw`、`ctc` 在该语音上均 1/1 `aligned`、0 插值；`lint` 仅提示默认字体缺失（测试工程未放字体）。

### 5.3 长歌 Live 实测（`samples/live2/live2.mp4` + `live2.txt`，已 gitignore）

- **素材规格**：312.661s（5:12）、1920x1080、23.976 fps、立体声 48 kHz；参考歌词 52 句交替双语，含单色 / 2 色 / 3 色 Oklab 渐变与重复副歌。
- **本地离线 Live 链路（`live_concert_local`，2026-12-23 全量复测）**：
  - **整段不分块（`ja`）**：`0.6B` 仅输出 `さく`（2 字），`1.7B` 仅输出 `サク`（2 字），长音频必须分块。
  - **未传 `--language`（自动语种，30s）**：`0.6B` 把日语副歌串成中文/英文；`1.7B` 甚至将 MC 与副歌意译成英文或转写为罗马音。长歌**必须显式传入 `--language <code>`**。
  - **固定 30s 硬切（`0.6B`, `ja`，改进前）**：`240–270s` 高活跃人声（`rms=0.1836`, `active_1s=30/30`）塌缩为 `ラ`（1 字）；`30.0s` 句中腰斩并重复 `で`；`reconcile` 39/52（旧记录 33/52）。
  - **30s `energy_valley` + 塌缩二分重试（`ja`）**：
    - `0.6B`（`45.59s`）：自动捕获 `237.85–265.725s` 塌缩块并在 `253.462s` 二分救回副歌，`reconcile` 44/52；
    - `1.7B`（`31.55s`）：零塌缩、零中文串字，歌词准确率显著提升，`reconcile` 44/52。
  - **默认 15s `energy_valley` + 塌缩二分重试 + `phonetic`/`reconcile` 优化（`ja`，当前默认）**：
    - `0.6B`（`29.70s`）：24 段、自动救回 `206.6–222.2s`，`reconcile` 16 提案（**48/52，48/49 非拟声歌词**，MC 零误吞）；
    - **`1.7B`（`35.77s`，推荐）**：24 段、自动救回 `206.6–222.2s`，**开场（`0–11s`）/ 中段（`222–238s`）/ 结尾（`306–313s`）MC 全部干净保留零误吞**；`reconcile` 16 提案（**48/52，48/49 非拟声歌词**，含 `prop_002=0.91`、`prop_006=1.00`、`prop_010=1.00`、`prop_011=0.83`、`prop_016=0.97`）。
  - **`faster-whisper-small` / `large-v3` 对照（`ja`，Demucs 干声）**：主歌 A/B 段与开场 MC 准确率极佳，其中 `large-v3` 仅 **`17.60s`** 跑完 `5:12`、`25` 段、`reconcile 27/52`；但两者在高能副歌与中后段均大面积漏识/吞段（`large-v3` 在 `70–126s`、`172–198s`、`198–265s` 塌缩，`265–312s` 全丢），印证长歌 Live 仍应优先用 `qwen3-asr`（`48/52`）或 `moss` 干声（`49/52`）。
- **近期修复与新功能（`718e15c` ~ `e66fabc`）**：
  - 新增星空粉紫演唱会预设 [live_concert_starry.json](skill/templates/styles/live_concert_starry.json)（`#480634` 主描边、`#901466` 副歌柔光、`#144672` MC 描边、`FOT-Yuruka Std UB` + `hook_stars: true`）。
  - 修复 `ass_renderer.py` 原文与译文间距异常：`seg_orig_margin_v` 改为按单句译文行数计算（1 行歌词保持 `97px` 紧凑间距，仅 2 行 MC 抬升至 `162px`）。
  - 统一 `cloud_asr.py`、`ir_builders.py`、`gemini.py` 未指定说话人默认颜色由 `#CCCCCC` 改回纯白 `#FFFFFF`。
  - 新增 `subhue suggest-fx` 命令（[fx_suggest.py](src/subhue/export/fx_suggest.py)）并持续增强：等权像素面积采样推荐 `amber` / `starry` / `multi`，亮度自适应（`bright` 描边 `+0.4`、`dark` `chorus_glow_blur` 封顶 `5.0`），自动识别重复 `chorus` / `mc` / 收尾短句 `hook`，输出 `review_items`（`mc_verify` / `long_cue` / `vocalization`），并支持 `--title` / `--subtitle` 自动生成开场 `title_card`；补齐 `pyproject.toml` 模板打包清单。
  - 新增 `subhue lint --fx-plan`（复用分字段字体校验）、`subhue transcribe --keyterms`（兼容 `--ref` 自动提取英文/混合热词）、`transcribe --for` 自动建工作区，以及非词时间戳提供商自动提示 `align --aligner ctc`。
  - 拆分 `io_cmd.py` → `io_preview.py`、`gemini.py`（`804` → `675` 行）→ `gemini_prompts.py`、`pipeline_cmd.py`（`734` → `612` 行）→ `pipeline_stages.py`。
  - 同步优化 [skill/SKILL.md](skill/SKILL.md) 与 4 份 `references/` 手册（补齐 Live 避坑速查、`set_timing`、`lint --fx-plan`、`--keyterms` 与示例 `FxPlan` 校验）。
- **最新成片交付 `samples/live2/live2_starry_v3.mp4`（已取代旧版 `live2_final.mp4` / `live2_amber.mp4` / `live2_starry*.mp4`）**：`584.31 MB`（`584,311,917` B）、`312,661 ms`、`h264_nvenc` `high`、`warnings: []`；全流程 Demucs → MOSS（`41s`、`63` 段、`S01`/`S02` 均纯白 `#FFFFFF`、`49/52` 对齐）→ `proofread`（补回 5 段 MC 与 8 句 `Lalala......`）→ `refine-timing`（`160` 切镜、`0` 重叠）→ `format-layout` → `live_concert_starry.json` + 副歌/hook 舞台特效烧录；导出 ASS 中 `CCCCCC` 计数为 `0`，4 关键帧抽检通过。
- **`host_agent` + `--local-fallback` 与多形态合成端到端验证（2026-12-23）**：
  - **竖屏 `short_clip`（`1080x1920` 中文 TTS）**：`probe` (`portrait`) → `faster-whisper` → `qwen3` 对齐 (`1/1 aligned`) → `refine-timing` → `format-layout` (`portrait`, `line_limits=12.0`) → `burn --quality web --allow-font-fallback`（`h264_nvenc`, `128 KB`, `8,081 ms`）全链路跑通（无 `--allow-font-fallback` 时正确触发 `FONT_MISSING` 门禁）。
  - **5.1 环绕声 `variety_drama`（标准 `FC/c2` 放中文 TTS，其余 5 声道 220Hz 正弦波）**：`probe` (`audio_channels=6`) → `center_channel=auto` 准确提取 `c2` → `FunASR` (`paraformer-zh`) 一字不差识别出「你好欢迎收看今天的测试视频这是一个竖屏和多声道端到端验证」→ `qwen3` 对齐 (`1/1 aligned, center_channel=true`)。
  - **`host_agent` 三段式 + `--local-fallback`**：`prepare --modality audio+keyframes` 生成 `chunk_000.m4a` 与关键帧拼图 → `ingest --chunk 0 --local-fallback` 经 `ensure_wav_16k()` 自动转 WAV 后交由 `faster-whisper-small` 真实补片 → `assemble` 成功产出 `01_raw.json`。
- **遗留观察**：`qwen3-asr` 分片权重校验已修复（`*.safetensors.index.json` 缺分片时 `models status` 与 worker 均返回未缓存）；`refine-timing` 已修复罗马音 `words` 覆写日文原文的 bug（`live2` 端到端 `56/56 aligned`、`lint` `error: 0 / warning: 16`、`export` `56 原文 / 48 译文 / 56 FX`、`preview-frame` `telemetry_ok: true`）；`layout.py` 已避开片假名单词内部折行；`doctor` 已对 `fonts.project_dirs` 去重；显式 `--provider qwen3-asr --model <unknown>` 已改为报错 `UNKNOWN_MODEL`；`write_json_atomic` 临时名已含线程 ID 与随机后缀。
- **并发健壮性**：并行 `view` + `reconcile` 暴露 Windows `os.replace(manifest.json)` 短暂 `PermissionError`，`write_json_atomic` 已加 5 次退避重试。

---

## 6. 已知限制与待办事项

### 已知限制

- 系统默认 `msyh.ttc` 缺少 `♪` 字形；本机已将完整 CJK+`♪` 字体放入 `./fonts/SourceHanSansCN-Bold.otf`（已 gitignore），`live_final.mp4`、`live_fx_stage.mp4` 与 `live2_starry_v3.mp4` 均已零告警烧录完成。
- 云端 API 中的 `gemini` / `deepgram` / `assemblyai` 尚未做真实 Key 回归（`moss` 已完成 `live.mp4` 与 `live2.mp4` 真机直连实测）；`faster-whisper` / `funasr` 目前仅在合成中文语音与局部对照上验证，尚未跑真实复杂 Live / 多语种全流程。
- 长歌 `live2` 的 CTC 对齐在个别 Live 长音/互动段会出现 `ALIGN_LONG_CUE` 告警（Qwen3-ASR 已升级为默认 15s `energy_valley` 谷底切分 + 塌缩二分重试）；追求逐句完美时可按需用 `set_timing` 手修。
- `dtw` 当前为「`faster-whisper` 词锚点 + 字符级加权 DTW」，并非直接读取 Whisper Cross-Attention 权重矩阵。
- 仓库 `.commandcode/` 按约定保持未跟踪、不提交、不加入 `.gitignore`。

### 建议下一步

1. **多形态真实素材回归**：补充真实竖屏短视频（测 `safe_zone_detect` + `short_clip`）、5.1 声道综艺/访谈（测 `center_channel=auto` + `variety_drama` / `podcast` + `qwen3` 语音对齐）、以及纯 `host_agent` 三段式多模态流程。
2. **补齐云端链路实测**：在有 `GEMINI_API_KEY` / `DEEPGRAM_API_KEY` / `ASSEMBLYAI_API_KEY` 时做云端多模态/音频回归；以及用真实 Live / 多语种素材进一步验证 `funasr`。
3. **可选精修与重构**：按需对 `live2` 个别 `ALIGN_LONG_CUE` 做 `set_timing` 手修或补加 `title_card` / `calls`；如后续继续膨胀，可再评估拆分 `host_agent.py`（`601` 行）与 `align/qwen3.py`（`600` 行）。
