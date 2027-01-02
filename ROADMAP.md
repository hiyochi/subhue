# Roadmap & Validation Matrix

> 面向开源用户与贡献者的项目进度与验证覆盖矩阵。版本变更见 [CHANGELOG.md](./CHANGELOG.md)，基准测试与跨平台兼容性备忘见 [docs/benchmarks.md](./docs/benchmarks.md)。

## 里程碑总览

| 阶段 | 状态 | 核心能力 |
| --- | --- | --- |
| **Phase 1：骨架、隔离区与云端闭环** | ✅ 已完成 | 多视频隔离工作区、`manifest` 脏检测、IR v1、追加式补丁与乐观锁/`rollback`、凭据脱敏与预算熔断、`doctor`/`probe`/`view`/`lint`/`shift`/`export`、`host_agent` 三段式协议、Gemini 适配器 |
| **Phase 2：托管环境、离线 Live 与分轨对齐** | ✅ 主力链路已验证 | `align-qwen`、`align-ctc`、`vocal-sep`（Demucs / `audio-separator`）、`local-asr`（`faster-whisper` / `funasr`）独立 venv 管理与离线推理 |
| **Phase 3：应援色对账与特效闭环** | ✅ 已完成 | `[color=...]` 字素级解析、显式 `--ref-format`、跨脚本音素归一与迭代 Smith-Waterman 对账、非破坏性 `format-layout`、`suggest-fx`、Oklab 渐变、`preview-frame` 遥测、`--editable` ↔ `import-sub` 往返 |
| **Phase 4：烧录封装、任务治理与 Skill** | ✅ 主力链路已验证 | `h264_nvenc` / `libx264` 烧录、HDR10 203 nits 叠加（含 HLG 保留）、VFR/5.1 适配、`safe_zone_detect`、`.ttc`/`.otc` 子集化 MKV 封装、异步任务治理、单源 Provider 注册表、`import-transcript`、`SKILL.md` 及 references |

## 后端验证矩阵

| 类别 | 后端 | 验证层级 | 备注 |
| --- | --- | --- | --- |
| **云端 ASR / 多模态** | `moss` | ✅ 真片实测 | `moss-transcribe-diarize-pro`，干声 + `reconcile` + `align --aligner ctc` 跑通 |
| **云端 ASR / 多模态** | `gemini` | 🟡 Mock / 单测 | 尚未做真实 Key 端到端回归（含策略拦截与分片续跑） |
| **云端 ASR / 多模态** | `gemini-transcribe` | 🟡 Mock / 单测 | 专用音频转写（`gemini-transcribe-1`，词级时间戳 / diarization / 1,000 热词），待真 Key 回归 |
| **云端 ASR / 多模态** | `deepgram` | 🟡 Mock / 单测 | 尚未做真实 Key 端到端回归 |
| **云端 ASR / 多模态** | `assemblyai` | 🟡 Mock / 单测 | 尚未做真实 Key 端到端回归 |
| **宿主反转控制** | `host_agent` | 🟡 轻度实测（待全场景验收） | 本地回退链路已跑通 160 秒日语访谈 3 片切分、关键帧、续跑、换轨、合并、对齐和 SRT 导出；目前仅在 Antigravity（Gemini Helium）做过轻度验证，全场景可用性及 Codex（GPT 6.3 Astra）兼容性均待验收。 |
| **本地离线 ASR** | `qwen3-asr`（0.6B / 1.7B） | ✅ 真片实测 | 默认 15s `energy_valley` 切分 + 塌缩二分重试，需显式传入 `--language` |
| **本地离线 ASR** | `faster-whisper`（`small` / `large-v3` / `large-v3-turbo`） | ✅ 真片实测 | 默认 `condition_on_previous_text=False` 抑制 BGM/静音复读；原混音 Live 样本零幻觉；适合语音与快速草稿 |
| **本地离线 ASR** | `cohere-asr`（`2.0` / `2.0-nano`） | ✅ 真片实测 | `Apache-2.0`，无需 HF Token，复用 `local-asr`（`transformers>=5.27.0`），14 语种（不含 `ru`）含自动检测与 10 ms 词时间戳；2B 版 160 s 访谈 `6.04 s`（`26.5×`）、峰值 `~5.0 GB` VRAM，`nano` 版 `3.85 s`（`41.6×`）、`~1.6 GB`；Live 混音会循环，演唱仍需干声或 `qwen3-asr` |
| **本地离线 ASR** | `moss-local`（`MOSS-Transcribe-Diarize` 0.9B） | ✅ 真片实测 | `Apache-2.0`，无需 `trust_remote_code`；17 s 英文 `8.64 s`（9 段）、70 s 日语 `40.84 s`（16 段带标点与说话人） |
| **本地离线 ASR** | `funasr-nano`（`Fun-ASR-Nano-2512-hf` 0.8B） | ✅ 真片实测 | `Apache-2.0`，25 s `energy_valley` 分块 + `repetition_penalty=1.05`；70 s 日语 `17.4 s`、160 s 多人日语 `31.05 s` 零复读 |
| **本地离线 ASR** | `kanaria`（`Parakeet-Inc/kanaria` INT8 ONNX） | ✅ 真片实测 | `Apache-2.0`，纯日语 CPU 极速（~275 MB，零新依赖）；70 s `10.49 s`（`6.7×`）、160 s `15.49 s`（`10.3×`），含 40 ms 逐字时间戳 |
| **本地离线 ASR** | `haas-ja`（`Haas-ja-v1.5-ONNX` INT8） | ✅ 真片实测 | `Apache-2.0`，纯日语极速高精度（733 MB，无需安装 NeMo）；70 s `3.29 s`（`21.3×`）、160 s `4.85 s`（`33×`），支持 `verbatim`/`intended` 与 `--word` 热词 |
| **本地离线 ASR** | `funasr`（`paraformer-zh` + `fsmn-vad`） | ✅ 真实录音对照 | 中文样本的干净 / 加噪字符错误率为 0% / 4.5%。韩、俄、阿拉伯、法语对照表现差，不应把当前中文模型用于这些语种。 |
| **声学对齐** | `ctc`（`torchaudio` `MMS_FA`，20 ms） | ✅ 真片和多语种录音 | 日语访谈 71/72（8.11 s）。另有 8 种语言的 FLEURS 短样本对齐记录。**权重协议为 `CC-BY-NC 4.0`（非商用）** |
| **声学对齐** | `qwen3`（`Qwen3-ForcedAligner-0.6B`，80 ms） | ✅ 真片实测 | `Apache-2.0`；有时序段落默认窗口 `15 s`（160 s 日语访谈 `64/72`），`reference` 占位歌词保留 `120 s` |
| **声学对齐** | `cohere`（`cohere-transcribe-2.0`，10 ms） | ✅ 真片实测 | `Apache-2.0`，30 s 窗实测 160 s 日语访谈 `70/72`（`0` 未对齐）、`Bench-S` BS-RoFormer 干声 `18/18`（`100%`） |
| **声学对齐** | `sofa`（`qiuqiao/SOFA`，歌声专用） | 🟡 单测覆盖（未配置 `needs_setup`） | 源码 `MIT`（权重协议以所选模型为准），可选外部 ONNX / PyTorch 推理（需自配 `SUBHUE_SOFA_DIR` + `SUBHUE_SOFA_MODEL` + 16 kHz 干声）；内置纯 Python TextGrid / HTK 解析；当前固定 `--g2p Dictionary`（暂未暴露 `--dictionary` 参数）且 `decision_matrix` 仍按源码标 `commercial_ok: True` |
| **声学对齐** | `anchor` / `dtw` | 🟡 Mock / 合成端到端 | 已支持 `faster-whisper` teacher-forced Cross-Attention DTW，退化或不可用时回退锚点 DTW 与 Silero/RMS VAD 补时插值；真实 GPU 端到端实测待补 |
| **人声分离** | `demucs`（`htdemucs`） | ✅ 真片实测 | 默认引擎，速度快约 1.8× |
| **人声分离** | `audio-separator`（`UVR-MDX-NET-Voc_FT.onnx` / RoFormer） | ✅ 真片实测 | `bs-roformer` `Bench-S` 干声 `RMS=0.1315/Peak=0.8625`，CTC `18/18 aligned` |
| **本地说话人分离** | `wespeaker-resnet293`（ONNX） | ✅ 真片实测 | `CC-BY-4.0`，无需 HF Token，~109 MB；4 人日语访谈 + `ward` 聚类 + `h264_nvenc` 试烧跑通；已支持跨分片余弦声纹重连（实音频重连验收待补） |
| **本地说话人分离** | `nemotron-3-diarization`（Sortformer） | ✅ 真片实测 | 160 s 多人日语访谈 `9.75 s`（~16.4× 实时），平滑后 `54` turns、`3` 说话人、`12` 处重叠说话 |
| **本地说话人分离** | `funasr-campplus`（`cam++`） | ✅ 真片实测 | 中文轻量默认（~28 MB，无需 HF Token）；日语相近女声区分度弱于 `wespeaker-resnet293` |

图例：`✅` 真实复杂媒体实测 ｜ `🟢` 合成媒体端到端验证 ｜ `🟡` Mock / 单元测试覆盖

## 质量基线

- 测试套件：`uv run pytest -q`（含单元测试、黄金集指标与真实 FFmpeg/`libass`/`zscale` 回归；为避免文档数字漂移，具体条数以 CI 实时运行输出为准）
- 静态与格式检查：GitHub Actions 在 `ubuntu-latest` 执行 `ruff check .`、`ruff format --check .`、`ty check`，并在 `ubuntu-latest` 与 `windows-latest` 双平台执行 `pytest -q`
- 发版约定：项目处于 `0.y.z` Alpha 阶段；重大改动优先通过 `rc` 预发布版本验证，常规修复尽量按批合并发布。

## 已知限制与待办

> 各版本已落地的变更详见 [CHANGELOG.md](./CHANGELOG.md)，生产可用性评估与复测记录见 [docs/production-readiness.md](./docs/production-readiness.md)。

### 已知限制
- 部分系统默认 CJK 字体（如 Windows `msyh.ttc`）缺少 `♪` 等符号字形，交付前建议配合 `subhue lint --fx-plan --strict` 检查并提供完整字形字体。
- 长歌 Live 个别拖音/互动句在自动 CTC 对齐后仍可能出现 `ALIGN_LONG_CUE`，可通过 `subhue patch`（`set_timing`）按需精修。
- 本地纯声纹分离（`campplus` / `wespeaker-resnet293`）不支持重叠说话分离；需要重叠分离时可选 `--diarize-model nemotron-3-diarization`，或使用 `gemini` / `host_agent` 多模态角色锚定。
- `torchaudio.pipelines.MMS_FA` 默认权重遵循 `CC-BY-NC 4.0`（非商用）；商用场景请改用 `qwen3`、`cohere`，或自备商用许可权重的 `sofa` 对齐器（`qiuqiao/SOFA` 源码为 `MIT`，社区预训练权重协议以具体模型为准）。
- `resegment` 已注册可选 88 语种标点/边界模型 `punct-multilingual-small`（默认轻量，~289 MB，Apache-2.0）与 `punct-multilingual-base`（高精度档，~675 MB，Apache-2.0），可通过 `subhue models pull` 按需下载；缺失时自动降级为声学/韵律/标点 DP（旧 `--sbd` 钩子无模型时仍记录 `sbd_status = "skipped_no_model"`）。
- `FireRedASR2-AED`（Apache-2.0，中文与方言专精）暂未内置，因其需独立仓库依赖且无原生 `transformers` 模型类；后续如需要可作为可选外部适配器接入并复用 `energy_valley` ≤60 s 切分。

### 待办清单

#### P0：实测验收（新链路与关键路径）
- [ ] **隔离环境端到端实测**：在 `local-asr` GPU 环境跑真实音频验收 Whisper Cross-Attention DTW 对齐精度与退化重试、WeSpeaker 跨分片/补片声纹重连效果，以及 `import-transcript` → `align` / `burn` 完整链路。
- [ ] **云端链路真 Key 回归**：为 `gemini`、`deepgram`、`assemblyai` 配置凭据后，使用获准上传的语音运行 [云端冒烟检查](./docs/benchmarks.md#云端冒烟检查)（含真实策略拦截与分片续跑验收）。
- [ ] **多形态真实素材回归**：补原生 5.1 混音素材、真实长片/多轨/中断续跑验收。
- [ ] **`host_agent` 多宿主与全场景验收**：
  - 在 **Antigravity（Gemini Helium）** 中从轻度验证扩展到各核心场景（`live_concert` / `variety_drama` / `anime` / `commentary` / `screencast` / `short_clip`、多分片长片、多语种与说话人锚定），核验宿主模型独立生成多模态草稿的质量、续跑稳定性与边界行为。
  - 在 **Codex（GPT 6.3 Astra）** 中验收 `host_agent` 三段式流程（`prepare` / `ingest` / `assemble`），确认音视频输入能力、关键帧拼图理解、输出 Schema 遵循度，以及 `--no-host-audio` / 不支持音频时的降级与提示行为。
- [ ] **Aegisub 人工往返验收**：在真实 Aegisub 中完成 `export --editable` → 人工编辑 → `import-sub --dry-run` / 并发合并保护验收，并验证宿主 Agent 汇总通知流程。

#### P1：文档同步与精度基线
- [x] **Skill 文档同步**：已将 `import-transcript`、`resegment --sbd / --sbd-model`、`speaker_relink`、`align-lyrics`（含 `--cross-aligner` / `--scan-unmatched`）、`fonts check-ass --brief`、`lint-ass --fix-floats / --verbose-fonts`、`inspect --unmatched-emit-patch`、`add_segment`、`neon_flash.json` 及 `letterbox` 探测说明补充进 `skill/SKILL.md` 及 `skill/references/`，确保 `subhue update-skill` 后 Agent 可直接调用。
- [ ] **多语种对齐精度量化**：为韩、俄、阿拉伯、法、德、西、葡、中语音补充人工时间标注，量化边界误差（中位数 / P95）及更多说话人/背景噪声场景表现。
- [ ] **预览与采样性能测量**：测量单次 FFmpeg 关键帧拼图在超长视频及不同编码格式下的耗时与内存占用。
- [ ] **可选 SBD 模型验证**：评估并实测一个轻量开源 ONNX 句界模型配合 `resegment --sbd` 在无标点口语长段（如 `kanaria` / `qwen3-asr` 输出）上的切句收益。

#### P2：按需扩展（非阻塞）
- [ ] **极简 Key 池轮转**：仅在出现免费层多 Key 并发或 `429` 限流需求时，在 `config.get_secret` 外增加 `*_KEYS` / 逗号分隔轮转并同步接入日志脱敏。
- [ ] **新云端 ASR 适配器与网关**：已提升为下方「下一大版本专项：云端 ASR 可用性优化与多服务商接入」统一跟踪。
- [ ] **外部中文/方言适配器**：按需评估 `FireRedASR2-AED` 可选外部适配器接入。
- [ ] **SOFA 歌声对齐托管按需安装与适配器补齐**：当前仅完成单测覆盖、默认 `needs_setup`（未配置外部仓库与模型，且尚未经过真实干声端到端实测）。启用前还存在两处待完善项：一是 [sofa.py](./src/subhue/align/sofa.py) 固定传 `--g2p Dictionary`、未暴露 `--dictionary` 透传参数；二是 [decision_matrix.py](./src/subhue/core/decision_matrix.py) 仍仅按源码 `MIT` 将 `sofa` 标为 `commercial_ok: True`，未区分权重协议。后续待真实干声实测通过后，评估将轻量 ONNX 推理前处理集成或独立为托管 `align-sofa` venv，并选取授权明确、带 SHA-256 校验及配套词典的分语言模型接入 `subhue models pull`（替代手动 `git clone qiuqiao/SOFA` 与配置 `SUBHUE_SOFA_DIR` / `SUBHUE_SOFA_MODEL`）。
- [ ] **歌声专用对齐备选方案调研结论（暂缓实现）**：`subhue` 需同时兼顾个人用户与商业用户，后续接入新歌声对齐后端时必须区分**源码协议**与**权重协议**（商用友好方案与非商用可选方案明确分层提示，参考现有 `MMS_FA` 处理方式）：
  - **HubertFA / HFA（`wolfgitpr/HubertFA`，商用友好优先候选）**：受 SOFA 启发，支持纯 ONNX 推理（无需 PyTorch），预训练资源包约 `240–250 MB`，覆盖 `zh`、`ja`、`en`、`yue` 与换气声检测；仍需干声与词典，接口形态最接近 [sofa.py](./src/subhue/align/sofa.py)，可直接复用 TextGrid 解析与干声缓存。源码 `Apache-2.0`，接入前需逐一核验具体预训练权重协议。
  - **HyperSync（`HyperAGILab/HyperSync` / `HyperSync-420M`，非商用可选候选）**：约 `420M` 参数（~`1.05 GB` BF16 safetensors；GPU 载入 ~`1.06 GB`、4 分钟立体声峰值 ~`4.1–5.0 GB` VRAM，RTX 4080S 约 `0.8–1.1 s`；CPU FP32 回退约 `3.5 GB` RAM、3.5 分钟约 `14 s`）。主打**免干声分离、免词典、立体声感知**，10 ms 级多语种（含中、日、英、德、法、西及句内混语），原生输出 `.json` / `.lrc` / `.ass` / `.ttml`，适合 `align-lyrics` 与 MV / Live。源码 `Apache-2.0`，但**权重为 `CC BY-NC-SA 4.0`（非商用）**；若未来接入须隔离为独立可选环境并明确标注非商用限制。
  - **暂不优先**：**SingAlign**（`pymaster17/SingAlign`，仅中/英、缺日语，权重 `CC-BY-NC-SA-4.0`，核心对齐头仍为 `HubertFA`）；**STARS**（`gwx314/STARS`，含 MIDI 音符与演唱技法多任务，仍建议干声分离且以中/英为主，对纯字幕时间轴过重）。
  - **其他参考**：**LyricFA**（`openvpi/dataset-tools`，偏 SVS 数据集预处理、主要中/英）、**schufo/lyrics-aligner**（TASLP 2021，偏英文等拉丁语系）、**SongTrans**（`arXiv:2409.14619`，端到端词-音符联合转录与对齐，偏研究框架）。
- [ ] **后端支持等级公布**：结合实测结果在文档中维护稳定/测试中/实验性分级、授权限制与返工成本记录。
- [ ] **大模块按职责拆分（中期维护）**：[src/subhue/cli/pipeline_cmd.py](./src/subhue/cli/pipeline_cmd.py)（`2807` 行）、[src/subhue/cli/io_cmd.py](./src/subhue/cli/io_cmd.py)（`2157` 行）、[src/subhue/postprocess/resegment.py](./src/subhue/postprocess/resegment.py)（`2274` 行）与 [src/subhue/export/ass_qa.py](./src/subhue/export/ass_qa.py)（`1192` 行）体积已偏大，后续迭代可顺手按子命令/职责（如 `transcribe`、`align`、`export`）拆分以降低维护成本。

#### 下一大版本专项：云端 ASR 可用性优化与多服务商接入

> 当前 `subhue` 以本地 ASR 为主；下一大版本计划全面优化云端 ASR 可用性并接入更多直连服务与聚合网关。

**架构与可用性基座**
- [ ] **拆分 [cloud_asr.py](./src/subhue/providers/cloud_asr.py) 并统一工厂分发**：参照 [gemini_transcribe.py](./src/subhue/providers/gemini_transcribe.py) 将 Deepgram / AssemblyAI / MOSS 与后续新增服务拆为独立模块，移除 [pipeline_cmd.py](./src/subhue/cli/pipeline_cmd.py) 中的 `{"deepgram", "assemblyai", "moss"}` 硬编码分支，统一收敛至 `_PROVIDER_FACTORIES` / `providers/registry.py`。
- [ ] **抽离公共云端压缩、切片与合并管线（如 `providers/cloud_chunking.py`）**：默认上传压缩音频（`m4a` / `mp3` / `flac`）替代 16 kHz mono WAV（约 `115 MB/小时`）；复用 [chunker.py](./src/subhue/media/chunker.py) 的 `chunk_ranges` / `encode_audio_chunk_capped` 及 overlap 去重逻辑，切片场景统一使用 `c{chunk_index}_` 局部说话人 ID 前缀。
- [ ] **解除单厂商常量硬编码**：将 [pipeline_stages.py](./src/subhue/cli/pipeline_stages.py) 的 `parse_keyterms` 改为按 `CloudModelSpec.keyterms_limit` 驱动（替代写死的 `MOSS_MAX_KEYTERMS` / `MOSS_MAX_KEYTERM_LEN`）；将 [env_cmd.py](./src/subhue/cli/env_cmd.py) 的 `secrets` 检查改为从 `cloud_provider_env_map()` 动态生成。
- [ ] **完善注册表元数据与成本 / 隐私护卫**：为 `ProviderSpec` 补充 `max_file_bytes`、`max_duration_s`、`base_url_env`；网关类能力优先按 `CloudModelSpec` 声明而非写死在 `ProviderSpec`；新增按时长计费护卫 `max_cloud_audio_minutes_per_run`（配合现有 `max_cloud_tokens_per_run`）；聚合网关默认 `explicit_only = True` 并在 `recipient` 中如实标注双重云端转发链路。
- [ ] **能力如实上报与下游衔接**：对无原生词级时间戳或说话人分离的模型/响应，在 `ProviderOutput.capabilities` 如实置为 `False`，交由下游 `align` / `diarize`（`qwen3` / `ctc` 等）自动接管，避免静默降级为整段粗时间轴。
- [ ] **现有云端后端可用性打磨**：配合真 Key 完成 `gemini`、`gemini-transcribe`、`deepgram`、`assemblyai` 端到端回归，并统一完善重试退避、`429` 限流提示与错误诊断信息。

**新服务商与网关接入（按优先级）**
- [ ] **ElevenLabs（`scribe_v3` / `scribe_v2`，优先直连）**：对接 `POST https://api.elevenlabs.io/v1/speech-to-text`（`xi-api-key`），单文件支持 `5 GB` / `15 小时`免切片，覆盖词级时间戳、说话人分离（最多 `32` 人）、`keyterms` 与音频事件标签；需区分 `words` 中的普通词、`spacing` 与 `audio_event`（后者映射为 `sound_event`）。文档：<https://elevenlabs.io/zh/speech-to-text>
- [ ] **OpenRouter（统一网关首选）**：对接 `POST https://openrouter.ai/api/v1/audio/transcriptions`（支持 `multipart/form-data` 与 JSON `input_audio` 纯 base64）及 `GET /api/v1/audio/transcriptions/models` 模型发现，覆盖 ElevenLabs Scribe、OpenAI Whisper / `gpt-transcribe`、Microsoft `MAI-Transcribe-2.5` 等；默认 `explicit_only = True`。
- [ ] **MiniMax（`asr-1.0`，国内网络与中文补强）**：对接 `POST https://api.minimax.cn/v1/audio/transcription`（支持 `MINIMAX_BASE_URL` 切换国内/国际端点），`response_format=verbose_json` 解析 `segments`、`n_speakers` 与说话人标签；强制启用自动切片（硬上限 `500 秒` / `50 MB`，不支持裸 PCM）。文档：<https://platform.minimax.cn/docs/guides/speech-to-text>
- [ ] **OpenAI（`gpt-transcribe`）**：仅围绕新模型接入，注意 `whisper-1`、`gpt-4o-transcribe`、`gpt-4o-mini-transcribe`、`gpt-4o-transcribe-diarize` 将于 `2027-02-26` 关停；单文件上限约 `25 MB`，需走自动切片并核验最新时间戳字段，必要时配合下游本地强制对齐。文档：<https://developers.openai.com/zh-Hans/api/docs/guides/speech-to-text>
- [ ] **Vercel AI Gateway（低优先级）**：STT 不兼容 OpenAI `/v1/audio/transcriptions`，需单独适配 `POST https://ai-gateway.vercel.sh/v4/ai/transcription-model`（专用协议头 + JSON base64 `audio` / `mediaType`），排在 OpenRouter 之后按需评估。文档：<https://vercel.com/docs/ai-gateway/modalities/speech-to-text>
