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
| **宿主反转控制** | `host_agent` | ✅ 真片实测（本地回退） | 160 秒日语访谈切为 3 片，已验证关键帧、续跑、换轨、合并、对齐和 SRT 导出。宿主模型独立生成多模态草稿仍待验收。 |
| **本地离线 ASR** | `qwen3-asr`（0.6B / 1.7B） | ✅ 真片实测 | 默认 15s `energy_valley` 切分 + 塌缩二分重试，需显式传入 `--language` |
| **本地离线 ASR** | `faster-whisper`（`small` / `large-v3` / `large-v3-turbo`） | ✅ 真片实测 | 默认 `condition_on_previous_text=False` 抑制 BGM/静音复读；原混音 Live 样本零幻觉；适合语音与快速草稿 |
| **本地离线 ASR** | `cohere-asr`（`2.0` / `2.0-nano`） | ✅ 真片实测 | `Apache-2.0` 免门禁，复用 `local-asr`（`transformers>=5.27.0`），14 语种（不含 `ru`）含自动检测与 10 ms 词时间戳；2B 版 160 s 访谈 `6.04 s`（`26.5×`）、峰值 `~5.0 GB` VRAM，`nano` 版 `3.85 s`（`41.6×`）、`~1.6 GB`；Live 混音会循环，演唱仍需干声或 `qwen3-asr` |
| **本地离线 ASR** | `moss-local`（`MOSS-Transcribe-Diarize` 0.9B） | ✅ 真片实测 | `Apache-2.0`，免 `trust_remote_code` 自动兼容原权重键名；17 s 英文 `8.64 s`（9 段）、70 s 日语 `40.84 s`（16 段带标点与说话人） |
| **本地离线 ASR** | `funasr-nano`（`Fun-ASR-Nano-2512-hf` 0.8B） | ✅ 真片实测 | `Apache-2.0`，25 s `energy_valley` 分块 + `repetition_penalty=1.05`；70 s 日语 `17.4 s`、160 s 多人日语 `31.05 s` 零复读 |
| **本地离线 ASR** | `kanaria`（`Parakeet-Inc/kanaria` INT8 ONNX） | ✅ 真片实测 | `Apache-2.0`，纯日语 CPU 极速（~275 MB，零新依赖）；70 s `10.49 s`（`6.7×`）、160 s `15.49 s`（`10.3×`），含 40 ms 逐字时间戳 |
| **本地离线 ASR** | `haas-ja`（`Haas-ja-v1.5-ONNX` INT8） | ✅ 真片实测 | `Apache-2.0`，纯日语极速高精度（733 MB，零 NeMo）；70 s `3.29 s`（`21.3×`）、160 s `4.85 s`（`33×`），支持 `verbatim`/`intended` 与 `--word` 热词 |
| **本地离线 ASR** | `funasr`（`paraformer-zh` + `fsmn-vad`） | ✅ 真实录音对照 | 中文样本的干净 / 加噪字符错误率为 0% / 4.5%。韩、俄、阿拉伯、法语对照表现差，不应把当前中文模型用于这些语种。 |
| **声学对齐** | `ctc`（`torchaudio` `MMS_FA`，20 ms） | ✅ 真片和多语种录音 | 日语访谈 71/72（8.11 s）。另有 8 种语言的 FLEURS 短样本对齐记录。**权重协议为 `CC-BY-NC 4.0`（非商用）** |
| **声学对齐** | `qwen3`（`Qwen3-ForcedAligner-0.6B`，80 ms） | ✅ 真片实测 | `Apache-2.0`；有时序段落默认窗口已收紧至 `15 s`（160 s 日语访谈由 `10/72` 提至 `64/72`），`reference` 占位歌词保留 `120 s` |
| **声学对齐** | `cohere`（`cohere-transcribe-2.0`，10 ms） | ✅ 真片实测 | `Apache-2.0`，30 s 窗实测 160 s 日语访谈 `70/72`（`0` 未对齐）、`Bench-S` BS-RoFormer 干声 `18/18`（`100%`） |
| **声学对齐** | `sofa`（`qiuqiao/SOFA`，歌声专用） | 🟡 单测覆盖 | `MIT`，可选外部 ONNX / PyTorch 推理（`SUBHUE_SOFA_DIR` + `SUBHUE_SOFA_MODEL`），内置纯 Python TextGrid / HTK 解析 |
| **声学对齐** | `anchor` / `dtw` | 🟡 Mock / 合成端到端 | `v0.1.15` 已接入 `align/dtw.py` + `align_whisper_dtw`（`faster-whisper` teacher-forced Cross-Attention DTW），退化/不可用时回退锚点 DTW 与 Silero/RMS VAD 补时插值；真实 GPU `model.model.align()` 端到端实测待补 |
| **人声分离** | `demucs`（`htdemucs`） | ✅ 真片实测 | 默认引擎，速度快约 1.8× |
| **人声分离** | `audio-separator`（`UVR-MDX-NET-Voc_FT.onnx` / RoFormer） | ✅ 真片实测 | `bs-roformer` `Bench-S` 干声 `RMS=0.1315/Peak=0.8625`，CTC `18/18 aligned` |
| **本地说话人分离** | `wespeaker-resnet293`（ONNX） | ✅ 真片实测 | `CC-BY-4.0` 免门禁 ~109 MB；4 人日语访谈 + `ward` 聚类 + `h264_nvenc` 试烧跑通；`v0.1.15` 新增 `extract_speaker_embeddings` 与跨分片余弦重连（实音频重连验收待补） |
| **本地说话人分离** | `nemotron-3-diarization`（Sortformer） | ✅ 真片实测 | 160 s 多人日语访谈 `9.75 s`（~16.4× 实时），平滑后 `54` turns、`3` 说话人、`12` 处重叠说话 |
| **本地说话人分离** | `funasr-campplus`（`cam++`） | ✅ 真片实测 | 中文轻量默认（~28 MB，免门禁）；日语相近女声区分度弱于 `wespeaker-resnet293` |

图例：`✅` 真实复杂媒体实测 ｜ `🟢` 合成媒体端到端验证 ｜ `🟡` Mock / 单元测试覆盖

## 质量基线

- 测试套件：`uv run pytest -q`（含单元测试、黄金集指标与真实 FFmpeg/`libass`/`zscale` 回归；为避免文档数字漂移，具体条数以 CI 实时运行输出为准）
- 静态与格式检查：GitHub Actions 在 `ubuntu-latest` 执行 `ruff check .`、`ruff format --check .`、`ty check`，并在 `ubuntu-latest` 与 `windows-latest` 双平台执行 `pytest -q`
- 发版约定：项目处于 `0.y.z` Alpha 阶段；后续尽量将修复与功能按批聚合发版，重大改动先发 `rc` 预发布验证，避免在单日内连续推送多个正式 patch 版本。

## 已知限制与待办

### 已知限制
- 部分系统默认 CJK 字体（如 Windows `msyh.ttc`）缺少 `♪` 等符号字形，交付前建议配合 `subhue lint --fx-plan --strict` 检查并提供完整字形字体。
- 长歌 Live 个别拖音/互动句在自动 CTC 对齐后仍可能出现 `ALIGN_LONG_CUE`，可通过 `subhue patch`（`set_timing`）按需精修。
- 本地纯声纹分离（`campplus` / `wespeaker-resnet293`）不支持重叠说话分离；需要重叠分离时可选 `--diarize-model nemotron-3-diarization`，或使用 `gemini` / `host_agent` 多模态角色锚定。
- `torchaudio.pipelines.MMS_FA` 默认权重遵循 `CC-BY-NC 4.0`（非商用）；商用场景请改用 `qwen3`、`cohere` 或 `sofa` 对齐器。
- `resegment --sbd` 目前仅提供可选 ONNX 钩子与契约，未内置或托管默认 SBD 模型权重（缺模型时自动跳过并记录 `sbd_status = "skipped_no_model"`）。
- `FireRedASR2-AED`（Apache-2.0，中文与方言专精）暂未内置，因其需独立仓库依赖且无原生 `transformers` 模型类；后续如需要可作为可选外部适配器接入并复用 `energy_valley` ≤60 s 切分。

### 已落地（v0.1.15）
- [x] Silero/RMS VAD 活跃区间补时回退（`interpolate_words`、`repair_collapsed_segments`、`degrade_align`）。
- [x] WeSpeaker 跨分片声纹重连核心逻辑（`extract_speaker_embeddings`、`relink_chunk_speakers`，接入 `gemini --fill-blocked-chunks` 与 `host_agent` 汇编）。
- [x] Whisper Cross-Attention DTW 对齐与 teacher-force 放宽重试（`align/dtw.py`、`align_whisper_dtw`），自动回退锚点 DTW 与 VAD 插值。
- [x] 可选 ONNX 句界（SBD）模型辅助 `resegment` 钩子（`--sbd` / `--sbd-model`）。
- [x] 单源 Provider 注册表（`src/subhue/providers/registry.py`）与注册表/文档/worker 任务契约测试。
- [x] 结构化 JSON 转写直通导入命令 `subhue import-transcript`（支持 `segments`/`utterances`/`words`/`speakers` 直入 `01_raw`）。
- [x] 修复发布前 `ruff format`、`ty check`、`test_cohere_asr.py` 与 `_write_audio_cache_sig` 目录创建问题，并推送 `v0.1.15`。

### 已落地（v0.1.18）
- [x] 短视频分段预判修复（区分 `asr_chunk_count` 与 `segmentation_level`）、`transcribe` 动态结构化 `next_action`。
- [x] `split_segment` 新增 `split_before_word` 与 `preserve_alignment`，优先保留逐词时间戳与对齐状态。
- [x] `resegment --strategy agent --prepare / --apply`（支持单段切分与跨段闭区间重组）。
- [x] `review-clips --range START-END` 及按 `--fps` 自动调整联系表网格。
- [x] `plan.short_video_guidance` 短视频 `host_agent` 路由提示。
- [x] `subhue stats` 性能统计与 worker 耗时 / CUDA 峰值显存透传。
- [x] `FxPlan` 默认值与安全预设对齐，`manifest.json` 记录 `fx_plan` 摘要，并新增 `UNBALANCED_QUOTES` 与 `lint --fx-plan` 非阻断 `info` 防呆检查。
- [x] 同步 `skill/SKILL.md` 与 `skill/references/*.md`（含禁止从零手写 `fx_plan.json` 规则）。

### 待办清单

> 生产可用性专项检查清单另见 [docs/production-readiness.md](./docs/production-readiness.md)。

#### P0：实测验收（新链路与关键路径）
- [ ] **`v0.1.15` 隔离环境端到端实测**：在 `local-asr` GPU 环境跑真实音频验收 `align_whisper_dtw`（`model.model.align()` 精度与退化重试）、WeSpeaker 跨分片/补片声纹重连效果，以及 `import-transcript` → `align` / `burn` 完整链路。
- [ ] **云端链路真 Key 回归**：为 `gemini`、`deepgram`、`assemblyai` 配置凭据后，使用获准上传的语音运行 [云端冒烟检查](./docs/benchmarks.md#云端冒烟检查)（含真实策略拦截与分片续跑验收）。
- [ ] **多形态真实素材回归**：补原生 5.1 混音素材、真实长片/多轨/中断续跑，以及支持音视频输入的宿主模型独立生成 `host_agent` 多分片草稿的验收。
- [ ] **Aegisub 人工往返验收**：在真实 Aegisub 中完成 `export --editable` → 人工编辑 → `import-sub --dry-run` / 并发合并保护验收，并验证宿主 Agent 汇总通知流程。

#### P1：文档同步与精度基线
- [ ] **Skill 文档同步**：将 `import-transcript`、`resegment --sbd / --sbd-model` 与 `speaker_relink` 字段说明补充进 `skill/SKILL.md` 及 `skill/references/`，确保 `subhue update-skill` 后 Agent 可直接调用。
- [ ] **多语种对齐精度量化**：为韩、俄、阿拉伯、法、德、西、葡、中语音补充人工时间标注，量化边界误差（中位数 / P95）及更多说话人/背景噪声场景表现。
- [ ] **预览与采样性能测量**：测量单次 FFmpeg 关键帧拼图在超长视频及不同编码格式下的耗时与内存占用。
- [ ] **可选 SBD 模型验证**：评估并实测一个轻量开源 ONNX 句界模型配合 `resegment --sbd` 在无标点口语长段（如 `kanaria` / `qwen3-asr` 输出）上的切句收益。

#### P2：按需扩展（非阻塞）
- [ ] **极简 Key 池轮转**：仅在出现免费层多 Key 并发或 `429` 限流需求时，在 `config.get_secret` 外增加 `*_KEYS` / 逗号分隔轮转并同步接入日志脱敏。
- [ ] **新云端 ASR 适配器**：仅在现有云端回归完成且确有独有需求（如 `ElevenLabs Scribe`、`MAI-Transcribe-2.5`）时，复用 `src/subhue/providers/cloud_asr.py` 扩展并登记至 `providers/registry.py`。
- [ ] **外部中文/方言适配器**：按需评估 `FireRedASR2-AED` 可选外部适配器接入。
- [ ] **后端支持等级公布**：结合实测结果在文档中维护稳定/测试中/实验性分级、授权限制与返工成本记录。
