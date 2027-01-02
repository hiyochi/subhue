# Benchmarks & Compatibility Notes

> [!WARNING]
> 以下真片数据为单机参考记录（单一测试机、少量私有样本），仅用于说明选型依据与大致量级，**不构成跨设备、跨曲风或统计意义上的性能承诺**。私有演唱素材受版权限制不随仓库分发，这部分表格无法直接复现。
>
> 如需在自己机器上验证核心确定性链路是否可运行（冒烟检查，**非性能基准**），见下方 [可复现合成冒烟检查（`scripts/smoke_repro.py`）](#可复现合成冒烟检查)。

本文档汇总基准测试摘要、公开语音样本回归与跨平台兼容性说明，供模型选型、硬件评估与故障排查参考。

## 参考测试环境

- **GPU / CUDA**：NVIDIA GeForce RTX 3060 Ti（8 GB VRAM，CUDA 13.x）
- **FFmpeg**：FFmpeg 9.1 full_build（`libass` / `zscale` / `scdet` / `dynaudnorm` / `nvenc`）
- **OS**：Windows 11（托管 venv：`torch 2.14.1+cu130`、`torchaudio 2.11.0+cu130`、`qwen-asr 0.0.6`、`demucs 4.1.0`、`audio-separator 0.49.1`、`faster-whisper 1.2.1`、`funasr 1.4.30`）

---

## 基准测试集

| 测试集 | 时长 | 规格 | 参考歌词 |
| --- | --- | --- | --- |
| **Bench-S（短篇 Live）** | `48.683s` | 1080p, 23.976 fps, SDR `bt709`, 48 kHz 立体声 | 18 句交替双语，含单色/2 色/4 色 Oklab 渐变 |
| **Bench-L（长歌 Live）** | `312.661s` | 1080p, 23.976 fps, SDR `bt709`, 48 kHz 立体声 | 52 句交替双语（含 MC、副歌重复与拟声段） |

---

## 1. 人声分离对比（Bench-S，RTX 3060 Ti）

| 引擎 / 模型 | 冷缓存耗时 | 热缓存耗时 | 干声电平（RMS / Peak） | `MMS_FA` CTC 结果 |
| --- | --- | --- | --- | --- |
| `demucs`（`htdemucs`，默认） | `31s`（含权重） | **`20.63s`** | `0.1522` / `0.9901` | `18/18 aligned`, `0` 插值 |
| `audio-separator`（`UVR-MDX-NET-Voc_FT.onnx`） | `53.56s`（含权重） | `37.52s` | `0.1319` / `0.8689` | `18/18 aligned`, `0` 插值 |
| `audio-separator`（`bs-roformer` / `ep_317_sdr_12.9755`） | —（610 MB 权重） | — | `0.1315` / `0.8625` | `18/18 aligned`, `0` 插值（`12.74s`） |

- 两者 CTC 时间戳平均绝对偏差：`start = 51.2 ms`、`end = 131.2 ms`（多行完全一致；个别拖音/尾音处相差 `260–440 ms`）。
- 搭配 `qwen3-asr-1.7b`（`ja`）识别互有胜负：`demucs` 电平更高、对部分长句更完整；`audio-separator` 干声更干净但密集和声处偶有失真。默认保留 `demucs`（热缓存快约 `1.8×`）。

## 2. ASR 后端对比（Bench-L，5m12s，Demucs 干声，`ja`）

| 后端 / 配置 | 耗时 | 输出段数 | `reconcile` 命中 | 关键观察 |
| --- | --- | --- | --- | --- |
| `qwen3-asr-0.6b`（整段不分块） | — | 1 | — | 早停塌缩为 2 字；**长音频必须分块** |
| `qwen3-asr-1.7b`（整段不分块） | — | 1 | — | 同样塌缩为 2 字；**未传 `--language` 会串语/英译** |
| `qwen3-asr-0.6b`（固定 30s 硬切） | — | — | `39/52` | 高活跃副歌塌缩，边界句中腰斩 |
| `qwen3-asr-0.6b`（30s `energy_valley` + 二分重试） | `45.59s` | — | `44/52` | 自动捕获并二分救回塌缩块 |
| `qwen3-asr-1.7b`（30s `energy_valley` + 二分重试） | `31.55s` | — | `44/52` | 零塌缩、零中文串字 |
| `qwen3-asr-0.6b`（**默认 15s** `energy_valley` + 二分重试） | `29.70s` | 24 | **`48/52`**（非拟声 `48/49`） | MC 零误吞 |
| `qwen3-asr-1.7b`（**默认 15s** `energy_valley` + 二分重试） | `35.77s` | 24 | **`48/52`**（非拟声 `48/49`） | 开场/中段/结尾 MC 均干净保留 |
| `moss-transcribe-diarize-pro`（Demucs 干声） | **`34.05s`** | 44 | **`49/52`** | 零塌缩，MC 集中归到主说话人；专有名词仍需短音频复核 |
| `faster-whisper-large-v3`（Demucs 干声） | `17.60s` | 25 | `27/52` | 主歌 A/B 与 MC 极准，但高能副歌与中后段大面积漏识 |

### 原始混音 vs Demucs 干声（Bench-S，`moss`）

- 原始混音：`15.43s`，`17` 段，`reconcile 15/18`（漏 3 句）。
- Demucs 干声：`13.89s`，`23` 段（自动将多数伴唱/呼喊分轨），`reconcile 18/18`（`100%`）。
- **建议**：Live 演唱场景优先启用人声分离（`vocal_sep_stage="pre_transcribe"`），并配合 `reconcile` + `align --aligner ctc`。

## 3. 对齐精度（Bench-S，`MMS_FA` CTC）

- 零人工微调达成 `18/18 aligned`、`0` 插值。
- 对比人工复核真值，绝大多数句起止误差在 `±50–300 ms` 内，尾声静音/欢呼自动裁尾。

---

## 真实语音回归

以下结果来自 RTX 3060 Ti、Windows 11 和 FFmpeg 9.1 上的单机试验。访谈素材和生成的字幕不随仓库分发。

### 宿主代理长片与换轨

- 159.961 秒日语多人访谈使用 `audio+keyframes` 和 `--chunk-minutes 1` 切成 3 片，相邻分片重叠 7 秒。通过 `ingest --local-fallback --fallback-provider faster-whisper --language ja` 导入三片。只导入首片时，`resume-brief` 报告 2 片待处理，重跑 `prepare` 跳过已入库的首片。
- 三片草稿共 99 段，`assemble` 后剩 93 段。检查两个重叠区中点附近的字幕顺序和相邻重复时，发现一组重复来自同一分片的 ASR 草稿。没有逐句人工真值，未测漏句率。
- Qwen3 默认流程精对齐 40 段，53 段插值。无分离、直接对齐的对照为 45 段精对齐，48 段插值。CTC 无分离、直接对齐为 89 段精对齐，4 段插值，导出 93 条 SRT。该样本优先选 CTC。
- 从该访谈截取 45 秒，将对白混入 5.1 中置并保留另一条立体声音轨。更换轨道和中置状态后，旧草稿不再参与续跑。恢复设置后重新复用了原草稿。显式指定 `--center-channel` 和使用 `variety_drama` 自动选择中置声道时，faster-whisper 均转录出 17 段，Qwen3 均精对齐全部 17 段。SRT 导出成功。原生 5.1 混音仍待验证。
- 当前环境已验证代理媒体、草稿协议和本地回退。宿主模型独立听看并撰写多模态草稿仍待验收。

### 扩展后端实测记录（RTX 3060 Ti，单机参考）

以下数据来自同一台测试机上的真实素材对照（`multi_talk` 160 s 4 人日语访谈、`short` 70 s 日语独白、`en15` 17 s 英文、`Bench-S` BS-RoFormer 48.7 s 日语干声歌词）。

| 类别 | 后端 / 配置 | 素材 | 耗时 | 关键结果 |
| --- | --- | --- | --- | --- |
| **对齐** | `qwen3`（`max_window_ms = 240s`） | `multi_talk`（72 段） | `15.60s` | `10/72` 精对齐（`13.9%`），`1` 窗 |
| **对齐** | `qwen3`（`max_window_ms = 120s`） | `multi_talk`（72 段） | `10.56s` | `10/72` 精对齐（`13.9%`），`2` 窗 |
| **对齐** | `qwen3`（`max_window_ms = 60s`） | `multi_talk`（72 段） | `14.01s` | `27/72` 精对齐（`37.5%`），`3` 窗 |
| **对齐** | `qwen3`（`max_window_ms = 30s`） | `multi_talk`（72 段） | `10.26s` | `52/72` 精对齐（`72.2%`），`6` 窗 |
| **对齐** | **`qwen3`（新默认 `15s`）** | `multi_talk`（72 段） | **`10.81s`** | **`64/72` 精对齐（`88.9%`）**，`12` 窗 |
| **对齐** | **`cohere`（`30s` 窗，Apache-2.0）** | `multi_talk`（72 段） | `28.63s` | **`70/72` 精对齐（`97.2%`）**，`0` `unaligned_words` |
| **对齐** | **`cohere`（Apache-2.0）** | `Bench-S` BS-RoFormer 干声 | `19.52s` | **`18/18` 精对齐（`100%`）**，`0` `unaligned_words` |
| **对齐** | `ctc`（`MMS_FA`，`CC-BY-NC 4.0`） | `multi_talk`（72 段） | **`8.11s`** | **`71/72` 精对齐（`98.6%`）**，`3` 窗 |
| **分离** | `nemotron-3-diarization`（平滑后） | `multi_talk`（160 s） | **`9.75s`** | `54` turns（原 87 碎片）、`3` 位说话人、`12` 处重叠说话 |
| **ASR** | `faster-whisper-large-v3-turbo` | `multi_talk` / `short` / `live` | `25.7s` / `16.1s` / `10.8s` | `61` / `22` / `0` 段（原混音零幻觉复读） |
| **ASR** | `funasr-nano`（25 s 分块 + 重复惩罚 `1.05`） | `short`（70 s）/ `multi_talk`（160 s） | `17.4s` / `31.05s` | 长音频稳定、零复读 |
| **ASR** | `moss-local`（0.9B，免 `trust_remote_code`） | `en15`（17 s）/ `short`（70 s） | `8.64s` / `40.84s` | `9` 段（`22.8 tok/s`）/ `16` 段带标点与说话人标签 |
| **ASR** | **`kanaria`（纯 CPU INT8 ONNX，~275 MB）** | `short`（70 s）/ `multi_talk`（160 s） | **`10.49s` / `15.49s`** | `6.7×` / `10.3×` 实时，40 ms 逐字时间戳，命中 `若葉睦`/`渡瀬ゆずき` |
| **ASR** | **`haas-ja-v1.5-int8`（ONNX，733 MB，无需 NeMo）** | `short`（70 s）/ `multi_talk`（160 s） | **`3.29s` / `4.85–8.81s`** | `--chunk-seconds 180` 完整保留开场首句；串联 `resegment` + `align cohere` 共 `23.87s`（`53/53 aligned`、`0` 未对齐词） |
| **ASR（对照）** | `cohere-2b` / `qwen3-1.7b`（GPU） | `short`（70 s）/ `multi_talk`（160 s） | `30.7s/29.3s`｜`45.9s/81.2s` | 仅记录单机耗时对照 |

### 多语种全局 DP 断句消融（5 条英文评论片，合计 ~2h04m / 19,656 词，纯只读）

在 5 条已对齐的真实 YouTube 评论片（`hinamatsuri` 47.9m、`how_learning_japanese` 29.6m、`elden_ring` 16.5m、`soremachi` 12.4m、`next_fromsoft` 18.0m）上，以只读方式对 `04_aligned.json` + 缓存 `align_16k.wav` + 缓存镜头切点执行 `resegment_ir(..., regroup=True)`（`default`：`5500ms / 68ch`；`commentary`：`7500ms / 700ms / 68ch / merge_short=True`）。

| 视频（时长 / 原条数 / 镜头数） | 样式 | `A_fallback` | `C_small` | `D_small+pros+shots`（修复前） | `D_small+pros+shots`（限幅+快剪衰减后） |
| --- | --- | --- | --- | --- | --- |
| `hinamatsuri`（47.9m / 841 / 1787） | default | 988（<1s: 65, cps: 181） | 1009（72, cps: 173, gap: 0） | 1031（88, cps: 183） | **1019（78, cps: 182, gap: 0）** |
| `hinamatsuri` | commentary | 952（32, cps: 169） | 976（38, cps: 164, gap: 0） | 987（41, cps: 174） | **982（40, cps: 171, gap: 0）** |
| `how_learning_japanese`（29.6m / 631 / 3389） | default | 743（63, cps: 251） | 757（67, cps: 255） | 807（98, cps: 278） | **786（76, cps: 271）** |
| `how_learning_japanese` | commentary | 728（46, cps: 244） | 733（42, cps: 247） | 767（57, cps: 263） | **757（47, cps: 260）** |
| `elden_ring`（16.5m / 250 / 321） | default | 332（51, cps: 51） | 333（56, cps: 51） | 357（71, cps: 58） | **353（66, cps: 57）** |
| `elden_ring` | commentary | 314（34, cps: 43） | 314（36, cps: 41） | 324（45, cps: 43） | **323（43, cps: 43）** |
| `soremachi`（12.4m / 213 / 789） | default | 256（26, cps: 65） | 266（34, cps: 62） | 281（40, cps: 71） | **277（37, cps: 69）** |
| `soremachi` | commentary | 248（16, cps: 63） | 255（21, cps: 58） | 271（30, cps: 68） | **265（27, cps: 66）** |
| `next_fromsoft`（18.0m / 325 / 801） | default | 401（41, cps: 50） | 410（48, cps: 49） | 428（61, cps: 51） | **417（52, cps: 50）** |
| `next_fromsoft` | commentary | 384（24, cps: 47） | 387（25, cps: 45） | 396（29, cps: 46） | **392（26, cps: 45）** |

- **硬指标**：全部 40 组 `CROSS_CUE_BRACKET_SPLIT` 均为 `0`，`default` 样式 `over_chars` 均为 `0`。
- **性能（CPU，纯 stdlib `prosody` 无 `numpy`）**：`punct-multilingual-small` 单次推理 **2.4–4.5 s**（RTF `0.0020–0.0034`）；`prosody` **3.2–13.5 s**（RTF `0.0043–0.0052`，5 条评论片实测 SNR `27.0–35.8 dB`、`confidence = 1.0`）。
- **结论**：将辅信号（`energy_valley + pitch_reset + shot_cut`）联合封顶（有标点 `<= 1.5`、无标点 `<= 4.0`）并对快剪（`> 0.35` 次/秒）衰减镜头权重后，既消除了 `Overall,` 等短开头被碎切的问题，又完整保留了 `slice of life shows are also useful for Japanese beginners` / `less dialogue | that tends to be...` 等语义子句切分；`commentary` 样式稳定将 `< 1s` 短条率降低 **36%–48%**。中/日语带 BGM 真片与 `punct-multilingual-base` 对照仍待后续补充。

### 多语种 CTC 与中文 FunASR

使用 [FLEURS](https://huggingface.co/datasets/google/fleurs) 的 [固定版本](https://huggingface.co/datasets/google/fleurs/tree/70bb2e84b976b7e960aa89f1c648e09c59f894dd) 中的真实朗读录音。每种语言取开发集 1 条，将参考文字分成两段，以整条音频为联合对齐窗口。16 段均获得按顺序、位于音频范围内的时间戳。字符列比较获得时间戳的标记数和送入模型的罗马化标记数。样本缺少人工边界标注，无法据此计算时间偏差。

| 语言 | FLEURS 配置 | 样本文件名（省略 `.wav`） | CTC 字符数 |
| --- | --- | --- | ---: |
| 韩语 | `ko_kr` | `10030969252796176788` | 170 / 170 |
| 俄语 | `ru_ru` | `10005687533826592442` | 180 / 180 |
| 阿拉伯语 | `ar_eg` | `10013199422658976283` | 70 / 70 |
| 法语 | `fr_fr` | `10132087162443371989` | 202 / 202 |
| 德语 | `de_de` | `10031412691154736538` | 123 / 123 |
| 西班牙语 | `es_419` | `10027710469591428283` | 79 / 79 |
| 葡萄牙语 | `pt_br` | `10021311324523185658` | 122 / 122 |
| 中文 | `cmn_hans_cn` | `10116334326946811387` | 142 / 142 |

中文 FunASR `paraformer-zh` 的字符错误率为 0%（干净语音）和 4.5%（同一录音以 FFmpeg 混入幅度 0.10、种子 24 的粉红噪声）。韩、俄、阿拉伯和法语各取 1 条，对照结果为漏识或大量错字。字符错误率按小写后的字母、汉字和数字计算，忽略空格、标点和其他符号。

## 云端冒烟检查

先检查项目是否配置了四个云端服务（`gemini`、`deepgram`、`assemblyai`、`moss`）的凭据。命令只输出配置状态，不发请求或显示密钥。

```bash
uv run python scripts/smoke_cloud.py
```

配置凭据后，给脚本一段明确获准发送到所选服务、最长 30 秒、大小不超过 10 MiB 的语音。可重复传入 `--provider` 选择服务，省略时检查四家。

```bash
uv run python scripts/smoke_cloud.py --provider gemini --language en --allow-upload approved.wav
uv run python scripts/smoke_cloud.py --provider moss --language en --allow-upload approved.wav
```

检查会验证服务返回有时间戳的转录。Gemini 还要求续跑返回相同段落且不发出网络请求，并查询已上传资源是否已删除。脚本不会主动触发策略拦截。输出保留临时工作区路径以便排查失败或清理资源。

- **2026-12-31 实测记录（`Qwen3-TTS-12Hz-1.7B-CustomVoice` 多语种夹具，5 条共 `1.27 MB`）**：
  - `moss`（`moss-transcribe-diarize-pro`，`api.mosi.cn`）：全部 5 条通过（共 `28s`、计费 `50s`）。`en_smoke`（`S01`，`110–6080 ms`）逐词精确命中 `subhue` / `MOSS`；`zh_smoke`（`S01`，`0–7440 ms`）精确命中 `subhue` / `MOSS`；`ja_smoke`（`S01`，`120–6090 ms`）逐字精确；`en_diarize` 准确分离 `S01` / `S02`（`4` 段）并命中 `Subhue` / `MOSS`；`zh_diarize` 准确分离 `S01` / `S02`（`2` 段），命中 `SUBHUE`（`MOSS` 误识为 `HAUZ`）。当前分级：`beta`（保留 `explicit_only = true`）。
  - `moss-local`（`OpenMOSS-Team/MOSS-Transcribe-Diarize`，0.9B）：`en_smoke`（`spk_1`，`80–5210 ms`）准确识别 `sub hue` / `moss`；`zh_diarize` 准确分离 `spk_1` / `spk_2`（中文句中英文专名 `subhue` / `MOSS` 未传热词时误识为 `SapiHill` / `耗子`）。当前分级：`beta`。
  - `gemini`、`deepgram`、`assemblyai`：测试环境缺少对应凭据，尚未执行真实请求。

### 多语种 TTS 测试夹具（不提交到 Git）

仓库仅保留纯文本台词清单 [fixtures_manifest.json](../scripts/fixtures_manifest.json) 与两个独立脚本，不提交任何二进制音频到 Git：

- **本地生成并打包（独立 `qwen3-tts` 环境，不污染 `subhue` 依赖）**：

```bash
<qwen3-tts-venv>/python scripts/gen_tts_fixtures.py --pack
```

默认输出到 `~/.cache/subhue/fixtures/`，同时生成 `manifest.generated.json`（含模型名、许可证、`sha256`、时长与每轮说话人区间）和 `subhue-tts-fixtures-v1.tar.gz`（含 `.sha256`）。可将压缩包上传为 GitHub Release Asset。

- **克隆仓库后拉取或校验缓存（纯标准库，零额外依赖）**：

```bash
uv run python scripts/fetch_fixtures.py --url <release-asset-url> --sha256 <expected-sha256>
uv run python scripts/fetch_fixtures.py --verify-only
```

---

## 跨平台兼容性说明

1. **`audio-separator 0.49.1`（Windows）**：依赖 `diffq-fixed 0.2.4`（仅提供 `cp310–cp313` wheel）、`onnxruntime-gpu`/`onnxruntime` extra 与上游漏声明的 `audioread`。`ENV_GROUPS["vocal-sep"]` 已固定 Python `3.13`（版本不匹配时自动重建），按 CUDA 自动选择 `[gpu]`/`[cpu]` extra 并显式安装 `audioread`。
2. **`faster-whisper 1.2.1` + `av 19.x`**：PyAV 19.0.0 移除了 `av.open(..., metadata_errors=...)` 参数，导致直接传文件路径给 `faster-whisper` 时报 `TypeError`。`subhue` 的 worker 经标准库 `wave` + `numpy` 直接读取 16 kHz PCM16 WAV 绕过 PyAV 解码，同时 `ENV_GROUPS["local-asr"]` 已约束 `"av<19"`（如 `av==18.1.1`）以兼容直接调用。等 `faster-whisper` 正式发布修复 PyAV 19 兼容性（不再传 `metadata_errors`）的新版本后，再移除 [`runner.py`](../src/subhue/core/runner.py) 中的 `"av<19"` 约束。
3. **FunASR 与镜像下载**：模型统一走 Hugging Face 缓存（`hub="hf", disable_update=True`），`models pull` 默认设置 `HF_HUB_DISABLE_XET=1` 以兼容 `hf-mirror` 等第三方镜像端点。
4. **Windows 系统默认字体**：`msyh.ttc` 缺少 `♪` 等符号字形，建议通过 `subhue fonts pull --pack starter` 安装（或将完整 CJK+符号字体放入 `./fonts/`），并运行 `subhue lint --strict` 验证。
5. **FFmpeg 9.x `-filters` 输出格式**：部分构建第一列 flags 为 2 位字符（如 `..`、`TS`、`.S`），`check_capabilities()` 已兼容 2~3 位 flags 解析。

---

## 可复现合成冒烟检查

> [!NOTE]
> `scripts/smoke_repro.py` 是零外部素材、零网络依赖的**冒烟检查（smoke test），不是性能基准**；它不覆盖 Demucs 耗时、ASR 召回、MMS_FA 对齐误差或 HDR 烧录。它已纳入 Ubuntu 与 Windows 双平台 CI，用于断言多语种（日 / 英 / 韩 / 俄 / 中）`reconcile` 对账不误吞 MC 干扰句、Oklab 渐变 ASS 导出及可选的 FFmpeg 合成视频生成链路可正常工作：

```bash
uv run python scripts/smoke_repro.py
uv run python scripts/smoke_repro.py --with-ffmpeg
```

端到端黄金回归（WER / CER / 边界 MAE、旋转/SAR、HDR10 203 nits PQ 叠加、5.1 中置声道提取、`host_agent` 三段式与 `studio_mv` 全流程）同样全部基于测试时生成的合成素材，可直接运行：

```bash
uv run pytest -q tests/golden
```
