# Benchmarks & Compatibility Notes

> [!WARNING]
> 以下真片数据为**作者单机参考记录（`n = 1` 硬件、`2` 个私有样本）**，仅用于记录选型过程与量级参考，**不构成跨设备、跨曲风或统计意义上的性能承诺**。私有演唱素材受版权限制不随仓库分发，因此这部分表格不可直接复现。
>
> 如需在自己机器上验证核心确定性链路可运行（冒烟检查，**非性能基准**），见下方 [可复现合成冒烟检查（`scripts/smoke_repro.py`）](#可复现合成冒烟检查)。

本文档记录 `subhue` 在公开参考硬件上的脱敏基准测试摘要与跨平台兼容性说明，供评估模型选型、硬件需求与故障排查参考。测试媒体为私有演唱素材，仅列出规格指标而不随仓库分发。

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

## 跨平台兼容性说明

1. **`audio-separator 0.49.1`（Windows）**：依赖 `diffq-fixed 0.2.4`（仅提供 `cp310–cp313` wheel）、`onnxruntime-gpu`/`onnxruntime` extra 与上游漏声明的 `audioread`。`ENV_GROUPS["vocal-sep"]` 已固定 Python `3.13`（版本不匹配时自动重建），按 CUDA 自动选择 `[gpu]`/`[cpu]` extra 并显式安装 `audioread`。
2. **`faster-whisper 1.2.1` + `av 19.1.0`**：存在 `av.open(metadata_errors=...)` 不兼容。worker 经标准库 `wave` + `numpy` 直接读取 16 kHz PCM16 WAV 绕过 PyAV 解码。
3. **FunASR 与镜像下载**：模型统一走 Hugging Face 缓存（`hub="hf", disable_update=True`），`models pull` 默认设置 `HF_HUB_DISABLE_XET=1` 以兼容 `hf-mirror` 等第三方镜像端点。
4. **Windows 系统默认字体**：`msyh.ttc` 缺少 `♪` 等符号字形，建议在项目 `./fonts/` 中放入完整 CJK+符号字体（如 Source Han Sans / Noto Sans CJK）并通过 `subhue lint --fx-plan --strict` 验证。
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
