# Roadmap & Validation Matrix

> 面向开源用户与贡献者的项目进度与验证覆盖矩阵。版本变更见 [CHANGELOG.md](./CHANGELOG.md)，基准测试与跨平台兼容性备忘见 [docs/benchmarks.md](./docs/benchmarks.md)。

## 里程碑总览

| 阶段 | 状态 | 核心能力 |
| --- | --- | --- |
| **Phase 1：骨架、隔离区与云端闭环** | ✅ 已完成 | 多视频隔离工作区、`manifest` 脏检测、IR v1、追加式补丁与乐观锁/`rollback`、凭据脱敏与预算熔断、`doctor`/`probe`/`view`/`lint`/`shift`/`export`、`host_agent` 三段式协议、Gemini 适配器 |
| **Phase 2：托管环境、离线 Live 与分轨对齐** | ✅ 主力链路已验证 | `align-qwen`、`align-ctc`、`vocal-sep`（Demucs / `audio-separator`）、`local-asr`（`faster-whisper` / `funasr`）独立 venv 管理与离线推理 |
| **Phase 3：应援色对账与特效闭环** | ✅ 已完成 | `[color=...]` 字素级解析、显式 `--ref-format`、跨脚本音素归一与迭代 Smith-Waterman 对账、非破坏性 `format-layout`、`suggest-fx`、Oklab 渐变、`preview-frame` 遥测、`--editable` ↔ `import-sub` 往返 |
| **Phase 4：烧录封装、任务治理与 Skill** | ✅ 主力链路已验证 | `h264_nvenc` / `libx264` 烧录、HDR10 203 nits 叠加（含 HLG 保留）、VFR/5.1 适配、`safe_zone_detect`、`.ttc`/`.otc` 子集化 MKV 封装、异步任务治理、`SKILL.md` 及 references |

## 后端验证矩阵

| 类别 | 后端 | 验证层级 | 备注 |
| --- | --- | --- | --- |
| **云端 ASR / 多模态** | `moss` | ✅ 真片实测 | `moss-transcribe-diarize-pro`，干声 + `reconcile` + `align --aligner ctc` 跑通 |
| **云端 ASR / 多模态** | `gemini` | 🟡 Mock / 单测 | 尚未做真实 Key 端到端回归（含策略拦截与分片续跑） |
| **云端 ASR / 多模态** | `deepgram` | 🟡 Mock / 单测 | 尚未做真实 Key 端到端回归 |
| **云端 ASR / 多模态** | `assemblyai` | 🟡 Mock / 单测 | 尚未做真实 Key 端到端回归 |
| **宿主反转控制** | `host_agent` | 🟢 合成端到端 | `prepare` → `ingest`（含 `--local-fallback`）→ `assemble` 跑通；待真实复杂多模态长片回归 |
| **本地离线 ASR** | `qwen3-asr`（0.6B / 1.7B） | ✅ 真片实测 | 默认 15s `energy_valley` 切分 + 塌缩二分重试，需显式传入 `--language` |
| **本地离线 ASR** | `faster-whisper`（`small` / `large-v3`） | 🟢 合成 + 对照实测 | 主歌/MC 准确率好，但长歌高能副歌易漏识；适合语音与快速草稿 |
| **本地离线 ASR** | `funasr`（`paraformer-zh` + `fsmn-vad`） | 🟢 合成端到端 | 含 5.1 中置声道中文识别；待真实复杂噪声/多语种验证 |
| **声学对齐** | `ctc`（`torchaudio` `MMS_FA`，20ms） | ✅ 真片实测 | `live_concert` / `studio_mv` 默认首选；支持日/中/英/韩/俄/拉丁重音罗马化 |
| **声学对齐** | `qwen3`（`Qwen3-ForcedAligner-0.6B`，80ms） | 🟢 合成 + 分窗回归 | `podcast` / `variety_drama` / `screencast` / `short_clip` 默认首选 |
| **声学对齐** | `anchor` / `dtw` | 🟢 合成端到端 | 基于 `faster-whisper` 词锚点 + 字符级加权 DTW（非 Cross-Attention 矩阵） |
| **人声分离** | `demucs`（`htdemucs`） | ✅ 真片实测 | 默认引擎，速度快约 1.8× |
| **人声分离** | `audio-separator`（`UVR-MDX-NET-Voc_FT.onnx`） | ✅ 真片实测 | 可选 `--vocal-sep-engine audio-separator` |
| **本地说话人分离** | `wespeaker-resnet293`（ONNX） | ✅ 真片实测 | `CC-BY-4.0` 免门禁 ~109 MB；4 人日语访谈 + `ward` 聚类 + `h264_nvenc` 试烧跑通 |
| **本地说话人分离** | `funasr-campplus`（`cam++`） | ✅ 真片实测 | 中文轻量默认（~28 MB，免门禁）；日语相近女声区分度弱于 `wespeaker-resnet293` |

图例：`✅` 真实复杂媒体实测 ｜ `🟢` 合成媒体端到端验证 ｜ `🟡` Mock / 单元测试覆盖

## 质量基线

- 测试套件：`uv run pytest -q`（含单元测试、黄金集指标与真实 FFmpeg/`libass`/`zscale` 回归；为避免文档数字漂移，具体条数以 CI 实时运行输出为准）
- 静态与格式检查：GitHub Actions 在 `ubuntu-latest` 执行 `ruff check .`、`ruff format --check .`、`ty check`，并在 `ubuntu-latest` 与 `windows-latest` 双平台执行 `pytest -q`
- 发版约定：项目处于 `0.y.z` Alpha 阶段；后续尽量将修复与功能按批聚合发版，重大改动先发 `rc` 预发布验证，避免在单日内连续推送多个正式 patch 版本。

## 已知限制与待办

### 已知限制
- 部分系统默认 CJK 字体（如 Windows `msyh.ttc`）缺少 `♪` 等符号字形，交付前建议配合 `subhue lint --fx-plan --strict` 检查并提供完整字形字体。
- `dtw` 当前为「词锚点 + 字符级加权 DTW」，尚未直接读取 Whisper Cross-Attention 权重。
- 长歌 Live 个别拖音/互动句在自动 CTC 对齐后仍可能出现 `ALIGN_LONG_CUE`，可通过 `subhue patch`（`set_timing`）按需精修。
- 本地纯声纹分离（`campplus` / `wespeaker-resnet293`）不支持重叠说话分离；多人音色相近且含笑声抢话时建议显式传 `--num-speakers` 或使用 `gemini` / `host_agent` 多模态角色锚定。

### 下一步计划
- **多形态真实素材回归**：真实竖屏短视频已完成回归（`1080×1920` `opus` 口播：`short_clip` + `safe_zone_detect` + Silero VAD + `qwen3` 20/20 对齐 + `h264_nvenc` MP4/AAC 转码试烧）；待补真实 5.1 环绕声访谈/综艺（`center_channel=auto` + `qwen3` 对齐）、纯 `host_agent` 多模态长片。
- **云端链路实测**：补齐 `gemini` / `deepgram` / `assemblyai` 真实 API Key 回归测试。
- **多语种实测**：验证 `ko` / `ru` / `ar` / 带重音拉丁语种（`fr`/`de`/`es`/`pt`）在真实音频上的 `phonetic` 与 `MMS_FA` CTC 对齐效果。
- **预览与采样进一步优化**：评估对长视频的批量帧采样与 `funasr` 真实多语种/噪声验证。
