# Changelog

All notable changes to `subhue` are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.1.29] - 2027-01-02

### Added
- **Skill 触发优化、精简路由与多宿主安装**：
  - 重写 `skill/SKILL.md` frontmatter `description`，在前 200 字符内前置中英文核心触发词（`subtitles`/`lyrics`/`双语字幕`/`特效字幕`/`歌词对齐`），补充“即使未提及 `subhue` 也使用、避免手写 raw ffmpeg/ASS”及纯剪辑/转码负向边界。
  - 将 `skill/SKILL.md` 由 ~35.6 KB 精简至 ~14.4 KB，并在顶部新增 `Task Routing` 场景分流表（`align-lyrics`、`plan`+`transcribe`、`import-sub --init`、独立 `.ass` 工具链、`resume-brief`）。
  - `install-skill --host` 支持逗号分隔多宿主批量安装（去重并保持单宿主兼容返回格式）；`install-skill --detect` 输出 `uninstalled_hosts` 与跨宿主安装提示 `hint`。
  - 扩展 `tests/unit/test_skill_docs.py` 校验 `SKILL.md` 体积上限、frontmatter 前置触发词、`references/*.md` 全部 CLI 命令有效性，并记录 `SKILL_TRIGGER_EVALS` 正反例回归清单。
- **SOFA 字典透传与权重许可区分**：
  - 支持通过 `[models] sofa_dictionary` / `SUBHUE_SOFA_DICTIONARY` 透传 `--dictionary`，并将 `sofa` 的 `commercial_ok` 标记为 `None`（区分 MIT 源码与模型权重许可）。

### Fixed
- **Skill 新鲜度检查**：
  - `doctor` 的 `_skill_status()` 改为与源码 `skill/` 逐文件比对内容漂移，新增 `content_changed` 与 `version_bumped` 字段（同版本内容变更不再误报 `all_up_to_date: true`），人类输出标注 `[content drift]`。
  - `doctor --brief` 补齐 `skill_installed`、`skill_all_up_to_date` 与 `skill_copies` 字段。

### Changed
- 按职责拆分大型模块：`export/ass_qa.py`（`ass_parse` / `ass_fonts` / `ass_lint`）、`cli/io_cmd.py`（`import_cmd` / `fx_cmd` / `ass_cmd`）、`cli/pipeline_cmd.py`（`compare_helpers` / `align_cmd` / `lyrics_cmd`）与 `postprocess/resegment.py`（`resegment_text` / `resegment_dp` / `resegment_agent`），保留对外兼容重导出。
- 在 `ROADMAP.md`、`README.md` 与 `skill/` 中补充歌唱对齐替代方案评估及 SOFA 状态、前置条件与许可说明。

## [0.1.28] - 2027-01-02

### Added
- **语言无关全局 DP 断句与多语种边界模型**：
  - `resegment --strategy auto` 升级为全局动态规划断句引擎，融合可选 88 语种 CPU ONNX 边界/标点模型（`punct-multilingual-small` 默认轻量 ~289 MB、`punct-multilingual-base` 高精度档 ~675 MB，均 Apache-2.0，`--boundary-model <dir>|--no-boundary-model`）、70 ms 能量谷值 + 有声基频重置及 SNR/BGM 自适应衰减韵律（`--use-prosody|--no-prosody`）、密度衰减的缓存镜头切点与通用成对括号保护，并支持 `--regroup` 跨 ASR 坏分块重分配；`resegment --strategy agent --prepare` 直接输出可应用的 `suggested_groups` 与 `boundary_warnings`。
  - 新增 `subhue serve [--keepalive|--no-keepalive]` 常驻 NDJSON 会话模式（复用 Python 导入与预热 worker 模型缓存），`patch --realign-stale` 同进程局部重对齐，`drop-keyterm-echoes` 一键清理热词回显，以及 `add_segment` 补丁操作与 `inspect --unmatched-emit-patch`。
- **歌词优先对齐、独立 ASS 工具链与声学 QA**：
  - 新增 `subhue align-lyrics`（歌词唯一文本源、跳过静音片头/片尾、RMS 能量收边、`--energy-report`、`--detect-adlibs`、`--cross-aligner` 双对齐器边界差异检测及 `--scan-unmatched` Silero VAD + 无热词 ASR 扫漏）。
  - 新增免 `.subwork` 的独立 ASS 工具链：`fonts check-ass [--brief] [--strict]`、`lint-ass [--audio] [--energy-qa] [--energy-report] [--fix-floats] [--verbose-fonts]`（内置 `ASS_EXTREME_SCALE` / `ASS_FLASH_DENSITY` / `ASS_FLOAT_BLOAT` / `ASS_CONCURRENCY_SPIKE` FX 预算告警，默认精简 `font_check` 摘要）、`preview-ass` 与 `render-ass`。
  - 新增 `letterbox` 黑边检测（透出至 `suggest-fx` / `preview-frame` / `preview-ass`）、`neon_flash.json` 第 13 套内置预设（`chromatic_ghost`、`auto_latin_accent`、`accent_bar`）、`doctor --brief` 与 `plan --brief`。
- **吞吐优化与 QA 体验**：
  - 加速镜头切点检测并新增跨运行缓存与 `subhue prefetch-shots` 并行预取，复用 `analysis_16k*.wav`；新增 `subhue waive` 人工豁免、`subhue stats --diagnose [--all]` 瓶颈诊断、`format-layout --cps-relief` 与 `preview-frame --sample-strategy bright`。
  - `lint` 新增 `DANGLING_PERIOD`、`CROSS_CUE_BRACKET_SPLIT`、`KEYTERMS_ECHO`、`ZERO_DURATION_WORD` 与 `--compare-ir`；`verify` 支持 `--energy-qa [--energy-report]`。

### Fixed
- **并发安全与批处理隔离**：隔离 `vocal_sep`、`preview-frame`、`mux_fonts`、`safe_zone` 临时目录，原子化音频抽取、导出与预览写入并补齐 `OUTPUT_EXISTS` 保护，为共享 JSON 状态、任务、字体与托管环境安装加锁；`batch` 默认状态文件改为按输入哈希隔离（`.subwork/batches/batch_<hash>.json`）并增加并发运行锁（`BATCH_BUSY`），`--resume` 兼容回退旧版 `.subwork/batch_report.json`。
- **断句、字体与对齐健壮性**：对 DP 辅信号（`energy_valley + pitch_reset + shot_cut`）联合封顶并衰减快剪镜头切点权重，按对数标度校准惩罚项且对无效 `--boundary-model` 直接报错；增加可变字体防护、零时长词修复。

### Changed
- 在 [docs/benchmarks.md](./docs/benchmarks.md) 补充 5 条英文评论片（~2h04m / 19,656 词）多语种全局 DP 断句消融基准；在 [ROADMAP.md](./ROADMAP.md) 跟踪云端 ASR 扩展与 `host_agent` 验收计划，并同步更新 `README.md`、`AGENT_INSTALL.md`、`docs/fonts.md`、`fonts_catalog.json`、`ROADMAP.md` 与 `skill/` 全套文档（13 套预设、新版 `burn` CRF/AAC 与参数、SBD 模型说明、模块行数与 lint 码表）。

## [0.1.27] - 2026-12-31

### Added
- **对比视图、复核历史与标点预设**：
  - `view` 新增 `--with-compare`，可将已保存的 `compare/*.json` 候选 ASR 并排叠显并标注 `diff_kind`；`transcribe --compare` 新增时间窗级 `baseline`/`candidate`/`final` 差异、专有名词变体分离与 `window_diffs_truncated` 标记。
  - `review-clips --cross-check` 支持多后端交叉复核；`review-clips --range` 在 `manifest` 历史中保留历次运行记录，并在交叉复核漏掉多数词时标记 `possible_drop`。
  - `FxPlan` 新增 `punctuation` 预设（`clean` / `preserve_commas` / `preserve_all`）与 `suggest-fx --punctuation`；非歌唱 `commentary`/`speech`/`podcast` 场景默认使用 `preserve_commas`。
  - `resegment`（`agent` 模式）的 `schema_hint` 明确 `to` 闭区间语义并附 3 组示例，`dry-run` 预览补充首尾词与 `global_word_range`；`commentary` 风格启用短分句语义合并。
  - `view` 高亮显示时序异常（`>8s` 句、`>=3s` 词、`>=2s` 句内空隙）；`verify` 的 `qa_summary` 排除 `accept_review` 豁免项（单列至 `waived_count`/`waived_by_code`/`waived_seg_ids`），与 `lint` 对齐 `tr_high_cps_count` 并附 `issue_seg_ids`。
  - 同步更新 `skill/` 文档（区分本地/离线快速路径与云端上传门控），并在 [ROADMAP.md](./ROADMAP.md) 明确 `sofa` 源码 `MIT` 与权重协议的区别及后续托管按需安装计划。

### Fixed
- **对齐边界、VAD 缓存共享与脏状态收敛**：
  - 扩展 `trim_stretched_speech_word` 至句首拉长词、`>=2s` 非语音边缘以及句内 `>=1.5s` VAD 静音空隙（并标记 `interior_gap_detected`）。
  - `_prepare_align_audio` 与 `refine-timing` 共享复用并写入 `chunks/meta/refine_cache.json` 中的 VAD 区间缓存。
  - 统一 `patch` 与局部 `align` 的对齐脏状态判定（`is_segment_alignment_dirty`），返回 `realigned`/`interpolated`/`skipped` 与 `align_status_summary`；`patch` 根据最终 IR 收敛 `dirty_segments`，避免 `set_text` 后接 `set_timing` 误报过期。
- **工作区归属、断行布局与复核编号**：
  - `Workspace.find` 通过 `-w` 打开其他目录下的 `.subwork/runs/<run>` 时正确将 `project_dir` 绑定至归属目录。
  - `layout` 在 `SENTENCE_BREAK` 中补充 ASCII 句号，避免拆分双破折号或带括号标题，并惩罚双行均衡折行中的孤立冠词/代词。
  - 连续执行 `review-clips --range` 时延续 `clip_NNN` 编号以避免覆盖冲突；`GLOSSARY_TERM_LEAK` 仅检查译文非空词条，且 `verify` 将标点开关透传至 `lint_ir`。

## [0.1.26] - 2026-12-31

### Added
- **人工放行、QA 诊断与多语言校验**：
  - `patch` 新增 `accept_review` / `clear_review` 复核豁免操作（豁免长时或 `collapsed_span` 对齐警告时输出提示）；`patch --dry-run` 预览每条修改前后对比并警告相邻重复文本。
  - 新增 `INTERNAL_WORD_GAP`、`TIMING_SQUEEZE`、`GLOSSARY_TERM_LEAK`、`SPLIT_TR_IMBALANCE` 与 `FX_ORIG_TOP_NON_SINGING` 检查规则；`align` 输出 `anomaly_seg_ids` 与重试建议并新增 `--auto-retry-anomalies`。
  - `resegment` 新增 `--merge-short`、`--from-aligned` 备份重切与 `--style commentary` 慢速口播预设（`pause_ms=700`、`max_duration_ms=7500`、`merge_short=True`）；`agent` 模式 `groups` 强制全量连续词覆盖校验，且 `--dry-run` 返回 `cues_preview`。
  - `refine-timing` 新增 `--resplit`；`translate export/import` 支持 `source_hash` 校验与 `--ignore-source-mismatch`；`export` 新增 `--plain-name` 无后缀导出选项；`review-clips` 新增 `--non-primary-script` 过滤。
  - `preview-frame` 遥测新增 `visual_lines`（逐帧源文语种/文字体系标注）、`bilingual_order` / `visual_order` 与背景亮度/低对比度指标（`bg_mean_luma`、`bg_p90_luma`、`low_contrast`）；`verify` 汇总 `qa_summary` 并回显 `bilingual_order`。
  - `transcribe --compare` 将完整候选 IR 落盘并返回规范化后的 `normalized_similarity`（统一英文缩写与数字写法）；`view --compact` 直接显示每条时长与 CPS。
- **异步任务启动诊断与文档同步**：
  - 异步子进程在 `SUBHUE_JOB_ID` 存在时于 `src/subhue/__main__.py` 率先向 `stderr` 输出启动标记，并在 job 状态记录 `python_executable`、`last_phase`、`PYTHONFAULTHANDLER` 与空日志 `error_summary`。
  - 同步更新 `skill/` 文档中的新参数、复核操作、lint 错误码与遥测字段，并在 `ROADMAP.md` 记录大模块按职责拆分计划。

### Fixed
- **默认分段与对齐边界保护**：
  - `refine-timing` 默认保护 `resegment_strategy=agent` 与 `manual_timing` 条目不再被自动重切（显式传 `--resplit` 才重切）；`resegment` 保护专有名词与数字短语，`merge_short_segments` 合并悬空英文虚词/所有格及超短 CJK 微句。
  - 对齐与 `refine-timing` 自动收紧过大的首尾词空白边界，多词拉丁回退改用词级插值；成功重对齐或手动改时间后清除卡住的 `words_dirty`，保持 `patch` 与 `lint` 状态一致。
  - `format-layout` 吸收停顿前检查长字幕阈值避免越界触发 `SPEECH_LONG_CUE`；`evaluate_keyterms` 排除检出的热词回显片段。
- **多语种字体、对比度与参数健壮性**：
  - `suggest-fx` 对混杂 `en+ja/zh`、`ja+zh` 文本实测 CJK 候选字体字形覆盖，对纯汉字 `title_card` 副标题优先使用 `translation_font`，在亮色非歌唱画面抬高 `outline_width`，检查 `title_card` 与全部字幕的重叠，并在 `--bilingual-order` 覆盖预设默认值时发出警告。
  - 柔化 `qwen3-asr` 在夹杂非主导语种片段时的缺失 `--language` 警告；`parse_time_ms` 支持显式 `ms` 后缀，`preview-frame --times` 增加格式说明与越界 `BAD_ARGS` 校验。
  - `rollback` 返回中补充影响范围说明；处理帮助或命令输出管道截断时的 `BrokenPipeError` / `OSError`；`local-asr` 环境锁定 `av<19` 以兼容 `faster-whisper`，并在 [docs/benchmarks.md](./docs/benchmarks.md) 补充说明。

## [0.1.25] - 2026-12-31

### Added
- **批量翻译、校对聚光灯与分段/烧录体验提升**：
  - 新增 `subhue translate export` / `import`（TSV/JSONL，`seg_id, start_ms, end_ms, source, translation`），支持原子批量写入、`--migrate-splits`（输出 `split_review_items` 对照清单）与可选 `--auto-split-punct`（自然分句数一致时预填并标记 `translations_dirty`）。
  - `inspect` 新增紧凑 `proofread_queue` 聚光灯，汇总 `keyterms_suspects`、`keyterms_echoes`、`glossary_variant_hits` 与 `LOW_CONFIDENCE` 片段及前后上下文；`transcribe` 新增 `detect_keyterm_echoes` 热词回显检测；`glossary.json` 支持 `variants` / `aliases` 变体匹配。
  - `align --scoped` 新增 `--stage` 与 `--allow-invalidate-downstream`（默认原地回写当前活跃未 stale 阶段）；`patch` 新增 `--rebase`（仅对无重叠非结构性操作续版）并在 `REVISION_CONFLICT` 附带 `diff_since_base`。
  - `refine-timing` 新增 `--preserve-cues` / `--no-resplit`、`--pause-ms`、`--async`、`stderr` 实时进度、`split_lineage` 映射与 `shots`/`VAD` 结果缓存。
  - `resegment` 新增全局词索引 `g`、`--dry-run` 预览（冻结时可用）、`ext.lineage` / `cross_chunk_joins` 记录与短语粘连打分惩罚；`set_text` 支持 Unicode 破折号拆词规范化、词级 diff 时间戳复用与 `dirty_segments` 报告。
  - `probe_media` 新增提取 `video_codec`、`video_bit_rate`（含格式/文件大小兜底）与 `audio_bit_rate`，`check_capabilities` 新增探测 AV1 编码器。
  - `burn` 新增分编码器质量偏移标定、`--codec auto|h264|hevc|av1`（`auto` 在 HEVC/AV1/1440p+ 下优先 HEVC + `hvc1`）、`--crf`、`--maxrate`、`--max-size-ratio`、`--rate-cap/--no-rate-cap` 自动 VBR 封顶与 `--dry-run` 码率/体积估算预警；`cleanup` 新增 `--include-previews`。

### Changed
- `lint` 翻译 `HIGH_CPS` 改按渲染清理后文本计算，并同时报告 `raw_chars`、`rendered_chars`、`raw_cps`、`rendered_cps`、`max_chars` 与 `duration_s`。
- `burn` 基准 `QUALITY_CRF` 调整为 `archival=17 / high=20 / balanced=22 / web=24`（配合编码器偏移避免硬件编码器虚胖）；MP4 不兼容音频转码 AAC 默认从 `320k` 调整为 `192k`（高码率源用 `256k`）。
- 默认导出、`burn` 与 `mux` 文件名统一附加简洁字幕组后缀（如 `ensc`/`jpsc`/`sc`/`tc`）。

## [0.1.24] - 2026-12-31

### Added
- **字幕导出与补丁易用性**：
  - `export` 在未传 `--out` 且显式传入 `--display-mode` 时，为独立字幕文件自动追加简洁字幕组后缀（如 `sc`/`tc`、`jpsc`/`jptc`/`ensc`/`entc`、`en`/`jp`），保留完整 `{video_stem}` 前缀；省略 `--display-mode` 时维持 `{video_stem}.{ext}`，面向 Plex/Jellyfin/Emby 时仍可用 `--out` 指定 ISO 语言码。
  - `patch` 支持 `--file -` 从 stdin 读取 JSON；`patches/` 回滚快照改存 `.before.json.gz`（兼容读取旧版 `.before.json`）。
  - `view --compact` 新增 `--untranslated-only`、`--limit`、`unclosed_quotes_in_context` 与 `prior_term_translations` 术语译名一致性提示；`inspect` 新增 `--emit-patch` 并透出 `keyterms_suspects`；`transcribe` 自动将 `--keyterms` 种子化写入工作区 `glossary.json`。
  - `suggest-fx`、`export`、`preview-frame`、`burn`、`mux`、`verify` 统一支持 `--bilingual-order orig_top|tr_top` 覆盖。
  - `resegment --strategy agent --prepare` 新增 `--only-long`；`qwen3-asr` 分块转写新增 `suggest_primary_language` 与 `decode_guards`（默认 `repetition_penalty = 1.08`）。
- **质量检测与夹具脚本**：
  - 新增 `ZERO_DURATION`（error）、`STRETCHED_WORD`（warning）与 `TRANSLATION_EQUALS_SOURCE`（info）检查，并校验 ASS 产物中的零时长与重复循环事件。
  - `scripts/smoke_cloud.py` 新增 `moss`（`MOSS_API_KEY`）真实云端冒烟支持，并参数化覆盖 `tests/unit/test_smoke_cloud.py`。
  - 新增多语种 TTS 测试夹具纯文本清单 `scripts/fixtures_manifest.json`、独立生成打包脚本 `scripts/gen_tts_fixtures.py` 与纯标准库拉取校验脚本 `scripts/fetch_fixtures.py`（及单元测试 `tests/unit/test_fixtures_scripts.py`），不向 Git 提交二进制音频。

### Fixed
- `proofread` 模式支持冻结后执行 `delete_segment`（不重排其余 `seg_id`），`set_text` 支持内联翻译字段。
- 修复 `_detect_script_lang` 误判：CJK 字符需占总字符（按时长加权）至少 20% 才判定为日语。
- `verify` 校验 `FX_BASELINE_DRIFT` 时忽略由 CLI 显式覆盖的 `display_mode` 与 `bilingual_order`。
- `resegment_ir` 复用 `repair_collapsed_segments` 修复 `< 120 ms` 塌缩子句；`refine_timing` 增加拉伸词 VAD 尾裁剪、将零时长裁剪标为 `collapsed_span` 并报告零时长/重复循环告警；`qwen3-asr` 分块检测重复循环并触发能量谷底重试；`resegment` 为无词时间戳的超长低标点段落补充兜底切分。
- `detect_shots` 在 `scdet` 前置 `scale=320:-2` 缩放以加速高分辨率视频 `refine-timing`；`preview-frame` 补充底部遮挡提示。

### Changed
- 在完成 `Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice` 多语种/双人夹具实测后，将 `moss`（继续保留 `explicit_only = true` 防止静默上传）与 `moss-local` 从 `experimental` 升为 `beta`；同步更新推荐文案、Skill 文档与 `docs/benchmarks.md`。
- 在 `docs/production-readiness.md` 补充 `experimental` / `beta` / `stable` 分级标准，并明确其与 `explicit_only` 自动上传边界解耦。
- 从用户与贡献者视角审阅并润色全部文档（`README.md`、`AGENT_INSTALL.md`、`ROADMAP.md`、`subhue.md`、`config.example.toml`、`docs/*`、`tests/golden/README.md` 与 `skill/*`），清理过时版本流水账与内部视角表述。

## [0.1.23] - 2026-12-31

### Added
- **专用音频转写后端 `gemini-transcribe` 与云端模型目录**：
  - 在 `registry.py` 新增 `CLOUD_MODEL_SPECS` 目录，注册 `gemini-transcribe`（默认 `gemini-transcribe-1`，强制 `VERBATIM` 模式，支持词级时间戳、≤ 15 分钟分片说话人分离与最多 1,000 个 `customVocabulary` 热词），补全 `gemini` 默认模型（`gemini-helium`）与 `model_keys`，并拒绝已弃用的 Gemini 模型。
  - 新增 `subhue models catalog [--tier cloud|local|all]`（含精简 `human` 排版 `_format_models_catalog` 与带日期的 `pricing_ref` 参考链接），并在 `subhue plan` 中透出云端 `available_models`。
- **云端优先级与可选故障切换**：
  - 新增 `policies.cloud_provider_priority`（不绕过 `explicit_only`），并统一 `decision_matrix` 与 `select_provider_from_chain` 按 `PROVIDER_SPECS` 注册顺序排序（`deepgram` 优先于 `assemblyai`）。
  - 新增默认关闭的 `policies.allow_cloud_failover`，遇 `API_KEY_INVALID` 时跳过同 `env_var` 与 `explicit_only` 候选并按白名单切换。
- **测试与维护**：
  - 新增 `resegment` 双语 `fx_plan` 限宽与缺失尺寸测试；`pypinyin` 升级至 `0.56.0`，并在 `[tool.pytest.ini_options]` 精准过滤 `pypinyin.(pinyin_dict|phrases_dict)` 的 `codecs.open()` 上游弃用警告。

### Fixed
- 统一云端鉴权失败错误码：Deepgram、AssemblyAI、MOSS 与 Gemini 的 HTTP `401`/`403`（及 Gemini 无效 Key `400`）统一映射为不可重试的 `API_KEY_INVALID`（exit `10`），附带 `fallback_options` 并接入 `allow_cloud_failover`。
- 修复 `gemini_transcribe` 中 CJK 词元与句尾标点间多余的 ASCII 空格。
- 追踪 `host_agent` 音频能力来源（`capability_source`: `cli` / `env` / `config` / `assumed`），细化 `plan` 中 `host_agent_audio_assumed` 提示与 `human` 输出，并收紧 `SKILL.md` / `providers-and-profiles.md` 中的 `chunk 0` 快败探针、子代理音频权限核查与纯图片宿主回退指引。

### Changed
- 逐一审阅并精简修正全仓文档表述、缺失的版本对比链接与不一致处，扩充 `README.md` 的「核心特色」「典型场景与差异化优势」及已实现能力说明。

## [0.1.22] - 2026-12-31

### Added
- **工作区级 `fx_plan.json` 隔离与自动解析**：
  - `suggest-fx` 未传 `--out` 时默认写入 `.subwork/runs/<run>/fx_plan.json`（归入 L3 `state_bytes`，不被 `cleanup --level scratch|media|stems` 或 `gc` 删除），避免多视频并发处理时互相覆盖。
  - `format-layout`、`lint`、`preview-frame`、`export`、`mux`、`burn`、`verify` 与 `plan`（传 `work_dir` 时）按 `显式 --fx-plan > <run_dir>/fx_plan.json > 默认 FxPlan()` 自动解析，并返回 `fx_plan` 与 `fx_plan_source`；`resume-brief` 同步返回工作区 `fx_plan` 状态与路径。
  - 新增 `subhue fx-plan accept-baseline --for <video> [--fx-plan PATH] --reason "<reason>"`，显式接受合理样式校准为新基线并记录决策审计，无需绕道保存预设。
- **状态安全保护与定向重对齐**：
  - 新增 `Workspace.backup_stage(stage, prefix)`，覆盖前自动写入 `patches/{prefix}_{ts}_{id}.before.json`（不干扰 `rev_*.json` 序列）。
  - 非 scoped `align` 检测到 `04_aligned` 与上游结构不同、已有翻译、revision 会回退或已冻结时拒绝覆盖（`ALIGN_WOULD_OVERWRITE`），显式传 `--force` 才重建并自动备份。
  - `align` 新增 `--only-stale` 与 `--seg-ids`，按子集 IR 调用任意 aligner 并只回写目标段词级时间与对齐状态（无过期段时直接跳过）。
  - 重复 `transcribe` 检测到已有 `01_raw` 时报错 `STAGE_EXISTS`；新增 `--overwrite`（自动备份并返回 `replaced_stage`）、`--run-name`（创建独立工作区）以及 `--compare <provider>`（不改写 `01_raw`，继承工作区 profile 并跳过多余 `vocal_sep`，输出 `text_similarity`、`normalized_similarity`、`raw_diff_count`、`formatting_diffs` 与内容 `diffs`）。
- **CLI 一致性与严格门控**：
  - `probe` 新增 `--for` 别名；`view` 新增 `--stage`；`lint` 新增 `--fail-on-warning`；`verify` 新增 `--require-ready`（对 `needs_review` / `draft` 也返回非零退出码）。
  - `plan` 在默认假设宿主支持音频且未显式设置 `SUBHUE_HOST_AGENT_SUPPORTS_AUDIO` 时附加 `host_agent_audio_assumed` 提示。

### Fixed
- `set_text` 文本与参数未变化时直接 no-op；新增 `_remap_words_normalized`，连字符/空格拆分合并、撇号、标点或大小写改动（如 `Souls like` → `Souls-like`）原位重映射 `Word` 时间戳而不标 `stale`。
- 修复空 `color_spans` 误报 `COLOR_SPANS_DIRTY`：`set_text`（裁剪后为空时）、`merge_segments`、`split_segment` 及 `lint_ir` 在无颜色跨度时不再置脏或告警。
- `preview-frame` 的 `safe_zone_violation` 增加抗锯齿/下伸容差 `safe_zone_tolerance_px`（按缩放至少 2px，1080p 下为 3px）。
- `resegment` 强制执行 `max_chars` 硬上限（新增 `_enforce_max_chars_groups` 后处理，优先在硬/软标点、从句开头与较长停顿处切分），并支持联动 `fx_plan.json` 像素预算推导双语 `effective_max_chars`。
- `align --resegment` 链式完成后刷新 `segment_stats`，与 `resegment.after_segments` 保持一致。
- `view --compact` 默认候选列表补上 `07_formatted`，并返回 `alignment_status` 与 `word_count`。
- `transcribe assemble`（`host_agent`）仅在真正启用 `vocal_sep` 时写入/回显 `vocal_sep_engine` 与 `vocal_sep_model`。
- `proofread` patch 后若仍有过期对齐，返回 `next` / `next_action` 引导 `align --scoped --only-stale`。

### Changed
- 同步更新 `README.md`、`skill/SKILL.md` 及 `skill/references/*.md`（明确 `<run_dir>/fx_plan.json` 可编辑豁免、核实自身工具音视频能力再决定是否传 `--no-host-audio`、以及新增防覆盖/基线/CLI 参数说明）。

## [0.1.21] - 2026-12-30

### Added
- **ASR 误听检出与交叉复核**：
  - `lint_ir` 新增 `LOW_CONFIDENCE` 告警（片段 `< 0.55` 或词级 `< 0.40`，仅对实际输出置信度的后端触发），并纳入 `_USER_REVIEW_CODES` 与 `review-clips` 高优先级排序。
  - `evaluate_keyterms` 升级为字符 + 多语种音素（复用 `phonetic.py`）双通道近似匹配，支持 `match_type: "char" | "phonetic"` 及 `1..2` 词窗分合词捕获（如 `匹诺曹` ↔ `皮诺曹`、`Soulslike` ↔ `Souls like`）。
  - `collect_review_items` 对连续英文专名枚举（≥ 3 项）与中文书名号/引号标题簇（≥ 2 项）额外产出 `proper_noun_check`（优先级 `3`）。
  - `review-clips` 新增 `--cross-check <provider>` 与 `--cross-check-model <model>`：经托管 FFmpeg 导出干净 16 kHz 单声道 WAV 后调用 `subhue` worker 重转写，并输出忽略标点/大小写的词级 `disagreements` 与 `similarity`；同时新增纯关键帧复核模态 `--modality keyframes`。
- `refine-timing` 在发生停顿切分时按时间顺序重编 `seg_0001..seg_NNNN`，并返回旧新映射 `id_map`。

### Fixed
- `set_text` 同步维护 `words`：词数不变时原位替换 `words[i].text` 并保留时间戳；词数变化时标记 `ext["words_dirty"] = True` 与 `ext["alignment_status"] = "stale"`，并在 patch summary 中显式提示。
- 双语 `HIGH_CPS` 口径修正：`bilingual` / `translated_only` 模式下 `HIGH_CPS`（`warning`）改以目标译文 `tr_cps` 为准（同时记录 `orig_cps` / `tr_cps`），`bilingual` 模式下原声语速超限降级为 `info`（`ORIG_HIGH_CPS`）。
- `verify.deliverable` 改为 `not blockers`，与 `--strict` 退出码 `0` 保持一致（无阻断的 `needs_review` 不再返回 `deliverable: false`）。
- `plan` 的 `short_video_guidance` 在 `--no-host-audio` 时自动推荐 `keyframes`；顶层 `plan.modality` 随非多模态 provider 收窄为 `"audio"`。
- `align` 显式传 `--aligner` 但未传 `--decided-by` 时默认记为 `"policy"`（不再硬编码 `"human"`）；`transcribe` 在 `vocal_sep: false` 时不再写入或回显 `vocal_sep_engine: "demucs"`。

### Changed
- 非歌唱项目（无 `singing` 段）不再将所有 `speech` 标为 `mc` 或生成全量 `mc_verify`，保留 `proper_noun_check`、`LOW_CONFIDENCE`、`HALLUCINATION` 等高信号审查项。
- `resegment` 增加句末硬标点 1 词前瞻（避免甩出孤词尾巴）与从句引导词（`_CLAUSE_STARTERS`）回退切点。
- 同步更新 `skill/SKILL.md` 与 `skill/references/*.md`（补充冻结后 `proofread` 修原文、`--cross-check`、`LOW_CONFIDENCE`、`ORIG_HIGH_CPS` 说明）。

## [0.1.20] - 2026-12-30

### Added
- `manifest.json` 单独记录 `fx_plan_baseline`（由 `suggest-fx` 写入，后续 `export` / `preview-frame` / `burn` / `mux` 不再覆盖），并在 `fx_plan.summary` 中补全 `safe_zones.bottom`、`orig_style.margin_v`、`translation_style.margin_v`、`orig_style.font_size`、`translation_style.font_size`、`fade_in_ms`、`fade_out_ms`。
- `lint_fx_plan` 新增两条非阻断 `warning`：`FX_BASELINE_DRIFT`（精确列出相对 `fx_plan_baseline` 的字段偏离与结构化 `diffs`）与 `FX_ELEVATED_MARGIN`（无基线时按分辨率检测异常抬高的 `margin_v`）；同步接入 `subhue verify --fx-plan`，使样式偏离直接进入 `review_items`。

### Changed
- 收紧 `skill/SKILL.md` 与 `skill/references/fx-and-burn.md`：明确“默认样式优先”（用户未要求时不改 `suggest-fx` 的字体、标点清理、边距、安全区、字号与淡入淡出），将 HUD 避让限定为用户明确要求或已证实的硬性遮挡，明确 `--strict` 通过不等于可自由改外观，并推荐将 `fx_plan.json` 存放在项目目录或 `.subwork/runs/<run>/`。
- 收紧 `skill/SKILL.md` 与 `skill/references/providers-and-profiles.md` 的 `--keyterms` 规则：只收高风险、易误听专名（禁止常见词，无风险时留空），限定 AI 联想与联网核实仅用于窄主题的公开内容（不确定时默认按非公开处理），且搜索词仅限公开实体名/标题。
- 更新 `skill/references/translation-and-reconcile.md` lint 码表（补充 `FX_BASELINE_DRIFT` 与 `FX_ELEVATED_MARGIN`）。

## [0.1.19] - 2026-12-30

### Added
- `subhue export` 新增 `--overwrite` 参数（并尊重 `policies.allow_overwrite`），最终交付字幕文件已存在且未传 `--overwrite` 时报错 `OUTPUT_EXISTS`。

### Changed
- 统一 `subhue export` 默认输出位置：非 `--editable` 的最终字幕导出（`ass` / `srt` / `vtt` / `all`）在未传 `--out` 时默认写入项目目录 `ws.project_dir`（与 `mux`、`burn` 一致；在视频目录运行即位于视频同目录，避免污染共享或只读源视频目录），过程与机器契约文件（`json` / `jsonl` 与 `--editable` 往返文件）仍保留在 `.subwork/runs/<run>/exports/`。
- `skill/SKILL.md` 将 `.ass` 明确为交付门控默认字幕格式，要求 Agent 不主动提 `.srt` / `.vtt`（仅在用户明确需要纯文本字幕时提供），并明确最终产物与过程文件的默认存放位置。
- 同步更新 `skill/references/translation-and-reconcile.md`（补齐 `UNBALANCED_QUOTES` 与 5 条 `FX_*` 提示码）、`README.md`（命令速查表补齐 `review-clips [--range]` 与 `resegment [--strategy auto|agent]`）与 `ROADMAP.md`（记录 `v0.1.18` 已落地项）。

## [0.1.18] - 2026-12-30

### Added
- 新增 **Agent 语义分段接口**：`subhue resegment --strategy agent --prepare / --apply <boundaries.json>`，支持单段 `split_before_words` 与跨段闭区间 `groups`（`from` / `to` 词游标），确定性切片并保留逐词时间戳与对齐元数据。
- **`split_segment` 保留逐词对齐**：`patch` 新增 `split_before_word` 与 `preserve_alignment`（默认 `true`），按「逐词边界 / 可映射词序列 → `parts` 显式起止时间 → 字符比例估算」优先级处理，仅在缺少可靠对齐数据时降级为 `coarse`。
- **`review-clips --range`**：支持 `--range START-END` 导出指定时间窗口的复核包，并在 `audio+keyframes` 模式下按 `--fps` 自动调整联系表网格（2–24 帧）。
- **短视频路由提示与性能统计**：
  - `subhue plan` 对 ≤ 60s 视频输出 `short_video_guidance`（区分 `host_agent + audio+keyframes`、`host_agent + audio` 与 `local` 策略）。
  - 新增 `subhue stats --for <video> --json`，记录并汇总各阶段执行次数、累计/平均耗时、`rtf`、相邻命令间隔、`workflow_elapsed_ms`、`revisions`/`patch_count`、`fx_plan` 摘要及 `storage` 分布；同时透传 worker 的 `worker_ms`、`model_load_ms`、`inference_ms`、`audio_extract_ms` 与 CUDA `peak_vram_mb`。
- **Linter 防呆与引号检查**：新增 `UNBALANCED_QUOTES` 与 `lint --fx-plan` 非阻断 `info` 提示（`FX_SPEECH_GLOW`、`FX_TRANSLATION_COLOR`、`FX_TRANSLATION_MIRROR`、`FX_SYSTEM_DEFAULT_FONT`、`FX_PUNCT_CLEANUP_OFF`）。
- **Provider 元数据集中化与云端 allowlist**：集中维护 Provider 注册表与 `explicit_only` / `policies.allowed_cloud_providers` 边界校验。

### Fixed
- 修复 `plan` 对 `qwen3-asr` / `funasr-nano` 短视频（≤ 60s / ≤ 25s）的分段预判，区分 `asr_chunk_count` 与 `segmentation_level`（`utterance` / `chunk`），正确标记 `requires_word_alignment`、`needs_resegment` 与 `recommended_next`。
- 修复 `transcribe` 返回的 `next` 硬编码 `align --aligner ctc` 且先冻结再对齐的问题，改为按实际 `profile.aligner`、`has_word_ts` 与片段长度动态生成 `next` 和结构化 `next_action`（`moss` / `live_concert*` / `studio_mv` 未指定时默认 `ctc`）。
- 补齐 `_impl_preview_frame` 与 `_impl_lint` 调用 `load_fx_plan` 时传入 `cfg=cfg`。
- 修复 `apply_agent_resegment` `groups` 分支在单段子切片时误用整段文本切片的问题。

### Changed
- 将 `FxPlan` 底层默认值与内置安全预设对齐：`strip_trailing_punct = true`、`replace_inner_cjk_punct = true`、`glow_fx = false`、`translation_style.color_mode = "solid"`（`fallback_color = "#FFFFFF"`）；保留 `font = "Source Han Sans CN"` 作为未安装 `starter` 字体包时的安全兜底。
- `suggest-fx` / `export` / `preview-frame` / `burn` / `mux` 将实际使用的 `fx_plan` 路径、`sha256` 及关键样式摘要记入 `manifest.json`。
- 同步更新 `skill/SKILL.md`、`skill/references/*.md` 与 `README.md`（明确禁止从零手写 `fx_plan.json`）。

## [0.1.17] - 2026-12-30

### Added
- 新增 **分级留存、工作区隔离与 `subhue gc`**：
  - 新增 `[workspace].root`（留空默认 `<project_dir>/.subwork`）与 `[retention]`（`auto_clean_scratch`、`media_ttl_days`、`stems_ttl_days`、`max_cache_gb`）配置段，支持将运行目录、任务日志与批处理报告统一隔离到项目外缓存目录。
  - `subhue cleanup` 新增 `--level scratch|media|stems|all`（默认 `scratch`）与 `--dry-run`，返回 `would_free_bytes`、`freed_bytes`、`remaining_bytes` 与 `preserved_capabilities`；`--level all` 在工作区存在运行中任务时报错 `WORKSPACE_BUSY`。
  - 新增 `subhue gc [--dry-run] [--media-ttl-days N] [--stems-ttl-days N] [--max-cache-gb G] [--include-remote]`：自动跳过活跃任务，按 TTL 回收 L0/L1/L2，超容量时按 LRU 先淘汰 L1 `media` 再淘汰 L2 `stems`，永不删除 L3（IR、`manifest.json`、`patches/`、`chunks/meta/`）。
  - `resume-brief` 与 `verify` 新增 `storage` 分层占用统计；`cleanup` / `gc` 新增 human 排版输出。
- 新增 **ASR/对齐两层决策矩阵与宿主音频能力门控**：
  - `src/subhue/core/decision_matrix.py` 在 `subhue plan` 中输出 `tier_options`、`candidate_options` 与 `aligner_options`（并在 `--human` 模式渲染 Tiers / Options / Aligners）。
  - `plan` / `transcribe` 支持 `--tier`、`--language`、`--no-host-audio`、`--decided-by`、`--decision-reason`，记录 `asr_selection` 至 `manifest.json` 的 `decisions`，并校验 `BAD_TIER` 与 `PROVIDER_TIER_MISMATCH`。
  - 新增 `policies.host_agent_supports_audio`、`SUBHUE_HOST_AGENT_SUPPORTS_AUDIO` 与 `local_asr_ready` / `local_model_cached` 预检门控；`subhue batch` manifest 透传 `tier`、`no_host_audio`、`decided_by`、`decision_reason`。

### Changed
- 将工作区 `chunks/` 拆分为 **`chunks/meta/`**（L2 可复用 JSON 缓存：`index.json`、分片缓存 JSON、`gemini_state.json`、`host_agent` 的 `plan.json` 与 `*.ingested.json`）与 **`chunks/media/`**（L1 可丢弃音视频切片与拼图 PNG），所有读取路径均保留旧版 `chunks/` 兜底兼容。
- `haas-ja` runner 透传 `onnx_provider` 与 `worker_env_vars`。
- 更新 `skill/SKILL.md`（新增 **Completion ≠ Cleanup** 硬规则与两层 Transcription Gate）、`skill/references/ir-and-patch.md`、`skill/references/providers-and-profiles.md`、`config.example.toml` 与 `README.md`。

## [0.1.16] - 2026-12-30

### Added
- 新增 **缓存与硬件感知的本地 ASR 选型**（`src/subhue/core/local_select.py`）：`select_provider_from_chain` 优先选用虚拟环境已装且权重已缓存的本地引擎，并支持按 `--language` 跳过语种不兼容候选；新增 `defaults.local_model_selection = "auto" | "minimal"`（CUDA ≥ 6 GB 显存且已缓存时自动升档 `qwen3-asr-1.7b` / `faster-whisper large-v3-turbo`）。
- 新增 **`zh_meeting_local`**（`["moss-local", "funasr", "qwen3-asr"]`）与 **`ja_speech_local`**（`["haas-ja", "kanaria", "qwen3-asr"]`）两个内置本地预设 profile。
- 新增可选本地推理配置（`[models]` 下 `device`、`compute_type`、`dtype`、`attn_implementation`、`batch_size`、`onnx_provider`、`worker_keepalive`）并透传至全部 7 个本地 ASR Provider 与 `whisper_dtw`。
- 新增 `--serve` 行级 JSONL 常驻 worker 池复用模式（`models.worker_keepalive = true` 或 `SUBHUE_WORKER_KEEPALIVE=1` 开启）。
- `subhue doctor` / `subhue env status` 新增 `cublas64_12.dll` / `cublas64_13.dll` / `cudnn64_9.dll` 快速检测与 `--probe-cuda` 实测选项；`subhue plan` 与 `transcribe` 输出 `selected_model` 与 `selection_reason`。
- 补齐 `faster-whisper` 与 `funasr` 的 `--model` 合法性校验。

### Changed
- **`qwen3-asr` 分块转写批处理**：`_task_qwen_asr_chunks` 改为按 `batch_size`（CUDA 默认 `4`、CPU 默认 `1`）批量推理，遇 OOM/异常自动清显存并回退单条，保留塌缩检测与自适应切分重试。
- `funasr` 显式传入 `device`；`kanaria`、`silero_vad`、`wespeaker` 接入统一 `_ort_providers` 辅助函数（默认保持 CPU）。

### Fixed
- 修复 `local-asr` 在 `cu13*` 环境下缺少 `cublas64_12.dll` 导致 `faster-whisper`（`ctranslate2`）无法加载 CUDA cuBLAS 的问题：`install_env` 自动补装 `nvidia-cublas-cu12`，`runner.py` / `worker.py` 自动注入 `nvidia/*/bin` 与 `torch/lib` DLL 搜索路径。
- 修复 `defaults.qwen_asr_model` 优先级高于 CLI 显式 `--model` 的问题。
- 修复 `--serve` 模式下 `_fail` 重复输出 JSON 行的问题。

## [0.1.15] - 2026-12-30

### Added
- 新增 **Silero/RMS VAD 补时回退**：`interpolate_words` 与塌缩片段修复在存在重叠语音活动区间时，改为仅在活跃区间内按字素权重分配时间，并在静音边界处跳转至下一段活跃区间。
- 新增 **WeSpeaker 跨分片声纹重连**：注册 `extract_speaker_embeddings` worker 任务与 `relink_chunk_speakers` 纯 Python 余弦质心匹配；`gemini --fill-blocked-chunks` 自动尝试回填说话人，`host_agent` 汇编阶段生成重连建议（缺环境/模型自动跳过）。
- 新增 **Whisper Cross-Attention DTW 对齐与 teacher-force 回退**：新增 `align/dtw.py` 与 `align_whisper_dtw` worker 任务，`align_with_dtw(mode="auto")` 优先使用 `faster-whisper`/`ctranslate2` 的 `encode()` + `model.model.align()`，退化或不可用时回退至锚点 DTW 与 VAD 补时插值。
- 新增可选 **ONNX 句界（SBD）模型钩子**：`resegment` 支持 `--sbd` / `--sbd-model`，仅对超长且内部无硬标点的片段在强制时长切分前触发（默认关闭、缺模型记录 `skipped_no_model`）。
- 新增单源 Provider 注册表 `src/subhue/providers/registry.py` 及 `test_skill_docs.py` 注册表/文档/worker 任务契约测试；新增 `subhue import-transcript` 支持导入结构化 JSON 转写（`segments`/`utterances`/`words`/`speakers`）直入 `01_raw`。
- 新增 `commentary` 与 `speech` profile（`podcast` 转为别名）、`review-clips`、`host_agent` token 估算与干声复用、`rounded_rose` 预设、`comment` 角色与 `style import-ass`、`plan` 可选云端 API Key 建议，以及词级导出、热词命中反馈与安全区增强。

### Changed
- `starter` 字体包纳入 `M PLUS Rounded 1c` 与静态 `Nunito`，默认预设切换为圆体，补齐 `docs/fonts.md` 全部直链下载说明。
- 收紧横向预设并提升 `original_only` 样式层级，补充 `lyric_tags` 传播、`top_track_scale` 与显式交付目标选择指引；移除未使用的 `prefer_soft_mux_hint` 配置项。
- 强化跨平台 CI 与发布自动化，同步更新 `skill/`、`AGENT_INSTALL.md`、`README.md` 与 `config.example.toml`。

### Fixed
- 收紧对齐阶段策略门控、缓存键、联合切分与后处理细节，修复 `host_agent` 代理分片编码联合类型检查及部分文件格式化问题。

## [0.1.14] - 2026-12-28

### Added
- 新增无人值守 / 非交互模式配置契约（`SUBHUE_NON_INTERACTIVE=1`、`policies.interaction_mode = "unattended"` 或 `plan --non-interactive`）：扩展 `[policies]`（`allow_keyterms_upload`、`allow_policy_local_fallback`、`allow_noncommercial_models`、`allow_incomplete_delivery`、`allow_overwrite`）、`[defaults]`（`profile_fallback`、`display_mode`、`translation_language`、`style_preset`）、`[fonts]`（`default_pack`、`install_system`）与 `[burn]`（`hdr_mode`、`output_action`），并在 `manifest.json` 的 `decisions` 与返回体 `auto_decisions` 中记录自动决策留痕。
- `subhue plan` 新增 `--check` 与 `--non-interactive`：统一预检云端上传、时长阈值（`confirm_*_over_minutes`）、`host_agent` 协议、非商用 `MMS_FA`（`CC BY-NC 4.0`）、HDR `burn.hdr_mode` 与 `auto_install_policy`，输出 `ready`、`resolved_defaults`、`gate_checks`、`blockers`（阻塞时 exit `25`、`UNATTENDED_GATE_BLOCKED`）。
- 新增 `subhue batch` 无人值守批处理队列命令：支持直接传入视频路径或 `--manifest jobs.json`，内置 `plan --check --non-interactive` 预检（`--check-only`）、单条失败隔离（`--continue-on-error` / `--fail-fast`）、原子落盘报告（`--state`，默认 `.subwork/batch_report.json`）、`--resume` 断点续跑与 `--async` 后台执行。
- 新增 `tests/unit/test_skill_docs.py`、`tests/unit/test_unattended_mode.py`、`tests/unit/test_batch.py` 回归与文档一致性漂移测试。

### Changed
- `transcribe` 在无人值守下支持 `defaults.profile_fallback`、强制执行时长阈值、`allow_policy_local_fallback = false` 阻止 `--fill-blocked-chunks`、`allow_keyterms_upload = false` 云端剥离热词；`align` 在 `allow_noncommercial_models = false` 时拒绝显式 `--aligner ctc` 并将默认 `ctc` 自动切换为 `qwen3`；`burn` / `mux` / `export` 遵循 `burn.hdr_mode`、`allow_incomplete_delivery`、`allow_overwrite` 与 `display_mode` 优先级（CLI > `fx_plan.json` > `config.toml` > 默认值）。
- 对齐 `skill/SKILL.md`、`skill/references/providers-and-profiles.md` 与内置预设文档，补充无人值守分支与 `subhue batch` 说明。

## [0.1.13] - 2026-12-28

### Changed
- 将 `starter`、`rounded`、`complete` 字体包与 `live_concert_starry.json`、`rounded_soft.json` 预设中的 `ChillRoundM` 替换为 `WenYuan Rounded SC`（文渊圆体）。
- `suggest-fx` 新增按语言感知自动选字与默认圆体候选链（`screencast` profile 默认 `sans`），支持按分辨率缩放预设字号、`original_only` 适度放大及混排字体平衡。
- `format-layout` 根据视频画幅宽高比与 `fx_plan` 动态计算每行字幕最大字数。
- 为字体包补充 `description_zh` 并汉化 `docs/fonts.md` 表格；补齐 `CHANGELOG.md` 中 `v0.1.7`–`v0.1.12` 对比链接。

### Fixed
- 修复 `refine_timing` 切分英文段落丢失空格标点、`_balanced_two_line_break` 未优先停顿断行、`apply_bilingual_match_to_plan` 未尊重 `tr_top`、`find_font` 同目录未优先纯 `Regular` 字重，以及纯对白 `review_items` 误用演唱会措辞的问题。
- `style_match` 新增英文 `"Hamburgefonstiv"` 光学采样，避免回退至 CJK 占位度量值。
- `FxPlan` 新增 `accent_bold: bool | None = None`；`build_extra_styles()` 对单字重展示体默认 `Bold=0`、对多字重字体跟随 `plan.bold`，并按 `scale_y` 缩放辅助样式描边、阴影、间距及 `CardVector` 字号。
- `_layout_metrics()` 与 `estimate_text_px()` 复用真实字体 WinMetrics / PIL `getlength()` 度量（未解析字体文件时回退启发式）；`portrait.json`、`square.json`、`live_concert_multi.json` 显式补齐 `bilingual_order`、`bold`、`translation_bold`、`text_blur` 与 `translation_style.shadow`。

## [0.1.12] - 2026-12-28

### Added
- `subhue fonts pull` 在 `--human` / `-H` 模式下新增 `stderr` 实时进度条（TTY 单行 `\r` 刷新含百分比与速度、非 TTY 简洁换行日志，保持 `stdout` 整洁）。
- `subhue fonts pull --async` 新增实时任务进度写入（`jobs.py` 增加 `update_job_progress_from_env()`，`subhue status --job <id>` 可直接查看 `progress` 与百分比）。
- 新增精选全风格预置字体包 **`complete`**（`starter` ∪ `rounded` ∪ `lyric` ∪ `variety`，共 22 款 `SIL OFL 1.1` 直链字体，约 `205 MB`，覆盖全部 11 套内置预设，不到 `all-direct` ~947 MB 的四分之一）。
- 新增 3 套与字体包 1:1 对应的内置样式预设（并登记至 `pyproject.toml` `data-files`）：
  - `rounded_soft.json`（`Zen Maru Gothic` + `ChillRoundM`，对应 `rounded`）
  - `lyric_cinema.json`（`Source Han Serif JP/CN`，对应 `lyric`）
  - `variety_pop.json`（`Source Han Sans CN` + `accent_font: "Smiley Sans"`，对应 `starter` / `variety`）

### Changed
- 默认 CLI 输出格式从 `json` 调整为 **`auto`**（交互式 TTY 终端自动启用 `human` 与字体下载进度条，管道 / 重定向 / `CI=true` 自动输出紧凑单行 `json`；支持 `--output-format auto|json|pretty|human`，Agent 调用建议显式传 `--json` 或设 `SUBHUE_FORMAT=json`）。
- 扩充 `starter` 字体包（新增 `chill-round-m` 与 `smiley-sans`，共 5 款 ~50 MB），并为 `live_concert_starry.json`（`accent_font: "ChillRoundM"`）与 `live_concert_kfx.json`（`accent_font: "Smiley Sans"`）配齐开源强调字体；`rounded` 包同步纳入 `chill-round-m`。
- 同步更新 `README.md`、`AGENT_INSTALL.md`、`docs/fonts.md`、`skill/SKILL.md` 与 `skill/references/fx-and-burn.md`（修正 `README.md` 过期预设表格、补充 Agent 字体下载与 `--json` 协议约定）。

## [0.1.11] - 2026-12-27

### Added
- 新增 `subhue plan` 命令：在执行前输出最终路由、`provider_tier`（`stable` / `beta` / `experimental`）、跳过原因、上传接收方（`data_policy`）、许可提醒（如 `MMS_FA` 的 `CC BY-NC 4.0`）、媒体摘要与建议时长阈值（标记 `advisory_only: true`）。
- 新增 `subhue verify` 命令：区分 `delivery_status`（`ready` / `needs_review` / `draft` / `blocked`），回读校验 MP4/MKV 轨道与时长、SRT/VTT 数据包数量、ASS Dialogue 事件数，支持 `--strict`。
- 新增 `subhue relink -w <work_dir> --video <new_path>` 命令：校验内容指纹（`FINGERPRINT_MISMATCH`，支持 `--force`）后安全重定位工作区原片路径。
- `import-sub` 新增 `--init`、`--language`、`--kind`（无 ASR/云端凭据直接从外部字幕初始化 `05_timed`），以及 `--dry-run` 差异预览、`--base-revision` 校验与 `--allow-conflicts`；`export --editable` 写入 `; Subhue-*` 注释元数据与 `.subhue.meta.json` sidecar，并实现三方并发合并保护（保留外部未触碰段落的 Agent 修改）。
- `wait` 新增 `--check`（失败/超时时透传非零退出码），并在默认查询响应中补充 `job_ok` / `job_status` / `job_exit_code`。
- `export` / `burn` / `mux` 新增 `--allow-incomplete`；`burn` / `mux` 新增 `--overwrite` 显式覆盖授权；`transcribe` 返回体透出与 `plan` 一致的 `data_policy`。
- `inspect` 补充 `timecode`、前后句 `context`、`needs_user_review`、`suggested_action`、`user_review_count` 与 `coverage`；`resume-brief` 补充 `stale_stages`、`missing_inputs` 与 `can_retry_safely`。
- 新增 [docs/production-readiness.md](./docs/production-readiness.md) 评估报告及复测记录；`scripts/smoke_repro.py` 新增 WebVTT 多块分隔与 `translated_only` 覆盖率冒烟检查。

### Fixed
- **01（纯译文完整性）**：`lint` 在 `translated_only` 模式下将缺译（全缺、部分缺、仅有其他语言）判为 `error`，`export` / `burn` / `mux` 默认阻止并抛 `INCOMPLETE_TRANSLATION`（排除 `sound_event` / `music` / `exclude_from_delivery` 段）；`preview-frame` 新增 `expected_present` 与 `telemetry_summary`，漏显时 `telemetry_ok=false`。
- **02（输出路径与覆盖保护）**：试烧（`--range`）与正式烧录默认路径分离，临时文件采用唯一后缀避免并发冲突，默认拒绝覆盖已有成品（`OUTPUT_EXISTS`）。
- **03（路由与离线策略）**：`--offline` 或 `allow_cloud_upload=false` 无可用本地后端时直接抛 `NO_ELIGIBLE_PROVIDER`（exit `25`），不再回退至云端；未知 profile 名抛 `UNKNOWN_PROFILE`；将 `podcast` 默认 `provider_chain` 对齐 README 移除 `deepgram`；在 `config.example.toml` 标注 `confirm_*` 暂为元数据默认值。
- **04（WebVTT 块间空行）**：修复 `render_vtt` 缺少 `\n\n` 分隔符导致多条字幕被回读为单包的问题；`translated_only` 下 SRT/VTT 不再泄露其他语言译文。
- **05（异步等待语义）**：通过 `wait --check` 明确区分“等待查询成功”与“后台任务成功”。
- **06（MKV 封装字幕轨保留）**：`mux` 使用 `-c copy` 原样保留已有字幕轨与语言标签，仅对新增轨道指定 `-c:s:<idx> ass` 与元数据，并分别报告 `existing_subtitle_streams`、`added_subtitle_streams`、`subtitle_streams` 与 `tracks`。
- **07（恢复提示参数）**：修正 `resume-brief`、`view`、`reconcile`、`refine-timing` 与 `_STAGE_RERUN_HINTS` 中失效的 `patch --mode` 写法，统一为 `patch --file <patch.json>`。
- 修复 Windows 下 `read_json` 在轮询后台任务状态时撞上子进程 `os.replace` 触发 `PermissionError` 的并发竞态，补齐与 `write_json_atomic` 对称的重试退避。

### Changed
- 同步更新 `README.md` 与 `skill/`（`SKILL.md`、`references/fx-and-burn.md`、`references/providers-and-profiles.md`），覆盖新命令与交付安全门禁。

## [0.1.10] - 2026-12-27

### Added
- 新增独立强制对齐后端 `--aligner cohere`（复用 `CohereLabs/cohere-transcribe-2.0`，Apache-2.0，10 ms 精度，透出 `unaligned_words` 与 `alignment_errors`）与可选歌声专用对齐后端 `--aligner sofa`（MIT，内置纯 Python TextGrid / HTK 解析）。
- 新增重叠语音说话人分离后端 `--diarize-model nemotron-3-diarization`（Sortformer，最多 8 人，统计 `overlapping_turns` 并内置 `smooth_turns()` 平滑去抖）。
- 新增本地端到端转写 + 分人后端 `--provider moss-local`（`OpenMOSS-Team/MOSS-Transcribe-Diarize` 0.9B，Apache-2.0，免 `trust_remote_code` 自动兼容原权重键名与 `GenerationConfig`）。
- 新增多语种轻量 ASR 后端 `--provider funasr-nano`（`FunAudioLLM/Fun-ASR-Nano-2512-hf` 0.8B，Apache-2.0，25 s `energy_valley` 分块 + `repetition_penalty=1.05`）。
- 新增纯日语 ONNX ASR 后端 `--provider kanaria`（`Parakeet-Inc/kanaria` ~275 MB INT8 ONNX，零新依赖，40 ms 逐字时间戳）与 `--provider haas-ja`（`third-intelligence/Haas-ja-v1.5-ONNX` 733 MB INT8，零 NeMo，支持 `verbatim`/`intended` 与 `--word` 热词）。
- `MODEL_REGISTRY` 新增 `faster-whisper-large-v3-turbo`；`audio-separator` 新增 `bs-roformer` / `mel-band-roformer` / `melband-roformer-bleedless` / `mdx` 模型别名。
- `README.md`、`ROADMAP.md`、`skill/references/providers-and-profiles.md` 与 `align/ctc.py` 显式补充 `MMS_FA` 默认权重 `CC-BY-NC 4.0`（非商用）协议提示与可商用替代方案。
- 暴露翻译进度计数并新增流程串联开关（`02f9edd`，含 Skill 文档更新）。

### Changed
- `qwen3` 与 `cohere` 强制对齐在有时序段落上的默认 `max_window_ms` 收紧至 `15 s` 与 `30 s`（`reference` 占位歌词保留 `120 s`）；160 s 多人日语访谈上 `qwen3` 精对齐由 `10/72` 提升至 `64/72` 且更快。
- `faster-whisper` 默认启用 `condition_on_previous_text=False` 以抑制 BGM / 静音复读幻觉。
- `haas-ja` 默认 `--chunk-seconds 180` 避免 30 s 分块边界吞掉开场首句；端到端 `haas-ja → resegment → align --aligner cohere` 在 160 s 多人日语访谈上总耗时 `23.87 s`（`53/53` 精对齐、`0` 未对齐词）。
- `skill/SKILL.md`、`docs/benchmarks.md` 与 `ROADMAP.md` 同步更新最新模型选型路由与 RTX 3060 Ti 真片基准数据。

### Fixed
- 修复 stale guard、`seg_id` 复用与颜色索引等代码审查问题（`423d873`）。

## [0.1.9] - 2026-12-26

### Added
- 新增策展字体目录与 `subhue fonts` 命令组（`list` / `status` / `pull` / `install-system` / `remove`）：
  - 单一元数据清单 `src/subhue/data/fonts_catalog.json`（通过 `package-data` 随包分发，**不含任何字体二进制**）与 [docs/fonts.md](./docs/fonts.md)，收录 **87 款**中日英推荐字幕字体（**68 款**开源直链 `direct` + **19 款**免费商用官方指引 `manual`）。
  - 支持 `starter` / `rounded` / `lyric` / `variety` / `all-direct` 分包按需拉取，默认存放在 `~/.local/share/subhue/fonts/<id>/`（并纳入 `font_search_dirs()`）；支持 `--dest project`、`--mirror`、`--async`、`--dry-run`。
  - 新增 `py7zr` 依赖与安全 `.7z` / `.zip` 解压（路径穿越拦截、体积上限、`include_patterns` 子集过滤与许可证文件保留）。
  - 新增 `--install-system`（免管理员权限，仅安装到当前用户系统字体目录：Windows `HKCU` 注册 + `WM_FONTCHANGE`、macOS `~/Library/Fonts/subhue/`、Linux `~/.local/share/fonts/subhue/` + `fc-cache`），带同名冲突保护与 `manifest.json` 归属追踪。
  - 新增 `--force` 强制更新已安装字体（同步更新已安装的系统副本并清理旧文件）与动态 GitHub Release 最新版解析（REST API + `GITHUB_TOKEN`/`GH_TOKEN` + `HEAD /releases/latest` `302` 重定向兜底 + 固定 URL 回退）。
  - `lint` 报 `MISSING_FONT` 时自动附带推荐字体清单 `hint`。
- 新增全局输出格式选项 `--output-format json|pretty|human` 与快捷开关 `--json`、`--pretty`、`--human` / `-H`（支持 `SUBHUE_FORMAT` 与 `[cli].format` 配置）。
- 新增 `anime` 内置 Profile 与 `skill/templates/styles/anime.json` 预设，支持 `tr_top` 双语顺序、`singing_layout` 上下分轨、`lyric_color` / `lyric_outline_color` / `lyric_font_size` / `lyric_outline_width` / `lyric_shadow` 与渲染期标点清理。
- 新增 `colored_outline_mode`（`fixed` / `tint` / `match`）Oklab 同色系描边与 `subhue sample-region` 精确画面取色命令。
- 支持将 `--keyterms` 热词列表透传至多后端 ASR，并补充热词提取规范。
- 支持双语 `call` 徽章译文与顶轨并发自动避让堆叠。

### Changed
- `README.md`、`AGENT_INSTALL.md`、`skill/SKILL.md` 与 `skill/references/fx-and-burn.md` 显著补充推荐字体说明、Agent Font install gate（下载前先 `fonts status` + `--dry-run`，询问字体包与是否 `--install-system`），并在 `AGENT_INSTALL.md` 验收清单中加入 `subhue fonts status`（扩为 7 项）。
- 强化口播段落 FX 防护与 `anime` / 非演唱场景审美默认规则，补充独立安装 CLI 的前置指引与升级流程。
- `install-skill --detect` 默认输出精简结果，并在 `update-skill` 中报告 `version_bumped`。

### Fixed
- 修复独立 CLI 退出码处理、`proofread` 对 `04_aligned` 的读写与语音场景 `suggest-fx` 采样行为。
- 修复 `align --section` 与 `--scoped` 优先使用新鲜 `04_aligned` 的问题。

## [0.1.8] - 2026-12-26

### Added
- `subhue --version` / `-V` 返回结构化 JSON（`ok`、`version`、`schema_version`）。
- `subhue install-skill --detect` 新增 `--short`（省略全量 `candidates` 数组，仅返回 `default_dest`、`detected` 与 `candidate_count`）。
- `subhue install-skill` 与 `subhue update-skill` 新增 `--host <HOST_ID>`，支持直接按宿主 ID（如 `workbuddy`、`claude`、`agents`）安装或更新，无需手动拼接路径；与 `--dest` 互斥，非法 ID 返回 `UNKNOWN_SKILL_HOST` 与合法列表。
- `subhue doctor` 新增顶层 `version` 与 `skill` 字段（含 `installed`、`cli_version`、`default_dest`、`copies` 与 `all_up_to_date`）。

### Changed
- `AGENT_INSTALL.md` 与 `README.md` 同步更新 `--detect --short` / `--host` 用法，补充 PowerShell 宽 JSON 折行提示、宿主不支持回合内续跑时的安装回退策略、`env status` / `models status` 已就绪跳过 §4、以及 `--async` 不可用时退回前台运行说明。

### Fixed
- 新增 `JsonTyperGroup`（兼容 `typer 0.12–0.29+`，零新增依赖），Click/Typer 参数解析错误统一输出 `{"ok": false, "error": {"code": "CLI_USAGE_ERROR", ...}}`（exit `2`），不再打印 Rich 面板。

## [0.1.7] - 2026-12-26

### Added
- 新增本地离线多语种语音 ASR 后端 `cohere-asr`（别名 `cohere`、`cohere-transcribe`，复用 `local-asr` 环境，免 HF Token）：
  - `MODEL_REGISTRY` 新增 `cohere-transcribe-2.0`（2B，`4.32 GB`，默认）与 `cohere-transcribe-2.0-nano`（450M，`0.93 GB`），`ENV_GROUPS["local-asr"]` 补充 `transformers>=5.27.0` 与 `soundfile`。
  - 支持 14 语种（不含俄语 `ru`）与 `--language` 省略时的自动语种检测，返回原生 10 ms 词级时间戳，并接入现有 `diarize_provider_output()`。
  - 新增 `group_cohere_words_into_segments()`（按停顿间隙、标点与长度上限切段，触发长度上限时回溯至最大停顿处）与 `restore_words_from_full_text()`（无损回填 `align_word_timestamps` 遗漏的罕见汉字与标点）。
  - `podcast`（`qwen3-asr → faster-whisper → cohere-asr → deepgram`）与 `variety_drama`（`gemini → host_agent → qwen3-asr → cohere-asr`）内置 Profile 将 `cohere-asr` 纳入可选回退链；Live 混音仍保留 `qwen3-asr` / `moss` + Demucs + `MMS_FA` CTC 默认链路。
- 新增 `subhue update-skill` 别名与 `subhue install-skill --update [--dry-run]`：自动合并探测目录与 `~/.local/share/subhue/installed_skills.json` 记录更新已安装副本，并通过 `.subhue-skill-manifest.json` 仅清理新版已移除的旧文件（保留用户自定义文件）。
- `subhue install-skill --detect` 补充主流 Agent 全局与项目级候选目录（含 WorkBuddy、CodeBuddy、Qoder、Trae、Qwen Code、Gemini CLI、GitHub Copilot、OpenCode、Windsurf、Cline、Roo Code、Kilo Code、Kiro、Continue、Factory Droid、OpenClaw），并避免仅含 `.github/workflows` 的仓库误报 `github_project`。
- 新增 `subhue resegment` 句级重切分命令（`src/subhue/postprocess/resegment.py`）：基于词级时间戳、句末标点、停顿与时长/字符上限切分语音段落并保留原文切片（无词级时间戳时支持文本标点回退切分）。
- 新增 `subhue unfreeze` 命令与 `refine-timing --freeze/--no-freeze`，解锁冻结后的结构编辑；`format-layout` 新增 `--orig-max-units` / `--tr-max-units`；`lint` 新增 `--max-cps-speech` / `--max-cps-singing`；`reconcile` 新增 `--ref-kind auto|speech|singing`。
- `patch.py` 新增 `set_kind` 与 `set_layout`（支持微调 `orig_breaks` / `tr_breaks`）操作，`set_text` 正式支持 `kind` 字段。

### Changed
- `README.md` 辅助 AI Agent 安装改为无需克隆仓库的在线安装方式（直接读取 GitHub `master` 的 `AGENT_INSTALL.md`）。
- 默认模板字体（`landscape`、`portrait`、`square`、`live_concert_multi`）、`FxPlan.font` 与 `lint` 默认字体统一为 `Source Han Sans CN`。
- `lint` 默认语音 CPS 阈值按语言/脚本自动区分（CJK `10.0`、拉丁/英文 `20.0`）。
- `doctor` 为已安装托管环境增加轻量可启动性探针（`probe.exec_ok`），并同时扫描项目与系统字体目录汇报 `fonts.resolved_defaults`（含 `path`、`source`、`has_music_note`）与 `fonts.music_note_ready`。
- `AGENT_INSTALL.md` 更新字体判断指引、宿主目录提示与 `update-skill` 同步说明；`transcribe`、`align`、`host_agent`、`resume-brief` 的 `next` 提示写明须在 `refine-timing` 前完成结构编辑。

### Fixed
- 修复 `_resolve_hf_model_path()` 在 `HF_HOME` 环境变量下未检查 `HF_HOME/hub/` 子目录的问题。
- 修复 `runner.py` 报 `WORKER_FAILED` 时丢弃 `stdout` 与退出上下文的问题；`worker.py` 启用 `faulthandler` 并兜底顶层导入与 `BaseException`；`jobs.py` 修复先 `Popen` 后写 `job_*.json` 的竞态并在 `crashed` 时附带 `log_tail`。
- 修复 `PatchOperation` / `PatchRequest` 使用 `extra="allow"` 静默吞掉未知字段的问题（改为 `extra="forbid"`），并为 `PATCH_OP_FORBIDDEN`、`STRUCTURE_FROZEN`、`NO_PATCHES` 补齐 `hint`、`options` 与 `allowed_ops`。
- 修复 `reconcile` 默认硬编码 `singing` 导致口播段落被误标的问题（`auto` 下优先继承源段 `kind` 或按 profile 推断）。
- 修复 `view --compact` 漏掉 `04_aligned`、`view --window` 缺少索引切片 help 说明，以及 `Workspace._refresh_stale_locked()` 跳过缺失中间阶段时误清 `stale=true` 的问题。
- 修复 `format-layout` 断行后出现 `\N` 前导空格与孤词尾行的问题。
- 修复 `Qwen3ForcedAligner` 融合/去连字符 token（如 `hardestthe`、`mindblowing`、`sixyearold`）未拆回原文词边界的问题，并在单段对齐与 `refine_timing()` 中无条件钳制词尾到下一词起点与段尾。

## [0.1.6] - 2026-12-26

### Added
- 新增本地离线说话人分离支持（复用 `local-asr` 环境，免 HF Token）：
  - `MODEL_REGISTRY` 新增 `funasr-campplus`（~28 MB，中文轻量默认）与 `wespeaker-resnet293`（`Wespeaker/wespeaker-voxceleb-resnet293-LM` ONNX，~109 MB，`CC-BY-4.0`，通过 `allow_patterns` 仅下载 `config.yaml` 与 `.onnx`）。
  - `local-asr` 环境组补充 `onnxruntime`；新增 `diarize_campplus` / `diarize_speakers` Worker 与独立命令 `subhue diarize`。
  - `subhue transcribe` 与 `subhue diarize` 新增 `--diarize/--no-diarize`、`--diarize-model campplus|wespeaker-resnet293`、`--cluster-method ward|spectral|kmeans|agglomerative`、`--num-speakers` 与 `--auto-color`（内置 8 色高对比度默认调色板，不覆盖 `palette.json` 与已有自定义颜色）。
  - `Ward` 默认聚类新增基于段落质心余弦轮廓系数（Silhouette Score）的自动说话人数量估计，避免重叠子窗膨胀与单一说话人误切。
- 新增 `libass` 原生卡拉 OK 与双语排版特效：
  - 基于 `OS/2` 与 `hhea` WinMetrics 的字素定位，兼容 `libass` 排版。
  - 新增 `karaoke_style`（`kf` / `swap` / `pop`）、`char_transition`（`none` / `fade` / `wipe` / 对焦模糊）、连续同轨字幕淡入淡出抑制、双语整行 Oklab 渐变宽对齐、确定性分层闪烁粒子、矢量形状（`sparkle4` / `bezier_star4` / `diamond` / `note8` / `snowflake`）与 `hook_split_tone`。
  - 新增第 7 套内置预设 `skill/templates/styles/live_concert_kfx.json`，并补齐打包清单 `[tool.setuptools.data-files]`。
  - 新增基于 `fontTools` 的双语字面框等重匹配（`export/style_match.py`）与 `suggest-fx --match-bilingual`。
- 新增可复现合成冒烟脚本 `scripts/smoke_repro.py`（已接入 CI）与云端冒烟脚本 `scripts/smoke_cloud.py`。
- CI（`.github/workflows/ci.yml`）新增 `windows-latest` 矩阵、固定版本 Windows FFmpeg 缓存与 `smoke_repro.py --with-ffmpeg`；Release（`.github/workflows/release.yml`）同步补齐 `ruff format --check .` 与 `smoke_repro.py --with-ffmpeg`。
- 说话人分离统一优先使用未分离/中置 16 kHz 音轨（`resolve_diarize_audio()`），避免 Demucs 干声削弱声纹区分度；`funasr` 原生路径针对 `< 20` 段默认坍缩增加回退重聚类。

### Changed
- 默认 Gemini 模型更新为 `gemini-helium`。
- Qwen3 与 CTC 在同一个进程内依次对齐多个窗口，共享已加载的模型和音频。
- 关键帧拼图通过一次 FFmpeg 调用提取多个采样点。
- `live_concert_amber.json` / `live_concert_starry.json` 等演唱预设应用 `bezier_star4` 与 `note8` 矢量图形。
- `README.md`、`AGENT_INSTALL.md`、`ROADMAP.md`、`docs/benchmarks.md` 与 `skill/references/` 补充隐私说明、安装顺序调整、7 套内置预设与 `style list|save` 命令速查、ASS 参考项目鸣谢、真实语音回归及本地说话人分离验证矩阵与已知边界（4 人日语访谈实测：`wespeaker-resnet293` 在 `aoi(30s) ↔ ayana(135s)` 上的余弦相似度从 `campplus` 的 `0.445` 降至 `0.022`，自动人数估出 6 人而非坍缩为 1 人，并完成 `00:00–00:35` 四色字幕 `h264_nvenc` 试烧验收）。

### Fixed
- 修复 `pyproject.toml` `[tool.setuptools.data-files]` 遗漏 `live_concert_kfx.json` 的打包问题。
- 清空 `live_concert_starry.json` 中默认商业字体 `accent_font`。
- `src/subhue/__init__.py` 改为动态读取 `__version__` 并补齐 `pyproject.toml` 包元数据。
- 所有媒体分片均遵守配置的时长上限，包括最后一个分片。
- 工作区刷新阶段状态时，在同一把锁内读取和回写清单，避免覆盖并发更新。
- `host_agent` 根据准备时的媒体输入和分片范围复用草稿，避免把过期草稿合并到新的时间轴。
- Gemini 代理媒体和模型响应按各自的输入配置缓存，编码失败时不会发布部分产物。

## [0.1.5] - 2026-12-24

### Added
- 支持三层自定义主题预设发现（`./.subhue/styles/` > `~/.config/subhue/styles/` > 内置 `skill/templates/styles/`），新增 `subhue style list`、`subhue style save --name <name> --from <fx_plan.json> --scope project|global`（自动剥离 `title_card`、`calls`、`segment_roles` 等单视频字段）与 `suggest-fx --preset <name>`。
- `analyze_palette()` 新增 `cyan_ratio`、`crimson_ratio` 与量化主色 `dominant_colors`，便于针对视频氛围定制主题。
- `suggest-fx` 新增 `_karaoke_recommendation()`，在词级时间戳缺失/不健康（> 25%）或快节奏英日混唱场景下默认自动建议 `karaoke: false`。

### Fixed
- 修复 `align_with_qwen` / `align_with_ctc` 仅在 `provider == "reference"` 时替换粗略段边界的问题，扩大至 `reference` / `host_agent` / `gemini` / `moss`，避免多模态粗稿字幕提前出现或句尾被 VAD 钳制压扁；`ctc` 同步补齐相邻重叠中点切分。
- `align --aligner auto` 在 `provider == "reference"` 且原本解析为 `ctc` 时自动路由至 `qwen3`（前置 `qwen3-asr` 锚定分块），并将 `qwen3` 锚定分块 padding 从 `1000 ms` 提升至 `3000 ms`，避免跨块截断长音与辅音闭塞尾音。
- 修复 `Workspace.refresh_stale()` 未传递 `upstream_stale` 导致下游 `07_formatted` 未联动标脏的问题；`view`（`--with-ref` / `--compact`）与 `patch` 通过 `_pick_fresh_stage()` 跳过过期阶段并回退至新鲜上游快照。
- 修复 `import-sub` 在 `07_formatted` 上导入时误写回 `07_formatted`（会被后续 `format-layout` 覆盖）的问题，现改写回 `06_translated`；新建拆分段（如 `seg_0002b`）自动继承父段/前驱段的 `kind`、`language`、`speaker_ids`、`track`、`chapter_id`。
- `format-layout` 两行字幕优先复用 `_balanced_two_line_break()` 避免在英文词组或双字词中间硬折行。

### Changed
- 横屏默认单行阈值 `LINE_LIMITS["landscape"]` 从 `18.0` 提升至 `24.0`（口播放宽上限 `SPEECH_MAX_UNITS["landscape"]` 从 `26.0` 提升至 `30.0`）。
- 更新 `skill/SKILL.md`、`skill/references/fx-and-burn.md` 与 `skill/references/providers-and-profiles.md`，补充无衬线字体优先、自定义主题复用、卡拉 OK 启用策略、人声干声 QA 与黑边安全区核查规范。

## [0.1.4] - 2026-12-24

### Added
- 交付与体检命令（`suggest-fx`、`lint`、`export`、`preview-frame`、`burn`、`mux`）统一支持可选 `--display-mode bilingual|original_only|translated_only` 临时覆盖 `fx_plan.json`。
- 在 `skill/SKILL.md` 与 `skill/references/translation-and-reconcile.md` 补充自然语言字幕模式判定规则（区分同源语种/纯目标语种/双语及模糊请求的门禁确认）。

### Fixed
- 修复 `translated_only` 模式下 `ass_renderer` 将译文样式强制改为 `Orig` 导致错用 `plan.font` 而非 `plan.translation_font` 的问题。
- 统一 `translated_only` 缺译文行为：`srt_vtt` 与 `ass_renderer` 均跳过不输出，不再静默回退原文。
- `lint --fx-plan` / `lint --display-mode` 在 `original_only` 模式下跳过 `MISSING_TRANSLATION` 告警。

## [0.1.3] - 2026-12-24

### Added
- 新增 `.env.example` 密钥配置模板；增强 `parse_dotenv` 支持 `export ` 前缀与未加引号的行尾 `#` 注释；`get_secret` 增加全局用户 `.env`（`global_config_path().with_name(".env")`）回退。
- 零依赖阿拉伯语（`ar`）简易辅音/元音罗马化转写，自动剥离变音符（tashkeel），补齐 `reconcile` 与 `MMS_FA` CTC 脚本覆盖。

### Fixed
- 修复 `skill/templates/styles/portrait.json` 中 `safe_zones.bottom`（`520`）与 `orig_style.margin_v`（`520`）双重相加导致竖屏字幕顶到画面中央的问题，调整为 `margin_v: 40`、`font_size: 68`、`glow_fx: false`（双语译文 `margin_v: 0`）。
- 增强 `media/safe_zone.py` 持久水平接缝检测：可精准识别随画面变色的模糊海报/信箱带及静态大字覆盖区（真实 `1080×1920` 竖屏短视频实测 `bottom_band_ratio: 0.2746`、`recommended_safe_zones.bottom: 555`）。
- 修复 `detect_speech_intervals_silero` 仅匹配 `*silero*.onnx` 导致无法发现 HF 缓存 `models--onnx-community--silero-vad/snapshots/*/onnx/model.onnx` 的 bug；已在本机合成语音上真机复测通过（确认命中真实 Silero ONNX，未回退 RMS）。

### Changed
- 同步 `skill/references/` 中的 `\2c` 6 位格式、HLG 保留与多语种转写说明；更新 `ROADMAP.md` 验证状态。

## [0.1.2] - 2026-12-24

### Added
- 零依赖韩语 Hangul（Revised Romanization）与常见西里尔字母（俄/乌字母）罗马化转写，配合重音拉丁 NFKD 折叠，扩展 `reconcile` 与 `MMS_FA` CTC 多语种支持。
- CI（`.github/workflows/ci.yml`）新增 `ruff format --check .` 格式门禁，并统一格式化全仓代码。
- 新增 16 条回归单元测试（`tests/unit/test_review_fixes.py`），当前测试集共 `188` 条。

### Fixed
- **安全边界**：`remove_env` 增加 `ENV_GROUPS` 白名单与 `env_root` 目录校验；`job_path` 校验 `job_id` 格式防路径穿越；`cancel_job` 增加 `workspace` 边界校验与 `taskkill` 超时；`load_style_preset` 增加预设名与目录校验；`sanitize.redact_text` 补齐 `Authorization: Token`、裸 `authorization` 与 JSON `"api_key"` 脱敏；Gemini 请求与远程文件清理改用 `x-goog-api-key` 请求头。
- **渲染与导出**：修复 `clip` 渐变模式被内部 `{\c&HFFFFFF&}` 覆盖失效；`\2c` 修正为 6 位 `&HBBGGRR&`；顶部轨道 `track > 0` 改为区间重叠 lane 复用；`YCbCr Matrix` 动态适配源色彩空间；`escape_ass_text` 防止 `\N`/`\n`/`\h` 生效并消毒头部字段；`Bold` 修正为 `-1`/`0`；修复 `srgb_to_linear` 将通道值 `1` 误判为满亮度 `1.0`；`mux` 子集化字体纳入 `title_card`、`calls` 与转义字符，修复 `TTCollection` 关闭与 `.otf`/`.ttf` 后缀；加固 `importer` 与 `srt_vtt` 转义及边界校验。
- **媒体与烧录**：修复纯音频 + `--range` 时 `-ss` 与元数据映射指向封面图而非音频源；`preserve_hdr` 探测 `hevc_*` 可用性并保留 HLG（`arib-std-b67`）；BT.2020 SDR 不再误判为 HDR；`-filters`/`-encoders` 改为精确解析（兼容 FFmpeg 9.x 2~3 位 flags）；每次烧录使用独立暂存目录避免并发冲突；`vocal_sep` 增加 `.meta.json` 缓存一致性校验与失败清理；`encode_proxy_chunk_capped` 与 `encode_audio_chunk_capped` 统一同步 `audio_stream_index`、`offset_ms` 与 `center`。
- **对齐、后处理与 Schema**：修复 `strip_punctuation` 标准库 `re` 报错；`normalize_backend_words` 显式区分毫秒与秒；`qwen3` 与 `ctc` 按 `track` 分组执行重叠切分、塌缩修复、间隙桥接与裁尾，并将 `transcribe_qwen_asr_chunks` 外提复用；修复 `lock_singing` 死条件、统一 `_clamp_words`、复用 `mark_overlapping_tracks`；修复 `shift_timeline` 词上界钳制；完善 `layout` 禁则、韩文宽度与 `max_units_override` 校验；`merge_segments` 去重，`structure_frozen` 拦截 `adopt_proposal`，`set_text` 自动裁剪超界 `color_spans`，`fx_plan` 补齐颜色与时间校验。
- **Providers、Core 与 CLI**：拆分 `DeepgramProvider`/`AssemblyAIProvider`/`MossProvider` 修正 `moss.capabilities["has_word_timestamps"]` 为 `False`；`torch_index_for` 支持 `cu124`/`cu126`/`cu130`；`gemini_prompts` 支持 `HH:MM:SS` 与空 `STOP`；`gemini` 完善 `cache_key`、`thought` 过滤、流式上传、失败清理与网络重试；`host_agent` 重跑 `prepare` 保留已 ingest 分片路径；修复能量谷底边界除数与 Silero VAD ORT `np.ndarray` 输入类型；`refresh_stale` 仅在变更时写盘；`patch` 锁内读取应用；`transcribe --async` 补传 `--vocal-sep`；`refine-timing` 依次复用干声/中置 WAV；参考歌词读取统一为 `utf-8-sig`。

### Changed / Performance
- 抽离共享字体检查 helper 至 `cli/common.py`，解除 `edit_cmd.py` 对 `io_cmd.py` 私有函数的反向导入。
- `media/chunker.py` 的 WAV 读取与 VAD 改为流式 `array("h")` 分块处理，避免长音频 OOM。
- `align/helpers.py` 的间隙桥接与尾声裁尾改为 `wf.setpos` 局部流式读取。
- `export/fx_suggest.py` 对 `<= 180s` 视频合并为单次 `ffmpeg` `fps` 采样；`cli/io_preview.py` 改为单次 `ffmpeg` `split=2` 同时输出底图与字幕帧；`align/ctc_decode.py` 回溯线性化为 `O(frames)`；`core/workers/asr.py` `_rms_frames` 优先 NumPy 向量化。
- `providers/cloud_asr.py` 复用 `prepare_analysis_audio`；`audio-separator` 临时目录改为带随机后缀防并发冲突。

## [0.1.1] - 2026-12-24

### Added
- `subhue install-skill --detect` 支持只读探测本机已有宿主 Skill 目录并提供交互式安装引导。

### Changed
- 重写精简 `README.md`，补充快速上手与命令速查结构。
- 拆分 `host_agent_schema` 与对齐辅助模块，提升可读性与维护性。

## [0.1.0] - 2026-12-24

### Added
- 首个正式发布至 PyPI 的版本（`uv tool install subhue`），配置 GitHub Actions CI 与 OIDC 自动发布工作流。
- 完整的 Canonical IR 流水线与多视频隔离工作区（`manifest` 脏检测、乐观锁、`rollback`、脱敏与预算熔断）。
- 三条转写路径：云端多模态/音频（Gemini、MOSS、Deepgram、AssemblyAI）、宿主 Agent 原生多模态（`host_agent` 三段式协议）、本地离线（Qwen3-ASR 0.6B/1.7B、Faster-Whisper、FunASR）。
- 双声学对齐后端（`MMS_FA` 20ms CTC + `Qwen3-ForcedAligner` 80ms）与 `auto` 路由、`anchor`/`dtw` 回退、Demucs 与可选 `audio-separator` 人声分离。
- `[color=#HEX,...]` 应援色标记、跨脚本音素归一与迭代 Smith-Waterman 对账、非破坏性 `format-layout`、`suggest-fx` 与 `lint --fx-plan`。
- Oklab 渐变、`libass` 兼容渲染、卡拉 OK `\kf`、声明式舞台特效（`title_card`、`calls`、`segment_roles`）与 6 套内置样式预设。
- `preview-frame` 遥测拼图、HDR10 203 nits PQ 烧录、`.ttc` 子集化 MKV 封装、`export --editable` ↔ `import-sub` 往返精修、异步任务治理。
- 内置 Agent Skill（`skill/SKILL.md` 及 4 份 `references/`），默认安装目标为 `~/.agents/skills/subhue`。
- `AGENT_INSTALL.md` 安装规范；`hf_endpoint` 默认走 Hugging Face 官方源。

[Unreleased]: https://github.com/hiyochi/subhue/compare/v0.1.28...HEAD
[0.1.28]: https://github.com/hiyochi/subhue/compare/v0.1.27...v0.1.28
[0.1.27]: https://github.com/hiyochi/subhue/compare/v0.1.26...v0.1.27
[0.1.26]: https://github.com/hiyochi/subhue/compare/v0.1.25...v0.1.26
[0.1.25]: https://github.com/hiyochi/subhue/compare/v0.1.24...v0.1.25
[0.1.24]: https://github.com/hiyochi/subhue/compare/v0.1.23...v0.1.24
[0.1.23]: https://github.com/hiyochi/subhue/compare/v0.1.22...v0.1.23
[0.1.22]: https://github.com/hiyochi/subhue/compare/v0.1.21...v0.1.22
[0.1.21]: https://github.com/hiyochi/subhue/compare/v0.1.20...v0.1.21
[0.1.20]: https://github.com/hiyochi/subhue/compare/v0.1.19...v0.1.20
[0.1.19]: https://github.com/hiyochi/subhue/compare/v0.1.18...v0.1.19
[0.1.18]: https://github.com/hiyochi/subhue/compare/v0.1.17...v0.1.18
[0.1.17]: https://github.com/hiyochi/subhue/compare/v0.1.16...v0.1.17
[0.1.16]: https://github.com/hiyochi/subhue/compare/v0.1.15...v0.1.16
[0.1.15]: https://github.com/hiyochi/subhue/compare/v0.1.14...v0.1.15
[0.1.14]: https://github.com/hiyochi/subhue/compare/v0.1.13...v0.1.14
[0.1.13]: https://github.com/hiyochi/subhue/compare/v0.1.12...v0.1.13
[0.1.12]: https://github.com/hiyochi/subhue/compare/v0.1.11...v0.1.12
[0.1.11]: https://github.com/hiyochi/subhue/compare/v0.1.10...v0.1.11
[0.1.10]: https://github.com/hiyochi/subhue/compare/v0.1.9...v0.1.10
[0.1.9]: https://github.com/hiyochi/subhue/compare/v0.1.8...v0.1.9
[0.1.8]: https://github.com/hiyochi/subhue/compare/v0.1.7...v0.1.8
[0.1.7]: https://github.com/hiyochi/subhue/compare/v0.1.6...v0.1.7
[0.1.6]: https://github.com/hiyochi/subhue/compare/v0.1.5...v0.1.6
[0.1.5]: https://github.com/hiyochi/subhue/compare/v0.1.4...v0.1.5
[0.1.4]: https://github.com/hiyochi/subhue/compare/v0.1.3...v0.1.4
[0.1.3]: https://github.com/hiyochi/subhue/compare/v0.1.2...v0.1.3
[0.1.2]: https://github.com/hiyochi/subhue/compare/v0.1.1...v0.1.2
[0.1.1]: https://github.com/hiyochi/subhue/compare/v0.1.0...v0.1.1
[0.1.0]: https://github.com/hiyochi/subhue/releases/tag/v0.1.0
