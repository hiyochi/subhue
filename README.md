# subcli

多引擎 ASR 字幕制作与烧录工具（Python CLI + Agent Skill）。完整设计见 [subcli.md](./subcli.md)。

## 快速开始

```powershell
uv sync
uv run subcli doctor
uv run subcli probe .\video.mp4
uv run subcli transcribe --for video.mp4 --profile auto
```

所有命令在 `stdout` 输出单个 JSON 对象，日志走 `stderr`；退出码含义：

| 退出码 | 含义 |
| --- | --- |
| `0` | 成功 |
| `2` | 参数 / Schema / 乐观锁 / stale 冲突 |
| `10` | 依赖、FFmpeg、权重或字体缺失 |
| `20` | 网络 / 限流（可重试） |
| `25` | 策略 / 版权拦截 |
| `30` | 硬件 / 显存 / 磁盘不足 |
| `40` | 云端消费硬熔断 |

## 工作流

```text
probe -> transcribe -> [reconcile --propose -> view --with-ref -> patch reconcile_resolve]
      -> align -> refine-timing -> [view --compact -> patch translate_only]
      -> format-layout -> lint -> export / preview-frame -> burn / mux
```

- 视频隔离工作区：`.subwork/runs/{slug}_{fingerprint8}/`，快照顺序 `01_raw` 至 `07_formatted`。
- 补丁使用 `base_revision` 乐观锁，记录在 `patches/`，可用 `rollback --to-rev N` 回退。
- 上游修改自动把下游快照标记为 stale，`export`/`burn`/`mux` 默认阻断。
- 5.1/7.1 环绕声支持在 `transcribe` / `align` 传入 `--center-channel` 提取中置声道（使用独立 `*_center.wav` 缓存）。
- `align` 按 `track` 分组独立对齐并切分窗口（`qwen3` 240s / `ctc` 60s），自动标记 `overlapping_tracks`。
- 托管环境与模型：`subcli env install align-qwen --async`、`subcli env install ffmpeg`、`subcli models pull qwen3-aligner`。
- Agent Skill：`subcli install-skill` 部署 `skill/` 到 `~/.commandcode/skills/subcli`。

## 测试与检查

```powershell
ruff check .
ty check
uv run pytest -q
```

测试覆盖 IR 不变量、补丁/回滚、读音对账、排版与体检、ASS 渐变与回导、异步任务、配置脱敏、WER/CER/MAE 黄金集评测，以及基于真实 FFmpeg + libass 的导出/抽帧遥测/试烧/封装回归。CI 工作流见 [.github/workflows/ci.yml](./.github/workflows/ci.yml)。

## License

Licensed under either of the following, at your option (SPDX: `MIT OR Apache-2.0`):

- [Apache License, Version 2.0](./LICENSE-APACHE)
- [MIT License](./LICENSE-MIT)
