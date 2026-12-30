# AGENTS.md

本仓库是面向 AI Agent 协作开发的 Python CLI 项目（`uv` + `ruff` + `ty` + `pytest`），不使用编辑器自动格式化，质量门禁统一由 CLI、Git Hook 与 CI 保障。

## 提交前检查

每次修改代码并准备提交前，必须执行以下检查并确保全部通过：

```bash
uv run --locked ruff check .
uv run --locked ruff format --check .
uv run --locked ty check
```

涉及功能或行为变更时，同步运行相关测试（或全量 `uv run --locked pytest -q -ra`）。

## Git Hook（二选一激活）

仓库同时提供 [.pre-commit-config.yaml](./.pre-commit-config.yaml)（单一配置源）与 [.githooks/](./.githooks/)（薄封装兜底，自动委托给 `prek` / `pre-commit` 或回退到 `uv run --locked`）。

同一台机器**只启用其中一种**：

- 已安装 `prek`（推荐）：`prek install`
- 零额外依赖：`git config core.hooksPath .githooks`

## 发版流程

禁止把 `master` 提交和 `v*` 标签同时推送。发版请使用：

```bash
uv run --locked python scripts/release.py --dry-run  # 先预览校验
uv run --locked python scripts/release.py            # 检查通过 -> 推送分支 -> 等待 CI 全绿 -> 打标并推送
```

`release.py` 依赖已登录的 GitHub CLI（`gh`），只会在远端 `CI` 工作流对当前 `HEAD` 通过后才创建并推送 `v<version>` 标签。
