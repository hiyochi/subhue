# 字幕推荐字体清单（开源 / 免费商用）

本仓库**不收录、不托管任何字体二进制文件**。字体清单由 [fonts_catalog.json](../src/subhue/data/fonts_catalog.json) 单一数据源维护，支持通过 `subhue fonts` 按需拉取开源直链字体（`direct`，支持 `.ttf`/`.otf`/`.zip`/`.7z`），厂商与个人免费商用字体（`manual`）仅提供官方页面指引。

> **授权边界说明**：标注 `SIL OFL 1.1`、`Apache 2.0` 或 `IPA Font License 1.0` 的开源字体可自由用于商业视频压制及合规再分发；标注「免费商用」的厂商或个人字体允许常规视频商用，但若涉及软件内嵌分发或商标注册，请以对应官网最新授权说明为准。

## 快速下载与存放位置

下载的字体默认存放在 **`~/.local/share/subhue/fonts/<id>/`**（与 `env_root` 一致，不污染系统字体列表，也不会进入项目 git 仓库）；`subhue` 会自动扫描该目录。

```bash
# 查看清单与当前本机可用状态
subhue fonts list -H
subhue fonts status -H

# 预览将要下载的字体包及预计体积（不落盘）
subhue fonts pull --pack starter --dry-run -H

# 按包下载（starter | rounded | lyric | variety | complete | all-direct）
subhue fonts pull --pack starter
subhue fonts pull --pack complete --async              # 精选全风格合集（23 款，~258 MB）

# 仅下载到当前项目 ./fonts/ 目录
subhue fonts pull source-han-sans-cn --dest project

# 下载并一并安装到当前用户的系统字体目录（免管理员权限，方便 Aegisub / VLC / 剪辑软件使用）
subhue fonts pull --pack starter --install-system

# 强制重拉并更新已安装字体（会自动查询支持动态解析的 GitHub 最新 Release）
subhue fonts pull --pack starter --force

# 后续补装或卸载受管字体（含清理用户级系统副本及 Windows HKCU 注册表项）
subhue fonts install-system source-han-sans-cn
subhue fonts remove source-han-sans-cn
```

| 平台 | `--install-system` 目标目录（免管理员） |
| --- | --- |
| Windows | `%LOCALAPPDATA%\Microsoft\Windows\Fonts\`（自动写 `HKCU` 注册表并通知刷新） |
| macOS | `~/Library/Fonts/subhue/` |
| Linux | `~/.local/share/fonts/subhue/`（存在 `fc-cache` 时自动刷新） |

> **提示**：通过 AI Agent 执行下载时，Agent 会先询问要下载哪组字体包以及是否一并安装到系统字体目录。部分旧版 GDI 应用（如 Aegisub）安装新字体后需重启才能在下拉列表中看到。

### 预置字体包

| Pack | 定位 | 预计体积 | 包含直链字体 |
| --- | --- | --- | --- |
| `starter` | 默认推荐字幕包，匹配内置预设（思源黑体 CN/JP + Poppins + 文渊圆体 + M PLUS Rounded 1c + 静态 Nunito + 得意黑） | ~106.74 MB | `source-han-sans-cn`, `wenyuan-rounded`, `smiley-sans`, `source-han-sans-jp`, `m-plus-rounded-1c`, `poppins`, `nunito` |
| `rounded` | 中/日/英开源圆体与准圆体，适合 Vlog、日常、动漫与歌词 | ~89.56 MB | `open-huninn`, `wenyuan-rounded`, `chill-round-m`, `line-seed-jp`, `m-plus-rounded-1c`, `zen-maru-gothic`, `nunito`, `rubik`, `varela-round` |
| `lyric` | 宋体、明朝体与硬笔楷书，适合电影、纪录片与抒情歌词 | ~117.68 MB | `source-han-serif-cn`, `lxgw-wenkai`, `source-han-serif-jp`, `shippori-mincho`, `klee-one`, `lora` |
| `variety` | 粗圆 POP 与冲击展示体，适合短句吐槽、综艺花字与标题 | ~13.07 MB | `smiley-sans`, `mochiy-pop-one`, `dela-gothic-one`, `anton`, `bangers` |
| `complete` | 精选全风格合集（starter ∪ rounded ∪ lyric ∪ variety，23 款约 258 MB，覆盖全部 12 套内置预设） | ~258.04 MB | 合集（`starter` ∪ `rounded` ∪ `lyric` ∪ `variety`，共 23 款） |
| `all-direct` | 全部可直链下载的开源字体（体积较大，请先 `--dry-run`） | ~947.04 MB | 所有 68 款 `source_mode = direct` 条目 |

## 一、中文字体

### 1. 黑体（常规对话与解说）

| ID | 字体名称 | `fx_plan` 族名 | 授权 | 获取方式 | 特点与适用场景 |
| --- | --- | --- | --- | --- | --- |
| `source-han-sans-cn` | 思源黑体 (Source Han Sans CN) | `Source Han Sans CN` / `思源黑体 CN` | SIL OFL 1.1 | `direct`（静态，~24.23 MB）：[Regular](https://raw.githubusercontent.com/adobe-fonts/source-han-sans/release/SubsetOTF/CN/SourceHanSansCN-Regular.otf) / [Medium](https://raw.githubusercontent.com/adobe-fonts/source-han-sans/release/SubsetOTF/CN/SourceHanSansCN-Medium.otf) / [Bold](https://raw.githubusercontent.com/adobe-fonts/source-han-sans/release/SubsetOTF/CN/SourceHanSansCN-Bold.otf) | 通用基准字，与 subhue 内置预设兼容，字库极全且含 ♪。 |
| `noto-sans-sc` | Noto Sans SC | `Noto Sans SC` | SIL OFL 1.1 | [`direct`](https://raw.githubusercontent.com/google/fonts/main/ofl/notosanssc/NotoSansSC%5Bwght%5D.ttf)（可变，~16.95 MB） | 思源黑体 Google 发行版（可变字重）；libass 若需最稳表现优先选 static 版 source-han-sans-cn。 |
| `lxgw-neo-xihei` | 霞鹜新晰黑 (LXGW Neo XiHei) | `LXGW Neo XiHei` / `霞鹜新晰黑` | IPA Font License 1.0 | [`direct`](https://github.com/lxgw/LxgwNeoXiHei/releases/latest/download/LXGWNeoXiHei.ttf)（静态，~7.13 MB） | 基于 IPAex 黑体补全简体字形（IPA 1.0 许可），带轻微人文笔触，温和耐看。 |
| `glow-sans` | 未来荧黑 (Glow Sans) | `Glow Sans SC` / `Glow Sans J` | SIL OFL 1.1 | [`direct`](https://github.com/welai/glow-sans/releases/download/v0.93/GlowSansSC-Normal-v0.93.zip)（静态，~64.3 MB，[Releases](https://github.com/welai/glow-sans/releases)） | 基于思源黑体优化，支持中日双语；默认直链拉取 SC-Normal 静态 Regular/Medium/Bold（其他字宽见 Releases）。 |
| `alibaba-puhuiti` | 阿里巴巴普惠体 | `Alibaba PuHuiTi 3.0` / `Alibaba PuHuiTi 2.0` | 免费商用（厂商条款） | [手动下载](https://www.alibabafonts.com/) | 专为屏幕优化，结构端正；仅常规视频商用，软件内嵌分发前请核对官网最新条款。 |
| `harmonyos-sans` | HarmonyOS Sans | `HarmonyOS Sans SC` / `HarmonyOS Sans` | 免费商用（厂商条款） | [手动下载](https://developer.huawei.com/consumer/cn/design/resource/) | 现代无衬线大厂字体，字怀开阔、字重丰富；请从华为开发者官网手动下载。 |
| `oppo-sans` | OPPO Sans | `OPPO Sans` | 免费商用（厂商条款） | [手动下载](https://www.coloros.com/index/newsDetail?id=72) | 字形现代简洁，横竖屏均清晰；请从官方渠道下载并确认最新授权。 |
| `misans` | MiSans | `MiSans` | 免费商用（厂商条款） | [手动下载](https://hyperos.mi.com/font/) | 字重丰富、屏幕辨识度高；请从小米官方页面手动下载。 |

### 2. 圆体 & 准圆体（Vlog / 动漫 / 歌词）

| ID | 字体名称 | `fx_plan` 族名 | 授权 | 获取方式 | 特点与适用场景 |
| --- | --- | --- | --- | --- | --- |
| `open-huninn` | jf Open 粉圆 (Huninn) | `jf-openhuninn-2.1` / `Huninn` | SIL OFL 1.1 | [`direct`](https://github.com/justfont/open-huninn-font/releases/download/v2.1/jf-openhuninn-2.1.ttf)（静态，~4.68 MB，[Releases](https://github.com/justfont/open-huninn-font/releases)） | 日系柔和圆体，饱满 Q 弹、单字重；繁体字库完善，排大陆简体前建议检查缺字。 |
| `resource-han-rounded` | 资源圆体 (Resource Han Rounded) | `Resource Han Rounded CN` / `Resource Han Rounded JP` | SIL OFL 1.1 | [`direct`](https://github.com/CyanoHao/Resource-Han-Rounded/releases/download/v0.990/RHR-CN-0.990.7z)（静态，~36.68 MB，[Releases](https://github.com/CyanoHao/Resource-Han-Rounded/releases)） | 覆盖简繁日韩多地区字形，字重齐全；直链拉取 CN 静态 Regular/Medium/Bold（.7z 自动解压）。 |
| `gensen-rounded` | 源泉圆体 (GenSen Rounded) | `GenSenRounded TW` / `GenSenRounded` | SIL OFL 1.1 | [`direct`](https://github.com/ButTaiwan/gensen-font/releases/download/v2.100/GenSenRounded2TW-otf.zip)（静态，~57.03 MB，[Releases](https://github.com/ButTaiwan/gensen-font/releases)） | 基于思源黑体 V2.0 改造，中宫稳健、简繁字符集极完整（官方仅发 TW/TC/JP 字形包，默认拉取 TW）。 |
| `jiangcheng-rounded` | 江城圆体 | `JiangChengYuanTi` | SIL OFL 1.1 | [手动下载](https://www.maoken.com/) | 思源系圆体衍生款，面向大陆简体字形习惯优化，字重齐全。 |
| `wenyuan-rounded` | 文渊圆体 (WenYuan Rounded) | `WenYuan Rounded SC` / `WenYuan Rounded` | SIL OFL 1.1 | [`direct`](https://github.com/takushun-wu/WenYuanFonts/releases/download/v1.110/WenYuanRoundedSC-OTF.7z)（静态，~53.16 MB，[Releases](https://github.com/takushun-wu/WenYuanFonts/releases)） | 原名「文源圆体」，已更名为「文渊圆体」；直链拉取 SC 静态 Regular/Medium/Bold OTF（.7z 自动解压）。 |
| `alimama-fangyuanti` | 阿里妈妈方圆体 | `Alimama FangYuanTi VF` | 免费商用（厂商条款） | [手动下载](https://www.alibabafonts.com/) | 中文双轴可变准圆体，收录 GB2312 常用 6763 字；注意 libass 对可变轴的兼容性。 |
| `chill-round-m` | 寒蝉半圆体 (ChillRoundM) | `ChillRoundM` | SIL OFL 1.1 | [`direct`](https://github.com/Warren2060/ChillRound/releases/download/v1.805/ChillRoundM_v1.805.zip)（静态，~6.69 MB，[Releases](https://github.com/Warren2060/ChillRound/releases)） | 基于 Zen Maru Gothic 补全 GB2312 简体，末端圆润但转折留有骨力。 |
| `chill-round-f` | 寒蝉全圆体 (ChillRoundF) | `ChillRoundF` | SIL OFL 1.1 | [`direct`](https://github.com/Warren2060/ChillRound/releases/download/v3.200/ChillRoundF_v3.200.zip)（静态，~15.87 MB） | 融合小杉圆体、jf Open 粉圆等并补全大陆简体，正统日系圆润感（与 ChillRoundM 同仓，钉死 v3.200）。 |
| `chill-round-gothic` | 寒蝉圆黑体 | `ChillRoundGothic` | SIL OFL 1.1 | [`direct`](https://github.com/Warren2060/ChillRoundGothic/releases/download/v3.750/ChillRoundGothic.v3.75.zip)（静态，~50.14 MB，[Releases](https://github.com/Warren2060/ChillRoundGothic/releases)） | 圆角黑体，简体字库较思源柔黑更全，适合替代思源柔黑排简体。 |
| `swei-half-moon` | 狮尾半月 (Swei Half Moon) | `Swei Half Moon CJK SC` / `Swei Half Moon` | SIL OFL 1.1 | `direct`（静态，~38.73 MB）：[Regular](https://raw.githubusercontent.com/max32002/swei-halfmoon/master/CJK%20SC/SweiHalfMoonCJKsc-Regular.ttf) / [Medium](https://raw.githubusercontent.com/max32002/swei-halfmoon/master/CJK%20SC/SweiHalfMoonCJKsc-Medium.ttf) / [Bold](https://raw.githubusercontent.com/max32002/swei-halfmoon/master/CJK%20SC/SweiHalfMoonCJKsc-Bold.ttf) | 思源黑体拔脚微圆改造，偏准圆，字库全。 |
| `swei-gothic` | 狮尾圆体 (Swei Gothic) | `Swei Gothic CJK SC` / `Swei Gothic` | SIL OFL 1.1 | `direct`（静态，~45.95 MB）：[Regular](https://raw.githubusercontent.com/max32002/swei-gothic/master/CJK%20SC/SweiGothicCJKsc-Regular.ttf) / [Medium](https://raw.githubusercontent.com/max32002/swei-gothic/master/CJK%20SC/SweiGothicCJKsc-Medium.ttf) / [Bold](https://raw.githubusercontent.com/max32002/swei-gothic/master/CJK%20SC/SweiGothicCJKsc-Bold.ttf) | 思源黑体圆体化改造，比狮尾半月更柔和，字库全。 |
| `genjyuu-gothic` | 思源柔黑 (GenJyuu Gothic) | `Gen Jyuu Gothic` / `GenJyuuGothic` | SIL OFL 1.1 | [`direct`](https://ftp.iij.ad.jp/pub/osdn.jp/users/8/8642/genjyuugothic-20150607.zip)（静态，~102.94 MB） | 经官方 IIJ OSDN 镜像直链下载（jikasei.me 当前返回 502）；因基于日版思源，简体缺字较多，简体字幕更推荐寒蝉圆黑体。 |
| `maruko-round` | 马路口圆体 (Maruko Gothic) | `Maruko Gothic CJK SC` / `Maruko Gothic` | SIL OFL 1.1 | `direct`（静态，~39.04 MB）：[Regular](https://raw.githubusercontent.com/max32002/maruko-gothic/main/CJK%20SC/MarukoGothicCJKsc-Regular.ttf) / [Medium](https://raw.githubusercontent.com/max32002/maruko-gothic/main/CJK%20SC/MarukoGothicCJKsc-Medium.ttf) | 面向 Zen 圆体的简体补字计划，保留日系现代圆体质感（直链拉取 CJK SC Regular/Medium）。 |
| `tsanger-shuyuanti` | 仓耳舒圆体 | `TsangerShuYuanT` | 免费商用（厂商条款） | [手动下载](http://tsanger.cn/) | 含 5 个字重，笔画一端略粗一端略细，轻松有人文呼吸感。 |
| `lxgw-975-yuan` | 975 圆体 (LXGW 975 Yuan SC) | `LXGW 975 Yuan SC` / `霞鹜975圆体SC` | SIL OFL 1.1 | `direct`（静态，~42.24 MB，[Releases](https://github.com/lxgw/975Yuan/releases)）：[400W](https://github.com/lxgw/975Yuan/releases/download/26.07.26/LXGW975YuanSC-400W.ttf) / [500W](https://github.com/lxgw/975Yuan/releases/download/26.07.26/LXGW975YuanSC-500W.ttf) / [700W](https://github.com/lxgw/975Yuan/releases/download/26.07.26/LXGW975YuanSC-700W.ttf) | 基于思源黑体/昭源环方/文渊圆体并搭配 Baloo 2 西文，满足 GB 18030-2022 实现级别 2，含 400W/500W/700W 三个静态字重。 |
| `kuriyama-kouchi-font` | KURIYAMAKOUCHIFONT（栗山巧緻フォント） | `KURIYAMAKOUCHIFONT_N` / `KURIYAMAKOUCHIFONT` | SIL OFL 1.1 | [`direct`](https://github.com/Silent0225/KURIYAMAKOUCHIFONT/releases/download/1.0.2_ver/KURIYAMAKOUCHIFONT_N.ttf)（静态，~21.87 MB，[Releases](https://github.com/Silent0225/KURIYAMAKOUCHIFONT/releases)） | 以 Kosugi Maru 为基底融合猫啃网糖圆体、jf 粉圆、寒蝉全圆体与昭源环方，简繁及生僻字覆盖极全；默认拉取常规版 _N（日系字形偏好版 _S 见 Releases）。 |

### 3. POP / 综艺花字 / 创意标题

| ID | 字体名称 | `fx_plan` 族名 | 授权 | 获取方式 | 特点与适用场景 |
| --- | --- | --- | --- | --- | --- |
| `alimama-shuheiti` | 阿里妈妈数黑体 | `Alimama ShuHeiTi` | 免费商用（厂商条款） | [手动下载](https://www.alibabafonts.com/) | 笔画粗壮有力，适合章节标题、重点强调词与封面。 |
| `uisdc-title-black` | 优设标题黑 | `YouSheBiaoTiHei` | 免费商用（厂商条款） | [手动下载](https://www.uisdc.com/uisdc-first-free-font) | 带微斜与几何硬朗感，适合标题、强调词与封面。 |
| `smiley-sans` | 得意黑 (Smiley Sans) | `Smiley Sans` / `得意黑` | SIL OFL 1.1 | [`direct`](https://github.com/atelier-anchor/smiley-sans/releases/download/v2.0.1/smiley-sans-v2.0.1.zip)（静态，~5.51 MB，[Releases](https://github.com/atelier-anchor/smiley-sans/releases)） | 狭长微斜的复古摩登创意黑体，适合短句吐槽、综艺花字与强调词（不适合大段对白）。 |
| `jingnan-my-round` | 荆南麦圆体 | `Kingnam Maiyuan` / `荆南麦圆体` | 免费商用（发布条款请核对原页） | [手动下载](https://www.maoken.com/) | 日系 POP 风格的饱满粗圆体，适合综艺花字、可爱风标题。 |
| `zcool-kuaile` | 站酷快乐体 | `ZCOOL KuaiLe` / `站酷快乐体` | 免费商用（厂商条款） | [手动下载](https://www.zcool.com.cn/special/zcoolfonts/) | 笔画圆润略带俏皮感，适合轻松吐槽与娱乐向花字。 |
| `zcool-gaoduanhei` | 站酷高端黑 | `zcool-gdh` / `站酷高端黑` | 免费商用（厂商条款） | [手动下载](https://www.zcool.com.cn/special/zcoolfonts/) | 字形饱满厚重、冲击力强，常用于综艺大字、重点提示与封面。 |
| `pangmenzhengdao-brush` | 庞门正道粗书体 / 标题体 | `PangMenZhengDao-CuShu` / `PangMenZhengDao` | 免费商用（厂商条款） | [手动下载](https://www.maoken.com/) | 粗书体带毛笔气势，适合国风、热血、游戏高光或反差搞笑花字。 |

### 4. 宋体 / 楷体 / 文艺体

| ID | 字体名称 | `fx_plan` 族名 | 授权 | 获取方式 | 特点与适用场景 |
| --- | --- | --- | --- | --- | --- |
| `source-han-serif-cn` | 思源宋体 (Source Han Serif CN) | `Source Han Serif CN` / `思源宋体 CN` | SIL OFL 1.1 | `direct`（静态，~22.72 MB）：[Medium](https://raw.githubusercontent.com/adobe-fonts/source-han-serif/release/SubsetOTF/CN/SourceHanSerifCN-Medium.otf) / [Bold](https://raw.githubusercontent.com/adobe-fonts/source-han-serif/release/SubsetOTF/CN/SourceHanSerifCN-Bold.otf) | 电影感、纪录片、抒情歌词首选；建议用 Medium/Bold 防止横画压制后发虚。 |
| `lxgw-wenkai` | 霞鹜文楷 (LXGW WenKai) | `LXGW WenKai` / `霞鹜文楷` | SIL OFL 1.1 | `direct`（静态，~49.33 MB）：[Regular](https://raw.githubusercontent.com/lxgw/LxgwWenKai/main/fonts/TTF/LXGWWenKai-Regular.ttf) / [Medium](https://raw.githubusercontent.com/lxgw/LxgwWenKai/main/fonts/TTF/LXGWWenKai-Medium.ttf) | 温润清雅的开源仿手写楷体，字库极全，屏幕清晰度远超传统楷体。 |
| `huiwen-mincho` | 汇文明朝体 | `Huiwen-mincho` / `汇文明朝体` | 免费商用（发布条款请核对原页） | [手动下载](https://www.maoken.com/) | 复刻老铅字印刷质感，适合复古胶片、港片或文艺纪录片。 |
| `zhuque-fangsong` | 朱雀仿宋 | `Zhuque Fangsong` / `朱雀仿宋` | SIL OFL 1.1 | [`direct`](https://github.com/TrionesType/zhuque/releases/download/v0.212/ZhuqueFangsong-v0.212.zip)（静态，~5.48 MB） | 专为现代屏幕设计的清晰仿宋，适合古风、书评、人文类视频独白（上游为 prerelease，钉死 v0.212）。 |

## 二、日文字体

### 1. 黑体 (ゴシック)

| ID | 字体名称 | `fx_plan` 族名 | 授权 | 获取方式 | 特点与适用场景 |
| --- | --- | --- | --- | --- | --- |
| `source-han-sans-jp` | 思源黑体 JP (Source Han Sans JP) | `Source Han Sans JP` / `源ノ角ゴシック JP` | SIL OFL 1.1 | `direct`（静态，~13.15 MB）：[Regular](https://raw.githubusercontent.com/adobe-fonts/source-han-sans/release/SubsetOTF/JP/SourceHanSansJP-Regular.otf) / [Medium](https://raw.githubusercontent.com/adobe-fonts/source-han-sans/release/SubsetOTF/JP/SourceHanSansJP-Medium.otf) / [Bold](https://raw.githubusercontent.com/adobe-fonts/source-han-sans/release/SubsetOTF/JP/SourceHanSansJP-Bold.otf) | 与 subhue Live 预设（live_concert_amber / starry / kfx）直接匹配，体积精简且含 ♪。 |
| `noto-sans-jp` | Noto Sans JP | `Noto Sans JP` | SIL OFL 1.1 | [`direct`](https://raw.githubusercontent.com/google/fonts/main/ofl/notosansjp/NotoSansJP%5Bwght%5D.ttf)（可变，~9.15 MB） | 日文字幕默认基准（可变字重），加描边/阴影后在任何画面背景上都清晰。 |
| `biz-udpgothic` | BIZ UDPGothic | `BIZ UDPGothic` | SIL OFL 1.1 | `direct`（静态，~8.88 MB）：[Regular](https://raw.githubusercontent.com/google/fonts/main/ofl/bizudpgothic/BIZUDPGothic-Regular.ttf) / [Bold](https://raw.githubusercontent.com/google/fonts/main/ofl/bizudpgothic/BIZUDPGothic-Bold.ttf) | UD 通用防误读黑体，浊点/半浊点区分清晰，极适合小字号双语字幕。 |
| `zen-kaku-gothic-new` | Zen Kaku Gothic New | `Zen Kaku Gothic New` | SIL OFL 1.1 | `direct`（静态，~6.68 MB）：[Regular](https://raw.githubusercontent.com/google/fonts/main/ofl/zenkakugothicnew/ZenKakuGothicNew-Regular.ttf) / [Medium](https://raw.githubusercontent.com/google/fonts/main/ofl/zenkakugothicnew/ZenKakuGothicNew-Medium.ttf) / [Bold](https://raw.githubusercontent.com/google/fonts/main/ofl/zenkakugothicnew/ZenKakuGothicNew-Bold.ttf) | 笔画干练、中宫收紧，粗体也不易糊字，适合解说与清爽风歌词。 |
| `ibm-plex-sans-jp` | IBM Plex Sans JP | `IBM Plex Sans JP` | SIL OFL 1.1 | `direct`（静态，~6.85 MB）：[Regular](https://raw.githubusercontent.com/google/fonts/main/ofl/ibmplexsansjp/IBMPlexSansJP-Regular.ttf) / [Medium](https://raw.githubusercontent.com/google/fonts/main/ofl/ibmplexsansjp/IBMPlexSansJP-Medium.ttf) / [Bold](https://raw.githubusercontent.com/google/fonts/main/ofl/ibmplexsansjp/IBMPlexSansJP-Bold.ttf) | 工业设计感强、几何利落，科技评测与日英混排观感极佳。 |
| `m-plus-1p` | M PLUS 1p | `M PLUS 1p` | SIL OFL 1.1 | `direct`（静态，~3.36 MB）：[Regular](https://raw.githubusercontent.com/google/fonts/main/ofl/mplus1p/MPLUS1p-Regular.ttf) / [Bold](https://raw.githubusercontent.com/google/fonts/main/ofl/mplus1p/MPLUS1p-Bold.ttf) | 经典开源日系黑体家族，字形略带现代亲和力。 |
| `m-plus-2` | M PLUS 2 | `M PLUS 2` | SIL OFL 1.1 | [`direct`](https://raw.githubusercontent.com/google/fonts/main/ofl/mplus2/MPLUS2%5Bwght%5D.ttf)（可变，~4.01 MB） | M PLUS 新一代无衬线黑体（可变字重）。 |
| `line-seed-jp` | LINE Seed JP | `LINE Seed JP` | SIL OFL 1.1 | `direct`（静态，~7.09 MB）：[Regular](https://raw.githubusercontent.com/google/fonts/main/ofl/lineseedjp/LINESeedJP-Regular.ttf) / [Bold](https://raw.githubusercontent.com/google/fonts/main/ofl/lineseedjp/LINESeedJP-Bold.ttf) | 带轻微圆角的现代准圆黑体，兼具清晰度与温和感。 |

### 2. 圆体 (丸ゴシック)

| ID | 字体名称 | `fx_plan` 族名 | 授权 | 获取方式 | 特点与适用场景 |
| --- | --- | --- | --- | --- | --- |
| `m-plus-rounded-1c` | M PLUS Rounded 1c | `M PLUS Rounded 1c` | SIL OFL 1.1 | `direct`（静态，~9.88 MB）：[Regular](https://raw.githubusercontent.com/google/fonts/main/ofl/mplusrounded1c/MPLUSRounded1c-Regular.ttf) / [Medium](https://raw.githubusercontent.com/google/fonts/main/ofl/mplusrounded1c/MPLUSRounded1c-Medium.ttf) / [Bold](https://raw.githubusercontent.com/google/fonts/main/ofl/mplusrounded1c/MPLUSRounded1c-Bold.ttf) | 经典日系圆体，适合动画、生活、音乐及轻松向内容。 |
| `zen-maru-gothic` | Zen Maru Gothic (Zen 圆体) | `Zen Maru Gothic` | SIL OFL 1.1 | `direct`（静态，~7.23 MB）：[Medium](https://raw.githubusercontent.com/google/fonts/main/ofl/zenmarugothic/ZenMaruGothic-Medium.ttf) / [Bold](https://raw.githubusercontent.com/google/fonts/main/ofl/zenmarugothic/ZenMaruGothic-Bold.ttf) | 线条温润柔和、质感高级，日常对话与抒情歌词均耐看。 |
| `kosugi-maru` | Kosugi Maru (小杉圆体) | `Kosugi Maru` | Apache 2.0 | [`direct`](https://raw.githubusercontent.com/google/fonts/main/apache/kosugimaru/KosugiMaru-Regular.ttf)（静态，~3.4 MB） | 端正的传统日系圆体，字符间距规整，小字号屏幕显示稳。 |
| `rounded-mgenplus` | Rounded Mgen+ | `Rounded Mgen+ 1c` / `Rounded Mgen+ 2c` | SIL OFL 1.1 | [`direct`](https://ftp.iij.ad.jp/pub/osdn.jp/users/8/8598/rounded-mgenplus-20150602.7z)（静态，~53.24 MB） | 结合思源黑体与 M+ 的圆角化字体（经官方 IIJ OSDN 镜像 .7z 直链自动解压提取 1c Regular/Medium/Bold）。 |
| `corporate-logo-rounded` | コーポレート・ロゴ（ラウンド） | `Corporate Logo Rounded` | 免费商用（个人/网站条款） | [手动下载](https://logotype.jp/font-corpmaru.html) | 现代企业 Logo 风圆角黑体，常用于日系 YouTuber 字幕。 |

### 3. POP / 综艺 / 吐槽花字

| ID | 字体名称 | `fx_plan` 族名 | 授权 | 获取方式 | 特点与适用场景 |
| --- | --- | --- | --- | --- | --- |
| `mochiy-pop-one` | Mochiy Pop One | `Mochiy Pop One` | SIL OFL 1.1 | [`direct`](https://raw.githubusercontent.com/google/fonts/main/ofl/mochiypopone/MochiyPopOne-Regular.ttf)（静态，~4.92 MB） | 胖嘟嘟的手写感粗圆 POP，汉字覆盖丰富，综艺吐槽与可爱花字省心。 |
| `rocknroll-one` | RocknRoll One | `RocknRoll One` | SIL OFL 1.1 | [`direct`](https://raw.githubusercontent.com/google/fonts/main/ofl/rocknrollone/RocknRollOne-Regular.ttf)（静态，~2.56 MB） | 笔画带跃动感的活力粗体，娱乐感强且辨识度高。 |
| `dela-gothic-one` | Dela Gothic One | `Dela Gothic One` | SIL OFL 1.1 | [`direct`](https://raw.githubusercontent.com/google/fonts/main/ofl/delagothicone/DelaGothicOne-Regular.ttf)（静态，~2.39 MB） | 极宽极粗、冲击力拉满，适合 10 字以内的爆笑吐槽、重点词与封面。 |
| `keifont` | けいふぉんと！ (K-Font) | `keifont` | 免费商用（个人条款） | [手动下载](https://font.sumomo.ne.jp/font_1.html) | 经典日系动漫风粗圆 POP，可爱饱满。 |
| `ranobe-pop` | ラノベPOP (轻小说 POP) | `LightNovelPOPv2` / `ラノベPOP` | 免费商用（个人条款） | [手动下载](https://flopdesign.booth.pm/items/2328262) | 动感轻小说风格 POP 体，适合二次元与玩梗字幕。 |
| `tanuki-magic` | たぬき油性マジック | `TanukiMagic` | 免费商用（个人条款） | [手动下载](https://tanukifont.com/tanuki-permanent-marker/) | 粗油性马克笔手写质感，常用于拟声词、批注与吐槽花字。 |
| `851-chikarazuyoku` | 851チカラヅヨク | `851CHIKARA-DZUYOKU` | 免费商用（个人条款） | [手动下载](https://pm85122.onamae.jp/851chika.html) | 力量感极强的粗犷手写综艺体，适合高能反转或搞笑大字。 |

### 4. 明朝体 / 硬笔手写

| ID | 字体名称 | `fx_plan` 族名 | 授权 | 获取方式 | 特点与适用场景 |
| --- | --- | --- | --- | --- | --- |
| `source-han-serif-jp` | 思源宋体 JP (Source Han Serif JP) | `Source Han Serif JP` / `源ノ明朝 JP` | SIL OFL 1.1 | `direct`（静态，~12.17 MB）：[Medium](https://raw.githubusercontent.com/adobe-fonts/source-han-serif/release/SubsetOTF/JP/SourceHanSerifJP-Medium.otf) / [Bold](https://raw.githubusercontent.com/adobe-fonts/source-han-serif/release/SubsetOTF/JP/SourceHanSerifJP-Bold.otf) | 日剧风、文艺独白与歌词首选，体积精简且含 ♪。 |
| `noto-serif-jp` | Noto Serif JP | `Noto Serif JP` | SIL OFL 1.1 | [`direct`](https://raw.githubusercontent.com/google/fonts/main/ofl/notoserifjp/NotoSerifJP%5Bwght%5D.ttf)（可变，~12.95 MB） | Google 发行版日文明朝体（可变字重）。 |
| `zen-old-mincho` | Zen Old Mincho | `Zen Old Mincho` | SIL OFL 1.1 | `direct`（静态，~10.43 MB）：[Medium](https://raw.githubusercontent.com/google/fonts/main/ofl/zenoldmincho/ZenOldMincho-Medium.ttf) / [Bold](https://raw.githubusercontent.com/google/fonts/main/ofl/zenoldmincho/ZenOldMincho-Bold.ttf) | 偏古典温润的日文明朝体，适合抒情与叙事字幕。 |
| `shippori-mincho` | Shippori Mincho (しっぽり明朝) | `Shippori Mincho` | SIL OFL 1.1 | `direct`（静态，~16.45 MB）：[Medium](https://raw.githubusercontent.com/google/fonts/main/ofl/shipporimincho/ShipporiMincho-Medium.ttf) / [Bold](https://raw.githubusercontent.com/google/fonts/main/ofl/shipporimincho/ShipporiMincho-Bold.ttf) | 保留传统活字印刷笔锋与优雅感，和风与抒情歌词质感极佳。 |
| `biz-udpmincho` | BIZ UDPMincho | `BIZ UDPMincho` | SIL OFL 1.1 | `direct`（静态，~12.65 MB）：[Regular](https://raw.githubusercontent.com/google/fonts/main/ofl/bizudpmincho/BIZUDPMincho-Regular.ttf) / [Bold](https://raw.githubusercontent.com/google/fonts/main/ofl/bizudpmincho/BIZUDPMincho-Bold.ttf) | 针对小字号易读性优化的明朝体，横画加粗不易发虚。 |
| `klee-one` | Klee One (克莱体) | `Klee One` | SIL OFL 1.1 | `direct`（静态，~16.81 MB）：[Regular](https://raw.githubusercontent.com/google/fonts/main/ofl/kleeone/KleeOne-Regular.ttf) / [SemiBold](https://raw.githubusercontent.com/google/fonts/main/ofl/kleeone/KleeOne-SemiBold.ttf) | 硬笔楷书/教科书体，极具日系书信与青春感，适合抒情歌词与治愈向字幕。 |

## 三、英文字体

### 1. 无衬线黑体 (Sans-serif)

| ID | 字体名称 | `fx_plan` 族名 | 授权 | 获取方式 | 特点与适用场景 |
| --- | --- | --- | --- | --- | --- |
| `inter` | Inter | `Inter` | SIL OFL 1.1 | [`direct`](https://raw.githubusercontent.com/google/fonts/main/ofl/inter/Inter%5Bopsz%2Cwght%5D.ttf)（可变，~0.84 MB） | 专为高密度屏幕设计，I / l / 1 区分极清晰，科技与双语副轨首选。 |
| `roboto` | Roboto | `Roboto` | SIL OFL 1.1 | [`direct`](https://raw.githubusercontent.com/google/fonts/main/ofl/roboto/Roboto%5Bwdth%2Cwght%5D.ttf)（可变，~0.47 MB） | 流媒体经典中性无衬线字，长句阅读疲劳度极低（新版已位于 Google Fonts OFL 目录）。 |
| `open-sans` | Open Sans | `Open Sans` | SIL OFL 1.1 | [`direct`](https://raw.githubusercontent.com/google/fonts/main/ofl/opensans/OpenSans%5Bwdth%2Cwght%5D.ttf)（可变，~0.51 MB） | 中性耐读，适合 YouTube 与长句科普/解说字幕。 |
| `poppins` | Poppins | `Poppins` | SIL OFL 1.1 | `direct`（静态，~0.45 MB）：[Regular](https://raw.githubusercontent.com/google/fonts/main/ofl/poppins/Poppins-Regular.ttf) / [Medium](https://raw.githubusercontent.com/google/fonts/main/ofl/poppins/Poppins-Medium.ttf) / [Bold](https://raw.githubusercontent.com/google/fonts/main/ofl/poppins/Poppins-Bold.ttf) | 静态几何无衬线，圆润饱满、体积极小，与 libass/fontTools 兼容性极好。 |
| `montserrat` | Montserrat | `Montserrat` | SIL OFL 1.1 | [`direct`](https://raw.githubusercontent.com/google/fonts/main/ofl/montserrat/Montserrat%5Bwght%5D.ttf)（可变，~0.71 MB） | 现代时尚几何体，欧美短视频爆款字幕与标题高频字。 |
| `lato` | Lato | `Lato` | SIL OFL 1.1 | `direct`（静态，~1.26 MB）：[Regular](https://raw.githubusercontent.com/google/fonts/main/ofl/lato/Lato-Regular.ttf) / [Bold](https://raw.githubusercontent.com/google/fonts/main/ofl/lato/Lato-Bold.ttf) | 温润耐读的人文无衬线，适合长对白。 |
| `plus-jakarta-sans` | Plus Jakarta Sans | `Plus Jakarta Sans` | SIL OFL 1.1 | [`direct`](https://raw.githubusercontent.com/google/fonts/main/ofl/plusjakartasans/PlusJakartaSans%5Bwght%5D.ttf)（可变，~0.17 MB） | 现代精致，设计感强。 |
| `barlow-condensed` | Barlow Condensed | `Barlow Condensed` | SIL OFL 1.1 | `direct`（静态，~0.2 MB）：[Regular](https://raw.githubusercontent.com/google/fonts/main/ofl/barlowcondensed/BarlowCondensed-Regular.ttf) / [Bold](https://raw.githubusercontent.com/google/fonts/main/ofl/barlowcondensed/BarlowCondensed-Bold.ttf) | 字宽紧凑的静态窄体，适合双语副轨与竖屏长句。 |
| `oswald` | Oswald | `Oswald` | SIL OFL 1.1 | [`direct`](https://raw.githubusercontent.com/google/fonts/main/ofl/oswald/Oswald%5Bwght%5D.ttf)（可变，~0.16 MB） | 经典紧凑窄体标题字。 |

### 2. 圆体 & 准圆体 (Rounded Sans)

| ID | 字体名称 | `fx_plan` 族名 | 授权 | 获取方式 | 特点与适用场景 |
| --- | --- | --- | --- | --- | --- |
| `nunito` | Nunito | `Nunito` | SIL OFL 1.1 | `direct`（静态，~0.36 MB）：[Regular](https://fonts.gstatic.com/s/nunito/v32/XRXI3I6Li01BKofiOc5wtlZ2di8HDLshRTM.ttf) / [Medium](https://fonts.gstatic.com/s/nunito/v32/XRXI3I6Li01BKofiOc5wtlZ2di8HDIkhRTM.ttf) / [Bold](https://fonts.gstatic.com/s/nunito/v32/XRXI3I6Li01BKofiOc5wtlZ2di8HDFwmRTM.ttf) | 比例均衡柔和，已切换为 Google Fonts v32 静态 Regular/Medium/Bold TTF，libass 兼容性稳。 |
| `nunito-sans` | Nunito Sans | `Nunito Sans` | SIL OFL 1.1 | [`direct`](https://raw.githubusercontent.com/google/fonts/main/ofl/nunitosans/NunitoSans%5BYTLC%2Copsz%2Cwdth%2Cwght%5D.ttf)（可变，~0.54 MB） | 准圆无衬线，平衡感好。 |
| `rubik` | Rubik | `Rubik` | SIL OFL 1.1 | [`direct`](https://raw.githubusercontent.com/google/fonts/main/ofl/rubik/Rubik%5Bwght%5D.ttf)（可变，~0.34 MB） | 偏方正的微圆角无衬线，适合游戏、科技评测与现代字幕。 |
| `quicksand` | Quicksand | `Quicksand` | SIL OFL 1.1 | [`direct`](https://raw.githubusercontent.com/google/fonts/main/ofl/quicksand/Quicksand%5Bwght%5D.ttf)（可变，~0.12 MB） | 轻盈圆润，适合生活 Vlog 与清新教程。 |
| `varela-round` | Varela Round | `Varela Round` | SIL OFL 1.1 | [`direct`](https://raw.githubusercontent.com/google/fonts/main/ofl/varelaround/VarelaRound-Regular.ttf)（静态，~0.13 MB） | 静态几何圆体（jf Open 粉圆拉丁字母同源），混排极协调。 |
| `fredoka` | Fredoka | `Fredoka` | SIL OFL 1.1 | [`direct`](https://raw.githubusercontent.com/google/fonts/main/ofl/fredoka/Fredoka%5Bwdth%2Cwght%5D.ttf)（可变，~0.15 MB） | 介于圆体和 POP 之间，适合粗体花字与可爱字幕。 |

### 3. POP / 综艺 / 展示体 (Display)

| ID | 字体名称 | `fx_plan` 族名 | 授权 | 获取方式 | 特点与适用场景 |
| --- | --- | --- | --- | --- | --- |
| `anton` | Anton | `Anton` | SIL OFL 1.1 | [`direct`](https://raw.githubusercontent.com/google/fonts/main/ofl/anton/Anton-Regular.ttf)（静态，~0.16 MB） | 欧美短视频（TikTok / Shorts / Reels）最常见的逐词高亮粗窄标题字。 |
| `poetsen-one` | Poetsen One | `Poetsen One` | SIL OFL 1.1 | [`direct`](https://raw.githubusercontent.com/google/fonts/main/ofl/poetsenone/PoetsenOne-Regular.ttf)（静态，~0.19 MB） | 饱满厚实带俏皮感的粗圆 POP 体。 |
| `lilita-one` | Lilita One | `Lilita One` | SIL OFL 1.1 | [`direct`](https://raw.githubusercontent.com/google/fonts/main/ofl/lilitaone/LilitaOne-Regular.ttf)（静态，~0.03 MB） | 适合加粗描边的英文综艺花字与短视频大字。 |
| `sniglet` | Sniglet | `Sniglet` | SIL OFL 1.1 | `direct`（静态，~0.14 MB）：[Regular](https://raw.githubusercontent.com/google/fonts/main/ofl/sniglet/Sniglet-Regular.ttf) / [ExtraBold](https://raw.githubusercontent.com/google/fonts/main/ofl/sniglet/Sniglet-ExtraBold.ttf) | 趣味卡通 POP 体，适合搞笑配音与游戏集锦。 |
| `luckiest-guy` | Luckiest Guy | `Luckiest Guy` | Apache 2.0 | [`direct`](https://raw.githubusercontent.com/google/fonts/main/apache/luckiestguy/LuckiestGuy-Regular.ttf)（静态，~0.07 MB） | 卡通复古粗体标题字（Apache 2.0）。 |
| `bangers` | Bangers | `Bangers` | SIL OFL 1.1 | [`direct`](https://raw.githubusercontent.com/google/fonts/main/ofl/bangers/Bangers-Regular.ttf)（静态，~0.09 MB） | 自带美漫爆发感，适合拟声词与冲击花字。 |
| `permanent-marker` | Permanent Marker | `Permanent Marker` | Apache 2.0 | [`direct`](https://raw.githubusercontent.com/google/fonts/main/apache/permanentmarker/PermanentMarker-Regular.ttf)（静态，~0.07 MB） | 粗马克笔手写体（Apache 2.0），适合冲击花字与手写批注。 |

### 4. 衬线体 (Serif)

| ID | 字体名称 | `fx_plan` 族名 | 授权 | 获取方式 | 特点与适用场景 |
| --- | --- | --- | --- | --- | --- |
| `merriweather` | Merriweather | `Merriweather` | SIL OFL 1.1 | [`direct`](https://raw.githubusercontent.com/google/fonts/main/ofl/merriweather/Merriweather%5Bopsz%2Cwdth%2Cwght%5D.ttf)（可变，~4.41 MB） | 笔画扎实、小字号清晰，适合文艺纪录片与双语副轨。 |
| `lora` | Lora | `Lora` | SIL OFL 1.1 | [`direct`](https://raw.githubusercontent.com/google/fonts/main/ofl/lora/Lora%5Bwght%5D.ttf)（可变，~0.2 MB） | 屏幕易读衬线体，适合书影音解说与双语歌词副轨。 |
| `playfair-display` | Playfair Display | `Playfair Display` | SIL OFL 1.1 | [`direct`](https://raw.githubusercontent.com/google/fonts/main/ofl/playfairdisplay/PlayfairDisplay%5Bwght%5D.ttf)（可变，~0.29 MB） | 电影片头与高雅复古标题首选（小字号建议选 Bold 以上）。 |
| `libre-baskerville` | Libre Baskerville | `Libre Baskerville` | SIL OFL 1.1 | [`direct`](https://raw.githubusercontent.com/google/fonts/main/ofl/librebaskerville/LibreBaskerville%5Bwght%5D.ttf)（可变，~0.16 MB） | 经典优雅衬线体，适合复古片头与抒情英文歌词。 |

## 实用选型与搭配建议

- **通用清晰风**：`source-han-sans-cn` + `source-han-sans-jp` + `poppins` / `inter` / `roboto`
- **柔和圆体风**：`wenyuan-rounded` / `resource-han-rounded` / `gensen-rounded` + `m-plus-rounded-1c` / `zen-maru-gothic` + `nunito`
- **克制准圆风**：`wenyuan-rounded` / `swei-half-moon` / `alimama-fangyuanti` + `line-seed-jp` / `zen-maru-gothic` + `rubik`
- **文艺 / 歌词风**：`source-han-serif-cn` / `lxgw-wenkai` + `shippori-mincho` / `klee-one` + `lora`
- **内置预设对应字体包**：
  - `starter`（~107 MB）：覆盖 `anime` / `landscape` / `portrait` / `square` / `live_concert_multi` / `live_concert_amber` / `live_concert_starry`（`WenYuan Rounded SC`）/ `live_concert_kfx`（`Smiley Sans`）/ `variety_pop`（`Smiley Sans`）
  - `rounded`（~89 MB）：覆盖 `rounded_soft` / `rounded_rose`（`Zen Maru Gothic` + `WenYuan Rounded SC`）
  - `lyric`（~118 MB）：覆盖 `lyric_cinema`（`Source Han Serif JP/CN`）
  - `variety`（~13 MB）：覆盖 `variety_pop`（搭配 `starter` 的 `Source Han Sans CN` + `Smiley Sans`）
  - `complete`（~258 MB）：精选全风格合集，一次覆盖全部 12 套内置预设（远小于 `all-direct` ~947 MB）
- **静态 vs 可变字体**：`libass` 与字体子集化对静态 `.otf` / `.ttf` 兼容性最佳；表中标注「可变」的字体若在旧播放器出现字重异常，请改选静态版本。
- **特殊符号提示**：部分系统字体（如 `msyh.ttc`）缺少 `♪` 音符符号；`Source Han Sans CN/JP`、`Source Han Serif CN/JP`、`WenYuan Rounded SC`、`LXGW WenKai` 均完整包含 `♪`。
- **常见下载汇总**：
  - 开源字体：[Google Fonts](https://fonts.google.com/)、GitHub 搜索对应英文仓库名
  - 中文免费商用汇总：猫啃网（maoken.com）、100font.com
  - 日文免费商用汇总：FONT FREE（fontfree.me）
