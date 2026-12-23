# Folio

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](#许可协议与依赖红线)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-green.svg)](#环境要求)

**只有本段是人写的**做这个插件是因为zlibrary上一些书读起来排版让人很难受，而且手机和**67**英寸阅读器读pdf很不适合，而且外文书看了烧心。用安卓模型直出epub又经常丢目录、丢图、乱断句断章，或者把页码留在正文里搞出一堆67；又记不住人名，所以让antigravity给我搞了这么一个插件，不会编程所以也没有review过，如果它碰巧能解决你的问题就最好。

**Folio** 是一款采用宽松开源协议（MIT / Apache-2.0 / BSD / PSF）的文史电子书整理与翻译工具，同时提供 **Google Antigravity 插件**。它以本地 SQLite 作为统一中间库，支持从 EPUB、文字版 PDF 与扫描版/竖排 PDF 提取内容，按需整理统一译名表和 X-Ray（人物与专名注释），最后生成适合手机和电纸书阅读的标准横排 EPUB 3。

---

## 主要功能

### 1. 支持三类常见原书（`src/folio/ingest/`）
- **整理现成 EPUB（`epub_in.py`）**：提取正文、行内格式、插图与原书脚注，自动移除纸书扫描留下的无效目录页，并把传统上标脚注改成更易点击的角标。
- **解析文字版 PDF（`digital_pdf.py`）**：基于 `pdfplumber`（MIT）按字符坐标和字号还原章节与段落；自动检测乱码率与文字密度（纯扫描或坏文字层会转入扫描流程）；去除页眉页脚与页码，提取上标脚注并检查章节内编号一一对应。
- **处理扫描版与竖排 PDF（`scan_pdf.py` + `ocr.py`）**：
  - 使用 `pypdfium2`（Apache-2.0/BSD）按 300 DPI 渲染页面，支持抽取样页（`sample`）和生成带编号裁切红框的预览图（`preview-crop`）。
  - 使用 `opencv-python-headless` 做常规预处理：压制背面透印（保留灰度笔画，不做破坏性二值化）、拆分双页中缝、页面纠偏、上下分栏切分以及裁去页眉页码带。
  - 内置 `RapidOCRLite` 封装，按需下载 Paddle 官方 **Apache-2.0 `PP-OCRv6 medium`** ONNX 模型至用户缓存目录（代码中禁止加载非宽松协议的 `models/lite`）；自动过滤竖排假名小字、按从右到左顺序排布列文本，并将识别置信度偏低的行（默认 `< 0.78`）切图留待视觉复核。
- **只改结构不改正文（`cleaner.py`）**：清洗阶段只允许提交合并、拆分、去噪和关联脚注等结构补丁，不能改写正文；入库前做字符级比对，确保正文一字不差。

### 2. 统一译名表与可选 X-Ray（人物与专名注释）（`src/folio/xray/`）
- **两级独立开关（与模型预设分开设置）**：
  - **统一译名表（`translate.glossary_enabled`，默认开启）**：翻译前整理人名、地名与专有名词，支持维基数据查名、区分同姓/重名人物，并在翻译时严格按译名表保持一致；关闭后跳过整理，直接翻译。
  - **X-Ray（人物与专名注释）（`xray.enabled`，默认关闭）**：按需开启，提供两种模式：
    - **维基考据（`xray.mode = "wikidata"`，默认）**：适合文史与非虚构书籍，查维基数据补全人物生卒与简介，自动跳过常见人物与书名主角。
    - **仅依本书内容（`xray.mode = "document"`）**：适合原创小说或结构较混乱的自作文稿，完全不查外部维基、不做常识过滤，直接从正文整理原创角色、绰号、势力与设定；支持在**防剧透（默认，仅按初登场章节写简介）**与**全书汇总（跨章理清人物关系）**之间切换，并在书末索引中列出别名与全书出场章节跳转。
- **维基数据查名与本地缓存（`wikidata.py`）**：通过 `httpx` 查询跨语言译名、生卒年和简介，查询结果缓存到系统用户缓存目录的 SQLite 中，避免重复请求。
- **重名人物区分与译名确认（`disambiguate.py`）**：自动按姓氏归类可能重名的人物，标记出来交给高阶模型或人工核对；支持导出 `entities.yaml` 手动编辑后重新导入确认。
- **克制的正文标注（开启 X-Ray 后生效）**：自动跳过常见人物、国家及书名主角本身（例如传记主角仅保留在译名表中，不在正文里反复解释），只在生僻人物或专有名词首次出现时直接用虚线框出，减少阅读干扰。

### 3. 分批翻译与单章重跑（`src/folio/translate/`）
- **命令行直连模型（`llm_router.py`）**：支持 OpenAI 兼容接口与 Google GenAI / Vertex 接口，按各步骤配置的模型和推理强度调用。
- **防漏段与按表译名（`batch_runner.py`）**：按章切成约 1500–2500 字的小批次，每段带 `[P0001]` 编号，并只附带本批正文实际出现过的译名词条；提交时自动检查段号是否完整、已确认译名是否全部遵守，失败时自动缩小批次重试（最多 2 次），遇到 401/403 等鉴权错误立即停止。
- **单章重译**：每条记录保留所用模型与推理强度，可通过 `--chapter <n>`、`--only-failed` 与 `--override translate=<model>:<effort>` 单独重译某一章或失败段落，不影响其余章节。

### 4. 生成标准 EPUB 3 与格式检查（`src/folio/emit/` & `validators.py`）
- 使用 `jinja2` + `lxml` + 标准库 `zipfile` 生成标准横排 EPUB 3，**不内嵌字体**，由阅读器决定字体显示。
- 脚注角标（`.fn-btn`）与可选的 X-Ray 标注（`.xray-btn`）均采用符合 EPUB 3 规范的 `<a>` 链接，放大点击热区、适配日间/护眼/夜间模式，每条注释末尾均带返回正文链接。
- 全书只保留一份标准目录 `nav.xhtml`（默认不插入正文书脊，需要时可加 `--inline-toc`）；内置检查器会核验链接完整性、无旧目录页残留、无内嵌字体以及样式兼容夜间模式。

### 5. 阅读器实测与视觉检查（`src/folio/qa/`）
- 基于 **`foliate-js`**（MIT）与 **Playwright (`playwright-core`)**（Apache-2.0）在后台无头运行，复用本机已安装的 Chrome 或 Edge，运行环境按需缓存在用户缓存目录中。
- 先跑内置格式检查和本机 `epubcheck`（若已安装），随后分别在手机（`390×844`）和平板（`768×1024`）尺寸下实测封面、目录跳转、连续翻页（排查溢出、空白页、破图、裁切和残留旧目录）、脚注与 X-Ray 弹窗点击、日间/护眼/夜间主题及 `1.35×` 大字号，并输出报告和截图至 `<workspace>/.book_build/<slug>/qa/`。
- 关键页面截图会按 **每批 ≤8 张** 分组，方便交给视觉模型做最终排版复核。

### 6. Google Antigravity 插件：Folio（`antigravity/`）
- **FastMCP 服务（`src/folio/mcp_server.py`）**：提供 10 个面向模型的任务工具（导入、版面预览、OCR、分批读写、查名、打开 Folio、生成 EPUB、阅读效果检查与复核写入）以及 6 个界面直连工具（读写配置、查看书籍、确认裁切与编辑译名表）。
- **单文件内置界面（`antigravity/ui/workbench.html`）**：打包 `@modelcontextprotocol/ext-apps`，无需额外起端口，在 Antigravity 右侧辅助栏 `+` 菜单中显示为 **Folio**，包含 3 个标签页：
  - **模型与功能**：省流 / 均衡 / 精修三档预设、独立可选功能开关（统一译名表 / X-Ray（人物与专名注释）），以及按步骤自定义模型与推理强度。
  - **阅读样式**：随 X-Ray 开关与模式实时联动的日间/护眼/夜间预览，支持切换「维基考据」与「仅依本书内容（原创小说/文档）」模式，以及防剧透/全书汇总、书末索引和标注间隔设置。
  - **译名表**：按重名组列出待核对词条，支持修改译名、合并重复项、拆分重名人物、单条关闭 X-Ray 弹窗与一键确认。
  - `status_card.html`：对话内嵌进度摘要卡片。
- **分工与指令模板**：`antigravity/agents/` 下按模型档位划分 5 个执行子代理，`antigravity/prompts/` 存放各步骤说明，`antigravity/skills/folio/SKILL.md` 按解析后的配置自动调度。

---

## 安装方法

### 环境要求
- **Python 3.11+**
- **[uv](https://docs.astral.sh/uv/)**（推荐用于依赖同步与全局/沙盒命令运行）
- **本地离线 OCR**：已内置 `rapidocr` 核心依赖，按需下载官方 Apache-2.0 `PP-OCRv6 medium` ONNX 权重至用户缓存目录（亦可选兼容 `rapidocr-lite`，仍强制禁用 `models/lite`）。

### 方式一：独立 CLI 安装

```bash
# 1. 克隆仓库
git clone <your-repo-url> folio
cd folio

# 2. 同步虚拟环境依赖
uv sync

# 3. 验证 CLI 可用
uv run folio config resolve
```

如需在任意工作区直接调用 `folio` / `folio-mcp` 命令，可执行可编辑全局安装：

```bash
uv tool install --editable .
```

### 方式二：安装为 Google Antigravity 插件

Antigravity 会自动扫描用户插件目录（Windows：`%USERPROFILE%\.gemini\config\plugins\`；macOS / Linux：`~/.gemini/config/plugins/`）或工作区 `.agents/plugins/` 目录。

> **重要提示**：仓库内 `antigravity/mcp_config.json` 默认通过 `uv run --project "${PLUGIN_ROOT}/.." folio-mcp` 启动服务端。若将 `antigravity/` 单独复制到用户插件目录，`..` 将不再指向仓库根目录，请按以下任一方式配置以确保 MCP 服务端可正常拉起：

#### 推荐做法 A：先安装全局工具，再复制插件包（跨平台最稳定）

1. 在仓库根目录全局安装 `folio`：
   ```bash
   uv tool install --editable .
   ```
2. 将 `antigravity/` 复制到 Antigravity 用户插件目录：
   - **Windows (PowerShell)**：
     ```powershell
     New-Item -ItemType Directory -Force "$env:USERPROFILE\.gemini\config\plugins\folio" | Out-Null
     Copy-Item -Recurse -Force ".\antigravity\*" "$env:USERPROFILE\.gemini\config\plugins\folio\"
     ```
   - **macOS / Linux**：
     ```bash
     mkdir -p ~/.gemini/config/plugins/folio
     cp -R ./antigravity/. ~/.gemini/config/plugins/folio/
     ```
3. 将 `~/.gemini/config/plugins/folio/mcp_config.json` 中的 `command`/`args` 修改为直接调用已安装的 `folio-mcp`（或把 `--project` 改为本机仓库的绝对路径）：
   ```json
   {
     "mcpServers": {
       "folio": {
         "command": "folio-mcp",
         "args": [],
         "env": {
           "FOLIO_UI_DIR": "${PLUGIN_ROOT}/ui"
         }
       }
     }
   }
   ```
4. 打开 Antigravity 的 **Customizations / Plugins** 页面，找到 `folio` 并确认启用（如刚新建目录未即时刷新，重启客户端或刷新插件列表即可生效）。

#### 做法 B：在本地开发仓库内直接指定绝对项目路径

若希望直接保持 `uv run --project` 运行而不全局安装，可按上述步骤复制 `antigravity/` 后，将 `mcp_config.json` 中的 `"${PLUGIN_ROOT}/.."` 替换为本机 `folio` 仓库根目录绝对路径（例如 `"C:/Users/<you>/folio"`）。

> **开发与热更新提示**：
> 1. 即使使用 `uv tool install --editable .`，Antigravity 启动的常驻 `folio-mcp` 进程也**不会自动热重载**修改后的 Python 源码（工具返回中会附带 `dev_warning` 提醒），改动 `src/folio/` 后请重启 MCP 服务使其生效。
> 2. 用户插件目录 `~/.gemini/config/plugins/folio` 为独立目录拷贝，改动 `antigravity/` 下的 Agent / Prompt / Skill / UI 后，请运行 `folio dev sync-plugin` 安全同步（保留本地 `mcp_config.json`）并刷新插件。

---

## 快速上手

### 1. CLI 常用命令

```bash
# 查看当前合并后的分层配置与 7 个槽位路由
uv run folio config resolve --preset balanced

# 接入现成 EPUB 或数字 PDF 到 <workspace>/.book_build/<slug>/book.sqlite
uv run folio ingest ./input.epub --workspace . --slug my-book

# 扫描版 PDF 抽样、红框验收、多进程断点续跑 OCR 与几何结构重建（支持合集页段截取）
uv run folio scan sample ./scan.pdf --out ./samples --count 8 --pages "15-120,201-210"
uv run folio scan preview-crop ./scan.pdf --spec ./crop_spec.json --out ./previews --pages "15-120,201-210"
uv run folio scan ocr my-book --workspace . --pages "15-120,201-210" --replace-scope
uv run folio scan reconstruct my-book --workspace .

# 复用已有错序中文 MD 译文：与有序扫描骨架对齐并回灌纠偏结果
uv run folio align prepare my-book ./old_translation.md --workspace .
uv run folio align apply my-book --workspace .

# 为已翻译书籍无损补回插图（不改动 translated_text），再直接重编译
uv run folio illustrations backfill my-book --workspace .

# 编译标准横排 EPUB 3（X-Ray 默认关闭；通过 --xray 或 --xray-mode document 按需开启）
uv run folio emit my-book --workspace . --out ./output.epub
uv run folio emit my-book --workspace . --out ./output_xray.epub --xray
uv run folio emit my-novel --workspace . --out ./novel_xray.epub --xray --xray-mode document
uv run folio validate ./output.epub

# 模拟读者 QA（foliate-js + Playwright 后台无头双视口实测 + epubcheck）
uv run folio qa setup
uv run folio qa run my-book --workspace .

# 同步仓库 antigravity/ 插件资产到本机插件目录（保留 mcp_config.json）
uv run folio dev sync-plugin
```

### 2. 在 Antigravity 中使用插件

启用插件后，在放有原书文件的目录里直接对话即可：
- “帮我重新排版这本 EPUB，优化脚注点击体验”
- “先看看这本扫描版 PDF 的版面，确认裁切范围”
- “打开 Folio 调整模型设置或核对译名表”

---

## 配置与模型设置

配置按以下优先级合并：`内置默认` → `~/.config/folio/config.toml` → `<workspace>/folio.toml` → CLI `--override`。

### 预设方案与 7 个步骤
提供 `eco`（省流）、`balanced`（均衡，默认）、`max`（精修）三档预设，也可为每个步骤单独指定 `模型:强度`（`none`/`low`/`medium`/`high`/`extra`）或设为 `off`：

| 步骤 | 用途 |
| :--- | :--- |
| `layout_scout` | 查看扫描样页，确定裁切范围并生成 `crop_spec.json` |
| `ocr_fallback` | 核对扫描裁切框，重新识别 OCR 置信度偏低的模糊文字 |
| `clean_patch` | 合并跨页断行、去除残留页眉页码（只改结构，不改正文） |
| `entity_extract` | 提取人名、地名、机构与专有名词 |
| `entity_arbiter` | 区分书中的同姓或重名人物 |
| `translate` | 分批翻译正文（开启统一译名表时严格按表翻译） |
| `xray_cards` | 为生僻人物与专名撰写简短背景说明（开启 X-Ray 后生效） |

示例 `<workspace>/folio.toml`：

```toml
preset = "balanced"

[slots]
translate = "gemini-4-neon:medium"
ocr_fallback = "off"

[llm]
provider = "auto" # auto | openai | google_genai | vertex
openai_base_url = "https://api.openai.com/v1"
openai_api_key_env = "OPENAI_API_KEY"
google_api_key_env = "GEMINI_API_KEY"

[ocr]
dpi = 300
confidence_threshold = 0.78

[translate]
glossary_enabled = true

[xray]
enabled = false # 默认关闭，按需开启 X-Ray（人物与专名注释）
mode = "wikidata" # wikidata（维基考据） | document（仅依本书内容，适合原创小说）
spoiler_free = true # 仅 document 模式生效：true=防剧透（初登场）| false=全书汇总

[emit]
inline_toc = false
include_xray_index = true
```

---

## 项目目录结构

```text
folio/
├── LICENSE                   # MIT 开源协议
├── AGENTS.md                 # 工程规约与代码约束
├── pyproject.toml            # uv / Python 3.11+ 工程与命令入口配置
├── src/folio/
│   ├── cli.py                # Typer CLI 入口 (`folio`)
│   ├── mcp_server.py         # FastMCP 服务端与内置界面 (`folio-mcp`)
│   ├── core/                 # 分层配置、SQLite 中间库、数据结构、格式检查与模型路由
│   ├── ingest/               # EPUB / 文字 PDF / 扫描 PDF / PP-OCRv6 / 插图与结构清洗
│   ├── align/                # 已有错序 Markdown 译文对齐与修复
│   ├── xray/                 # 维基数据缓存、重名区分、YAML 译名表与分批协议
│   ├── translate/            # 分批翻译与自动缩小批次重试
│   ├── emit/                 # EPUB 3 生成器与模板
│   └── qa/                   # foliate-js (MIT) + Playwright (Apache-2.0) 阅读器实测
└── antigravity/              # Google Antigravity 插件包
    ├── plugin.json           # 插件清单
    ├── mcp_config.json       # MCP 启动配置
    ├── agents/               # 5 档执行子代理
    ├── prompts/              # 8 份各步骤说明模板
    ├── skills/folio/SKILL.md # 主控调度技能
    └── ui/                   # 单文件内置界面 (settings / workbench / status_card)
```

---

## 许可协议与依赖红线

- 本项目主仓采用 **MIT License**（见 [LICENSE](LICENSE)）。
- 直接核心依赖均为 **MIT / Apache-2.0 / BSD / PSF** 宽松协议（全栈 0 GPL/AGPL/LGPL/SSPL/OpenRAIL-M；部分网络工具传递依赖如 `certifi` 采用与 MIT 兼容的文件级弱著佐权 MPL-2.0 协议）：
  - 使用 `pdfplumber`（MIT）+ `pypdfium2`（Apache-2.0/BSD），**不引入** `PyMuPDF`（AGPL-3.0）。
  - 使用 `jinja2` + `lxml` + `zipfile` 自建输出层，**不引入** `ebooklib`。
  - 本地 OCR 强制仅加载 Paddle 官方 Apache-2.0 `PP-OCRv6 medium` ONNX 权重，代码层禁止加载 `models/lite`（修改版 OpenRAIL-M）。
  - 成品 EPUB **不内嵌字体**，运行时产物统一写入 `<workspace>/.book_build/<book_slug>/`，缓存与权重写入系统用户缓存目录（`platformdirs.user_cache_dir("folio")`）。

---

## 代码检查与测试

```bash
uv run ruff check .
uv run pytest
```
