# folio 项目工程规约

## 1. 目标与边界
`folio` 是一个纯宽松开源协议的文史电子书编译工具与 Antigravity 插件：以本地 SQLite (`BookIR`) 为唯一状态总线，支持从现成 EPUB、数字 PDF 或扫描 PDF 提取内容，经权威译名锚定、术语锁定翻译与静态 X-Ray 编排后，输出触屏友好的标准横排 EPUB 3。

## 2. 依赖与协议红线
- 主仓协议为 **MIT**；全栈直接与间接核心依赖仅选用 **MIT / Apache-2.0 / BSD / PSF**。
- 明确排除以下组件（原因均为协议不兼容或历史架构问题）：
  - `PyMuPDF`（AGPL-3.0）→ 使用 `pdfplumber`（MIT）解析数字 PDF，`pypdfium2`（Apache-2.0/BSD）渲染图像。
  - `ebooklib`（EPUB 3 语义支持不完整）→ 使用 `jinja2` + `lxml` + 标准库 `zipfile` 自建输出层。
  - `RapidOCRLite` 附带的 `models/lite`（修改版 OpenRAIL-M）→ 仅加载 Paddle 官方 Apache-2.0 协议的 `PP-OCRv6 medium` ONNX 权重。
- 成品 EPUB **不内嵌任何字体**，字体渲染交由阅读器本机决定。

## 3. 核心数据契约（唯一总线）
- 所有阶段的数据流转与断点续传统一落盘到 `<workspace>/.book_build/<book_slug>/book.sqlite`（SQLite WAL 模式），4 张核心表为：`books`、`ocr_blocks`、`ir_nodes`、`entities`。
- `ocr_blocks`、`ir_nodes`、`entities` 均记录 `model_used` 与 `effort_used`，支持按章或按槽位覆写参数做局部重跑。
- 插件安装目录视为只读：运行时产物写入工作区 `.book_build/`，OCR 权重与 Wikidata 共享缓存写入系统用户缓存目录（如 `platformdirs.user_cache_dir("folio")`）。

## 4. 不可协商的确定性护栏（由 `validators.py` 强制执行）
1. **清洗零篡改**：清洗阶段模型仅输出结构化补丁（`MERGE` / `SPLIT` / `DROP_NOISE` / `LINK_FOOTNOTE`），不回写正文；脚本执行补丁后做字符级 Diff，除空白符、换行及显式剔除的噪声外，正文字符差异必须为 0。
2. **翻译防截断与锁译**：翻译批次按 `node_id` 锚点输入输出，校验输入与输出段号集合完全一致，且命中 `entities.yaml` 中已锁定词条的译名遵守率达 100%；未通过直接拒收并触发缩批重试。
3. **触屏友好注释**：原注与 X-Ray 均编译为带 `epub:type="noteref"` 与 `role="doc-noteref"` 的 `<a>` 胶囊按钮（`.fn-btn` 双主题高对比实底白框胶囊或 `currentColor`/`inherit`，`.xray-btn` 严格使用 `currentColor`/`inherit` 虚线框），不使用 `<sup>` 包裹，不使用 `<button>`；章末 `<aside epub:type="footnote">` 均附回跳按钮。
4. **目录唯一且可点击**：提取并剥离前页不可点击的纸书死目录；`manifest` 中仅存在 1 份 `nav.xhtml`（`properties="nav"`），默认不加入 `<spine>`（仅在显式开启 `--inline-toc` 时加入一次）；所有内部锚点与目录链接死链数为 0。

## 5. 目录、配置与模型路由
- 工具链统一使用 `uv` + Python 3.11+。
- 源码放 `src/folio/`，测试与样本放 `tests/`，测试代码与临时调试脚本不混入 `src/`。
- 配置优先级：`内置默认` → `~/.config/folio/config.toml` → `<workspace>/folio.toml` → CLI `--override`（安全策略：不可信工作区 `folio.toml` 禁止覆写宿主可执行路径、缓存路径与 LLM API 端点/密钥环境变量，须在全局配置或 CLI `--override` 中设置）。支持三档纯模型预设（`eco` / `balanced` / `max`）、两级独立可选功能开关（`translate.glossary_enabled` 术语锁译默认开启、`xray.enabled` X-Ray 弹窗与书尾索引默认关闭），以及 7 个独立功能槽位（`layout_scout` / `ocr_fallback` / `clean_patch` / `entity_extract` / `entity_arbiter` / `translate` / `xray_cards`）按 `模型:强度` 或 `off` 逐项覆写。

## 6. 阶段验收基线
每完成一个里程碑，必须实际执行并通过以下检查后才汇报完成：
1. `uv run ruff check .` 退出码为 0。
2. `uv run pytest` 全部通过（覆盖核心契约与回归用例，不造无意义 mock 凑数量）。
3. 涉及 EPUB 输出时，通过内置 `validators.py` 全部断言；若本机存在 `epubcheck`，同时验证 0 Error。