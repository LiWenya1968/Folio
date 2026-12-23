"""Deterministic builder for the Milestone 1 synthetic acceptance EPUB fixture.

Contains:
  - A dead print-book TOC page (unclickable with dot-leader page numbers)
  - A duplicate generated inline TOC page
  - Traditional `<sup>` footnotes (both `<sup><a>` and `<a><sup>`)
  - 6 chapters with two same-surname historical figures in distinct contexts
    (Benito Mussolini in political context & Arnaldo Mussolini in newspaper context),
    plus repeated mentions across chapters 1..5 to test restrained X-Ray injection.
"""

from __future__ import annotations

import zipfile
from pathlib import Path

CONTAINER_XML = """<?xml version="1.0" encoding="UTF-8"?>
<container version="1.0" xmlns="urn:oasis:names:tc:opendocument:xmlns:container">
  <rootfiles>
    <rootfile full-path="OEBPS/content.opf" media-type="application/oebps-package+xml"/>
  </rootfiles>
</container>
"""

CONTENT_OPF = """<?xml version="1.0" encoding="UTF-8"?>
<package xmlns="http://www.idpf.org/2007/opf"
         xmlns:dc="http://purl.org/dc/elements/1.1/"
         version="2.0"
         unique-identifier="bookid">
  <metadata>
    <dc:title>墨索里尼家族与意大利报业史（合成样本）</dc:title>
    <dc:creator>测试作者</dc:creator>
    <dc:language>zh</dc:language>
    <dc:identifier id="bookid">urn:uuid:11111111-2222-3333-4444-555555555555</dc:identifier>
  </metadata>
  <manifest>
    <item id="dead_toc" href="00_dead_toc.xhtml" media-type="application/xhtml+xml"/>
    <item id="ch1" href="01_ch1.xhtml" media-type="application/xhtml+xml"/>
    <item id="ch2" href="02_ch2.xhtml" media-type="application/xhtml+xml"/>
    <item id="ch3" href="03_ch3.xhtml" media-type="application/xhtml+xml"/>
    <item id="ch4" href="04_ch4.xhtml" media-type="application/xhtml+xml"/>
    <item id="ch5" href="05_ch5.xhtml" media-type="application/xhtml+xml"/>
    <item id="ch6" href="06_ch6.xhtml" media-type="application/xhtml+xml"/>
  </manifest>
  <spine>
    <itemref idref="dead_toc"/>
    <itemref idref="ch1"/>
    <itemref idref="ch2"/>
    <itemref idref="ch3"/>
    <itemref idref="ch4"/>
    <itemref idref="ch5"/>
    <itemref idref="ch6"/>
  </spine>
</package>
"""

DEAD_TOC_XHTML = """<?xml version="1.0" encoding="UTF-8"?>
<html xmlns="http://www.w3.org/1999/xhtml" xml:lang="zh" lang="zh">
<head><title>目录</title></head>
<body>
  <h1>目录</h1>
  <p>第一章 罗马进军与政权确立 ............ 1</p>
  <p>第二章 意大利人民报的编辑室 ............ 19</p>
  <p>第三章 宣传机器与视觉符号 ............ 37</p>
  <p>第四章 地方巡游与大众仪式 ............ 55</p>
  <p>第五章 帝国梦与历史转折 ............ 73</p>
  <p>第六章 战后记忆与史学反思 ............ 91</p>
</body>
</html>
"""

CH1_XHTML = """<?xml version="1.0" encoding="UTF-8"?>
<html xmlns="http://www.w3.org/1999/xhtml" xml:lang="zh" lang="zh">
<head><title>第一章 罗马进军与政权确立</title></head>
<body>
  <h1>第一章 罗马进军与政权确立</h1>
  <p>1922年秋，贝尼托·墨索里尼领导法西斯党发动罗马进军，随后出任意大利王国首相。
  <sup><a href="#fn1">1</a></sup></p>
  <p>在此后的政权巩固期，朱塞佩·加里波第留下的民族英雄传统常被官方宣传征用。
  <a href="#fn2"><sup>2</sup></a></p>
  <div class="footnotes">
    <p id="fn1">1. 参见《意大利现代史档案》，第12页。</p>
    <p id="fn2">2. 加里波第在19世纪统一运动中享有极高威望。</p>
  </div>
</body>
</html>
"""

CH2_XHTML = """<?xml version="1.0" encoding="UTF-8"?>
<html xmlns="http://www.w3.org/1999/xhtml" xml:lang="zh" lang="zh">
<head><title>第二章 意大利人民报的编辑室</title></head>
<body>
  <h1>第二章 意大利人民报的编辑室</h1>
  <p>在米兰的《意大利人民报》编辑室里，阿纳尔多·墨索里尼接过了总编辑职责，负责协调报社社论与出版事务。</p>
  <p>当晚，墨索里尼在编辑部审阅次日头版社论，并要求记者压缩冗长报道。</p>
  <p>与此同时，贝尼托·墨索里尼在罗马议会发表演说，强调国家纪律。</p>
</body>
</html>
"""

CH3_XHTML = """<?xml version="1.0" encoding="UTF-8"?>
<html xmlns="http://www.w3.org/1999/xhtml" xml:lang="zh" lang="zh">
<head><title>第三章 宣传机器与视觉符号</title></head>
<body>
  <h1>第三章 宣传机器与视觉符号</h1>
  <p>1926年前后，围绕贝尼托·墨索里尼的肖像画与明信片在全国广泛流传。</p>
</body>
</html>
"""

CH4_XHTML = """<?xml version="1.0" encoding="UTF-8"?>
<html xmlns="http://www.w3.org/1999/xhtml" xml:lang="zh" lang="zh">
<head><title>第四章 地方巡游与大众仪式</title></head>
<body>
  <h1>第四章 地方巡游与大众仪式</h1>
  <p>在北方工业城市的广场集会上，贝尼托·墨索里尼多次检阅地方组织。</p>
</body>
</html>
"""

CH5_XHTML = """<?xml version="1.0" encoding="UTF-8"?>
<html xmlns="http://www.w3.org/1999/xhtml" xml:lang="zh" lang="zh">
<head><title>第五章 帝国梦与历史转折</title></head>
<body>
  <h1>第五章 帝国梦与历史转折</h1>
  <p>经历多年间隔后，第五章再次聚焦贝尼托·墨索里尼在1935年后的对外扩张政策。
  <sup><a href="#fn3">3</a></sup></p>
  <div class="footnotes">
    <p id="fn3">3. 1935年东非危机标志着政权外交路线剧变。</p>
  </div>
</body>
</html>
"""

CH6_XHTML = """<?xml version="1.0" encoding="UTF-8"?>
<html xmlns="http://www.w3.org/1999/xhtml" xml:lang="zh" lang="zh">
<head><title>第六章 战后记忆与史学反思</title></head>
<body>
  <h1>第六章 战后记忆与史学反思</h1>
  <p>战后史学家回顾阿纳尔多·墨索里尼主持报刊时期的文本，重新评估媒介在个人崇拜中的作用。</p>
</body>
</html>
"""


def build_synthetic_epub(output_path: Path) -> Path:
    """Write the deterministic synthetic acceptance EPUB fixture."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(output_path, "w") as zf:
        zf.writestr("mimetype", b"application/epub+zip", compress_type=zipfile.ZIP_STORED)
        zf.writestr("META-INF/container.xml", CONTAINER_XML.encode("utf-8"))
        zf.writestr("OEBPS/content.opf", CONTENT_OPF.encode("utf-8"))
        zf.writestr("OEBPS/00_dead_toc.xhtml", DEAD_TOC_XHTML.encode("utf-8"))
        zf.writestr("OEBPS/01_ch1.xhtml", CH1_XHTML.encode("utf-8"))
        zf.writestr("OEBPS/02_ch2.xhtml", CH2_XHTML.encode("utf-8"))
        zf.writestr("OEBPS/03_ch3.xhtml", CH3_XHTML.encode("utf-8"))
        zf.writestr("OEBPS/04_ch4.xhtml", CH4_XHTML.encode("utf-8"))
        zf.writestr("OEBPS/05_ch5.xhtml", CH5_XHTML.encode("utf-8"))
        zf.writestr("OEBPS/06_ch6.xhtml", CH6_XHTML.encode("utf-8"))
    return output_path


if __name__ == "__main__":
    out = Path(__file__).parent / "synthetic_sample.epub"
    build_synthetic_epub(out)
    print(f"Wrote {out}")
