"""Notability & household-name filtering for restrained X-Ray annotations.

Household-name historical figures and universal places (e.g., Mansa Musa,
Napoleon, Julius Caesar, Egypt, Rome, or the book's own title protagonist) should
still remain in SQLite/entities.yaml for terminology-locked translation when needed,
but should NOT clutter the reader's screen with elementary-school-level X-Ray popups.
"""

from __future__ import annotations

import re

from folio.core.ir import EntityRecord
from folio.core.validators import trigger_matches_text

# Curated universal household-name QIDs (world-famous leaders, thinkers, countries, capitals).
HOUSEHOLD_QIDS: frozenset[str] = frozenset(
    {
        "Q18779",  # Mansa Musa
        "Q23559",  # Benito Mussolini
        "Q352",  # Adolf Hitler
        "Q517",  # Napoleon Bonaparte
        "Q855",  # Joseph Stalin
        "Q8016",  # Winston Churchill
        "Q8007",  # Franklin D. Roosevelt
        "Q1394",  # Vladimir Lenin
        "Q9061",  # Karl Marx
        "Q34787",  # Friedrich Engels
        "Q1048",  # Julius Caesar
        "Q868",  # Aristotle
        "Q859",  # Plato
        "Q913",  # Socrates
        "Q692",  # William Shakespeare
        "Q762",  # Leonardo da Vinci
        "Q937",  # Albert Einstein
        "Q935",  # Isaac Newton
        "Q1035",  # Charles Darwin
        "Q23",  # George Washington
        "Q91",  # Abraham Lincoln
        "Q5816",  # Mao Zedong
        "Q4604",  # Confucius
        "Q7192",  # Qin Shi Huang
        "Q302",  # Jesus
        "Q9458",  # Muhammad
        "Q9441",  # Gautama Buddha
        "Q38",  # Italy
        "Q220",  # Rome
        "Q142",  # France
        "Q90",  # Paris
        "Q183",  # Germany
        "Q64",  # Berlin
        "Q145",  # United Kingdom
        "Q84",  # London
        "Q30",  # United States
        "Q60",  # New York City
        "Q148",  # China
        "Q956",  # Beijing
        "Q17",  # Japan
        "Q1490",  # Tokyo
        "Q159",  # Russia
        "Q15180",  # Soviet Union
        "Q46",  # Europe
        "Q48",  # Asia
    }
)

# Exact normalized surface forms (lowercase, stripped) of universal household figures/places.
# Note: matched ONLY as exact normalized names (never substrings), so lesser-known relatives
# like "苏莱曼·凯塔" (Suleyman Keita) are NOT falsely excluded.
HOUSEHOLD_NAMES: frozenset[str] = frozenset(
    {
        # Figures (ZH + EN)
        "曼萨·穆萨",
        "曼萨·穆萨·凯塔",
        "mansa musa",
        "mansa musa keita",
        "墨索里尼",
        "贝尼托·墨索里尼",
        "mussolini",
        "benito mussolini",
        "希特勒",
        "阿道夫·希特勒",
        "hitler",
        "adolf hitler",
        "拿破仑",
        "拿破仑·波拿巴",
        "napoleon",
        "napoleon bonaparte",
        "斯大林",
        "约瑟夫·斯大林",
        "stalin",
        "joseph stalin",
        "丘吉尔",
        "温斯顿·丘吉尔",
        "churchill",
        "winston churchill",
        "罗斯福",
        "富兰克林·罗斯福",
        "roosevelt",
        "franklin d. roosevelt",
        "franklin roosevelt",
        "列宁",
        "弗拉基米尔·列宁",
        "lenin",
        "vladimir lenin",
        "马克思",
        "卡尔·马克思",
        "marx",
        "karl marx",
        "恩格斯",
        "弗里德里希·恩格斯",
        "engels",
        "friedrich engels",
        "凯撒",
        "尤利乌斯·凯撒",
        "caesar",
        "julius caesar",
        "亚里士多德",
        "aristotle",
        "柏拉图",
        "plato",
        "苏格拉底",
        "socrates",
        "莎士比亚",
        "威廉·莎士比亚",
        "shakespeare",
        "william shakespeare",
        "达·芬奇",
        "达芬奇",
        "leonardo da vinci",
        "爱因斯坦",
        "阿尔伯特·爱因斯坦",
        "einstein",
        "albert einstein",
        "牛顿",
        "艾萨克·牛顿",
        "newton",
        "isaac newton",
        "达尔文",
        "查尔斯·达尔文",
        "darwin",
        "charles darwin",
        "华盛顿",
        "乔治·华盛顿",
        "george washington",
        "林肯",
        "亚伯拉罕·林肯",
        "abraham lincoln",
        "毛泽东",
        "mao zedong",
        "孔子",
        "confucius",
        "秦始皇",
        "qin shi huang",
        "耶稣",
        "jesus",
        "jesus christ",
        "穆罕默德",
        "muhammad",
        "释迦牟尼",
        "buddha",
        # Universal countries, continents, and major world capitals
        "中国",
        "china",
        "美国",
        "united states",
        "usa",
        "u.s.a.",
        "英国",
        "britain",
        "united kingdom",
        "england",
        "法国",
        "france",
        "德国",
        "germany",
        "意大利",
        "italy",
        "日本",
        "japan",
        "俄国",
        "俄罗斯",
        "苏联",
        "russia",
        "soviet union",
        "罗马",
        "rome",
        "巴黎",
        "paris",
        "伦敦",
        "london",
        "柏林",
        "berlin",
        "东京",
        "tokyo",
        "北京",
        "beijing",
        "纽约",
        "new york",
        "欧洲",
        "europe",
        "亚洲",
        "asia",
    }
)

_WS_RE = re.compile(r"\s+")


def _norm(text: str) -> str:
    return _WS_RE.sub(" ", text.strip()).lower()


def is_common_knowledge_entity(
    ent: EntityRecord,
    *,
    book_title: str = "",
    sitelinks_threshold: int = 80,
) -> bool:
    """Return True if an entity is too universally known to merit an X-Ray popup.

    Checks (in order):
      1. Explicit `ent.skip_xray` flag.
      2. Wikidata QID in `HOUSEHOLD_QIDS`.
      3. Wikidata Wikipedia sitelink count >= `sitelinks_threshold` (when threshold > 0).
      4. Exact normalized `canonical_name` or `source_name` in `HOUSEHOLD_NAMES`.
      5. Exact `canonical_name` or `source_name` (`len >= 2`) appearing verbatim in `book_title`
         (a book's own title protagonist does not need an X-Ray explainer).
    """
    if ent.skip_xray:
        return True

    qid = ent.wikidata_qid.strip().upper()
    if qid and qid in HOUSEHOLD_QIDS:
        return True

    if sitelinks_threshold > 0 and ent.sitelinks_count >= sitelinks_threshold:
        return True

    canon_norm = _norm(ent.canonical_name)
    src_norm = _norm(ent.source_name)
    if canon_norm in HOUSEHOLD_NAMES or (src_norm and src_norm in HOUSEHOLD_NAMES):
        return True

    if book_title.strip():
        for raw_cand in (ent.canonical_name.strip(), ent.source_name.strip()):
            if len(raw_cand) >= 2 and trigger_matches_text(raw_cand, book_title) is not None:
                return True

    return False
