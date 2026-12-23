"""1-based page-range parsing, exclusion, and formatting helpers for anthology PDFs."""

from __future__ import annotations

from collections.abc import Sequence


def parse_page_range_spec(spec: str, *, total_pages: int | None = None) -> set[int]:
    """Parse a 1-based page range string like `'15-120, 201-210'` into 0-based page indices.

    Supports single pages (`'5'`), closed ranges (`'15-120'`), open-ended ranges (`'200-'` when
    `total_pages` is provided, or `'-10'`), and `'all'` / `'*'`.
    """
    cleaned = spec.strip()
    if not cleaned:
        return set()

    if cleaned.lower() in {"all", "*"}:
        if total_pages is None:
            raise ValueError("total_pages is required when parsing 'all' page range")
        return set(range(max(0, total_pages)))

    indices: set[int] = set()
    for raw_token in cleaned.replace("，", ",").replace(";", ",").split(","):
        token = raw_token.strip()
        if not token:
            continue
        if "-" in token:
            parts = token.split("-", 1)
            start_s = parts[0].strip()
            end_s = parts[1].strip()
            if not start_s and not end_s:
                raise ValueError(f"Invalid empty page range token: {token!r}")
            start_1 = int(start_s) if start_s else 1
            if end_s:
                end_1 = int(end_s)
            else:
                if total_pages is None:
                    raise ValueError(
                        f"Open-ended page range {token!r} requires total_pages to be known"
                    )
                end_1 = total_pages
            if start_1 < 1 or end_1 < 1:
                raise ValueError(f"Page numbers must be >= 1, got {token!r}")
            if end_1 < start_1:
                raise ValueError(f"Invalid reversed page range: {token!r}")
            upper = min(end_1, total_pages) if total_pages is not None else end_1
            if total_pages is None and (upper - start_1) > 100_000:
                raise ValueError(f"Page range {token!r} exceeds maximum unbounded span (100000)")
            if total_pages is None or start_1 <= total_pages:
                for p1 in range(start_1, upper + 1):
                    indices.add(p1 - 1)
        else:
            p1 = int(token)
            if p1 < 1:
                raise ValueError(f"Page numbers must be >= 1, got {token!r}")
            if total_pages is None or p1 <= total_pages:
                indices.add(p1 - 1)

    return indices


def page_num_in_ranges(page_num: int, spec: str, *, total_pages: int | None = None) -> bool:
    """Return True if 1-based `page_num` matches `spec` without materializing huge ranges."""
    if page_num < 1:
        return False
    cleaned = spec.strip()
    if not cleaned:
        return False
    if cleaned.lower() in {"all", "*"}:
        return total_pages is None or page_num <= total_pages

    for raw_token in cleaned.replace("，", ",").replace(";", ",").split(","):
        token = raw_token.strip()
        if not token:
            continue
        if "-" in token:
            start_s, end_s = token.split("-", 1)
            start_clean = start_s.strip()
            end_clean = end_s.strip()
            if not start_clean and not end_clean:
                raise ValueError(f"Invalid empty page range token: {token!r}")
            start_1 = int(start_clean) if start_clean else 1
            end_1 = int(end_clean) if end_clean else (total_pages or 10**9)
            if start_1 < 1 or end_1 < 1:
                raise ValueError(f"Page numbers must be >= 1, got {token!r}")
            if end_1 < start_1:
                raise ValueError(f"Invalid reversed page range: {token!r}")
            if start_1 <= page_num <= end_1:
                return True
        else:
            p1 = int(token)
            if p1 < 1:
                raise ValueError(f"Page numbers must be >= 1, got {token!r}")
            if p1 == page_num:
                return True
    return False


def resolve_target_pages(
    total_pages: int,
    *,
    page_indices: Sequence[int] | None = None,
    page_ranges: str | None = None,
    exclude_pages: str | None = None,
) -> list[int]:
    """Resolve final sorted 0-based page indices from optional ranges, indices, and exclusions."""
    if total_pages <= 0:
        return []

    if page_indices is not None:
        base = {i for i in page_indices if 0 <= i < total_pages}
    elif page_ranges is not None and page_ranges.strip():
        base = parse_page_range_spec(page_ranges, total_pages=total_pages)
    else:
        base = set(range(total_pages))

    if exclude_pages is not None and exclude_pages.strip():
        excluded = parse_page_range_spec(exclude_pages, total_pages=total_pages)
        base -= excluded

    return sorted(base)


def format_page_ranges(zero_based_indices: Sequence[int]) -> str:
    """Format 0-based page indices into a compact 1-based range string like `'15-120,201-210'`."""
    ordered = sorted({i + 1 for i in zero_based_indices if i >= 0})
    if not ordered:
        return ""
    ranges: list[str] = []
    start = prev = ordered[0]
    for num in ordered[1:]:
        if num == prev + 1:
            prev = num
            continue
        ranges.append(f"{start}" if start == prev else f"{start}-{prev}")
        start = prev = num
    ranges.append(f"{start}" if start == prev else f"{start}-{prev}")
    return ",".join(ranges)
