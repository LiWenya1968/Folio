"""Local epubcheck discovery, execution, and diagnostic parsing."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
from pathlib import Path

from folio.qa.models import EpubcheckIssue, EpubcheckResult

# Matches Python wrapper output: "ERROR - RSC-005 - path:line:col - message"
_DASH_LINE_RE = re.compile(
    r"^\s*(FATAL|ERROR|WARNING|INFO)\s*-\s*([A-Z]+-\d+)?\s*-\s*(.+?)\s*-\s*(.+?)\s*$",
    re.IGNORECASE,
)

# Matches official Java CLI output: "ERROR(RSC-005): path(line,col): message"
_PAREN_LINE_RE = re.compile(
    r"^\s*(FATAL|ERROR|WARNING|INFO)\(([A-Z]+-\d+)\):\s*([^:]+):\s*(.+?)\s*$",
    re.IGNORECASE,
)

_VERSION_RE = re.compile(r"EpubCheck\s+v?([0-9]+(?:\.[0-9]+)+)", re.IGNORECASE)


def find_epubcheck(explicit_path: Path | str | None = None) -> Path | None:
    """Locate an installed `epubcheck` binary if present on the machine."""
    candidates: list[Path] = []
    if explicit_path:
        candidates.append(Path(explicit_path))

    env_path = os.environ.get("FOLIO_EPUBCHECK_PATH", "").strip()
    if env_path:
        candidates.append(Path(env_path))

    which_hit = shutil.which("epubcheck")
    if which_hit:
        candidates.append(Path(which_hit))

    home = Path.home()
    candidates.extend(
        [
            home / ".local" / "bin" / "epubcheck.exe",
            home / ".local" / "bin" / "epubcheck",
            home / ".local" / "bin" / "epubcheck.cmd",
            home / ".local" / "bin" / "epubcheck.bat",
        ]
    )

    for cand in candidates:
        try:
            resolved = cand.expanduser().resolve()
        except OSError:
            continue
        if resolved.is_file():
            return resolved
    return None


def _parse_epubcheck_lines(output: str) -> list[EpubcheckIssue]:
    issues: list[EpubcheckIssue] = []
    for raw_line in output.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        m_dash = _DASH_LINE_RE.match(line)
        if m_dash:
            sev = m_dash.group(1).lower()
            issues.append(
                EpubcheckIssue(
                    severity=sev,  # type: ignore[arg-type]
                    code=m_dash.group(2) or None,
                    location=m_dash.group(3).strip() or None,
                    message=m_dash.group(4).strip(),
                )
            )
            continue
        m_paren = _PAREN_LINE_RE.match(line)
        if m_paren:
            sev = m_paren.group(1).lower()
            issues.append(
                EpubcheckIssue(
                    severity=sev,  # type: ignore[arg-type]
                    code=m_paren.group(2) or None,
                    location=m_paren.group(3).strip() or None,
                    message=m_paren.group(4).strip(),
                )
            )
            continue
        upper = line.upper()
        if upper.startswith(("FATAL", "ERROR", "WARNING")):
            sev_word = upper.split()[0].rstrip(":-")
            sev_norm = sev_word.lower() if sev_word in {"FATAL", "ERROR", "WARNING"} else "error"
            issues.append(
                EpubcheckIssue(
                    severity=sev_norm,  # type: ignore[arg-type]
                    message=line,
                )
            )
    return issues


def _detect_version(binary: Path) -> str | None:
    for flag in ("-h", "--version"):
        try:
            proc = subprocess.run(
                [str(binary), flag],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=15,
                check=False,
            )
        except OSError:
            return None
        except subprocess.TimeoutExpired:
            continue
        combined = f"{proc.stdout}\n{proc.stderr}"
        m = _VERSION_RE.search(combined)
        if m:
            return m.group(1)
    return None


def run_epubcheck(
    epub_path: Path | str,
    *,
    binary_path: Path | str | None = None,
    timeout_sec: float = 120.0,
    skip: bool = False,
) -> EpubcheckResult:
    """Run local `epubcheck` if installed and return a structured result."""
    if skip:
        return EpubcheckResult(available=False, ok=True, skipped=True)

    binary = find_epubcheck(binary_path)
    if binary is None:
        return EpubcheckResult(available=False, ok=True, skipped=False)

    target = Path(epub_path).resolve()
    version = _detect_version(binary)

    try:
        proc = subprocess.run(
            [str(binary), str(target)],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_sec,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        return EpubcheckResult(
            available=True,
            ok=False,
            binary_path=str(binary),
            version=version,
            exit_code=-1,
            error_count=1,
            issues=[
                EpubcheckIssue(
                    severity="fatal",
                    code="EPUBCHECK_TIMEOUT",
                    message=f"epubcheck timed out after {timeout_sec:.0f}s",
                )
            ],
            raw_output=str(exc),
        )
    except OSError as exc:
        return EpubcheckResult(
            available=True,
            ok=False,
            binary_path=str(binary),
            version=version,
            exit_code=-1,
            error_count=1,
            issues=[
                EpubcheckIssue(
                    severity="fatal",
                    code="EPUBCHECK_EXEC_ERROR",
                    message=f"Failed to execute epubcheck: {exc}",
                )
            ],
            raw_output=str(exc),
        )

    combined = "\n".join(part for part in (proc.stdout, proc.stderr) if part).strip()
    issues = _parse_epubcheck_lines(combined)
    error_count = sum(1 for item in issues if item.severity in {"fatal", "error"})
    warning_count = sum(1 for item in issues if item.severity == "warning")

    if proc.returncode != 0 and error_count == 0:
        error_count = 1
        issues.append(
            EpubcheckIssue(
                severity="error",
                code="EPUBCHECK_NONZERO_EXIT",
                message=combined[:500] or f"epubcheck exited with status {proc.returncode}",
            )
        )

    return EpubcheckResult(
        available=True,
        ok=(proc.returncode == 0 and error_count == 0),
        binary_path=str(binary),
        version=version,
        exit_code=proc.returncode,
        error_count=error_count,
        warning_count=warning_count,
        issues=issues,
        raw_output=combined[:8000],
    )
