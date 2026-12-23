"""Permissive Node runtime (foliate-js MIT + playwright-core Apache-2.0) & browser discovery."""

from __future__ import annotations

import json
import os
import platform
import shutil
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

from folio.core.config import default_cache_dir

FOLIATE_JS_SPEC = "foliate-js@1.0.1"
PLAYWRIGHT_CORE_SPEC = "playwright-core@1.66.1"
ALLOWED_QA_LICENSES: frozenset[str] = frozenset(
    {"MIT", "Apache-2.0", "BSD-2-Clause", "BSD-3-Clause"}
)

BrowserPreference = Literal["auto", "chrome", "msedge", "chromium"]


class QARuntimeError(RuntimeError):
    """Raised when Node, foliate-js, playwright-core, or a browser engine is unavailable."""


@dataclass(frozen=True)
class BrowserResolution:
    """Resolved Playwright Chromium launch parameters."""

    preference: str
    label: str
    channel: str | None = None
    executable_path: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class QARuntimeStatus:
    """Inspection status of the cached Node QA runtime and local browser/epubcheck."""

    ready: bool
    node_path: str | None
    node_version: str | None
    npm_path: str | None
    runtime_dir: str
    foliate_js_ready: bool
    foliate_js_version: str | None
    foliate_js_license: str | None
    playwright_ready: bool
    playwright_version: str | None
    playwright_license: str | None
    browser: BrowserResolution | None
    message: str

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["browser"] = self.browser.to_dict() if self.browser else None
        return data


def resolve_qa_runtime_dir(override_dir: Path | str | None = None) -> Path:
    """Resolve user-cache dir for foliate-js & playwright-core (keeps plugin dir read-only)."""
    if override_dir:
        return Path(override_dir).expanduser().resolve()
    env_dir = os.environ.get("FOLIO_QA_RUNTIME_DIR", "").strip()
    if env_dir:
        return Path(env_dir).expanduser().resolve()
    return (default_cache_dir() / "qa_runtime").resolve()


def _detect_node() -> tuple[str | None, str | None]:
    node_bin = shutil.which("node")
    if not node_bin:
        return None, None
    try:
        proc = subprocess.run(
            [node_bin, "-v"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        ver = proc.stdout.strip() or None
        return node_bin, ver
    except (OSError, subprocess.TimeoutExpired):
        return node_bin, None


def _detect_npm() -> str | None:
    if platform.system() == "Windows":
        return shutil.which("npm.cmd") or shutil.which("npm")
    return shutil.which("npm")


def _read_pkg_meta(pkg_dir: Path) -> tuple[bool, str | None, str | None]:
    pkg_json = pkg_dir / "package.json"
    if not pkg_json.is_file():
        return False, None, None
    try:
        data = json.loads(pkg_json.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False, None, None
    version = str(data.get("version") or "").strip() or None
    lic = data.get("license")
    if isinstance(lic, dict):
        lic = lic.get("type")
    license_str = str(lic).strip() if lic else None
    return True, version, license_str


def _candidate_browser_paths() -> dict[str, list[Path]]:
    system = platform.system()
    if system == "Windows":
        pf = Path(os.environ.get("PROGRAMFILES", r"C:\Program Files"))
        pf86 = Path(os.environ.get("PROGRAMFILES(X86)", r"C:\Program Files (x86)"))
        local_app = Path(os.environ.get("LOCALAPPDATA", ""))
        return {
            "chrome": [
                pf / "Google" / "Chrome" / "Application" / "chrome.exe",
                pf86 / "Google" / "Chrome" / "Application" / "chrome.exe",
                local_app / "Google" / "Chrome" / "Application" / "chrome.exe",
            ],
            "msedge": [
                pf86 / "Microsoft" / "Edge" / "Application" / "msedge.exe",
                pf / "Microsoft" / "Edge" / "Application" / "msedge.exe",
                local_app / "Microsoft" / "Edge" / "Application" / "msedge.exe",
            ],
            "chromium": [
                pf / "Chromium" / "Application" / "chrome.exe",
                local_app / "Chromium" / "Application" / "chrome.exe",
            ],
        }
    if system == "Darwin":
        return {
            "chrome": [Path("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome")],
            "msedge": [Path("/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge")],
            "chromium": [Path("/Applications/Chromium.app/Contents/MacOS/Chromium")],
        }
    return {
        "chrome": [
            Path(p)
            for p in (
                shutil.which("google-chrome"),
                shutil.which("google-chrome-stable"),
                "/usr/bin/google-chrome",
            )
            if p
        ],
        "msedge": [
            Path(p)
            for p in (shutil.which("microsoft-edge"), "/usr/bin/microsoft-edge")
            if p
        ],
        "chromium": [
            Path(p)
            for p in (
                shutil.which("chromium"),
                shutil.which("chromium-browser"),
                "/usr/bin/chromium",
                "/usr/bin/chromium-browser",
            )
            if p
        ],
    }


def _find_playwright_cached_chromium() -> Path | None:
    roots: list[Path] = []
    env_browsers = os.environ.get("PLAYWRIGHT_BROWSERS_PATH", "").strip()
    if env_browsers:
        roots.append(Path(env_browsers))
    if platform.system() == "Windows":
        local_app = os.environ.get("LOCALAPPDATA", "")
        if local_app:
            roots.append(Path(local_app) / "ms-playwright")
    elif platform.system() == "Darwin":
        roots.append(Path.home() / "Library" / "Caches" / "ms-playwright")
    else:
        roots.append(Path.home() / ".cache" / "ms-playwright")

    exe_globs = (
        ("chromium-*/chrome-win/chrome.exe", "chromium-*/chrome-win64/chrome.exe")
        if platform.system() == "Windows"
        else (
            ("chromium-*/chrome-mac/Chromium.app/Contents/MacOS/Chromium",)
            if platform.system() == "Darwin"
            else ("chromium-*/chrome-linux/chrome",)
        )
    )
    for root in roots:
        if not root.is_dir():
            continue
        for pattern in exe_globs:
            hits = sorted(root.glob(pattern), reverse=True)
            for hit in hits:
                if hit.is_file():
                    return hit
    return None


def resolve_browser(
    preference: BrowserPreference = "auto",
    executable_path: Path | str | None = None,
) -> BrowserResolution:
    """Resolve a headless Chromium-family browser without forcing unnecessary downloads."""
    if executable_path:
        exe = Path(executable_path).expanduser().resolve()
        if not exe.is_file():
            raise QARuntimeError(f"Configured browser executable not found: {exe}")
        return BrowserResolution(
            preference=preference,
            label=f"custom ({exe.name})",
            executable_path=str(exe),
        )

    env_exe = os.environ.get("FOLIO_QA_BROWSER_PATH", "").strip()
    if env_exe:
        exe = Path(env_exe).expanduser().resolve()
        if exe.is_file():
            return BrowserResolution(
                preference=preference,
                label=f"env ({exe.name})",
                executable_path=str(exe),
            )

    candidates = _candidate_browser_paths()

    if preference == "chrome":
        for cand in candidates["chrome"]:
            if cand.is_file():
                return BrowserResolution(
                    preference=preference,
                    label="Google Chrome (system)",
                    executable_path=str(cand),
                )
        return BrowserResolution(
            preference=preference, label="Google Chrome (channel)", channel="chrome"
        )

    if preference == "msedge":
        for cand in candidates["msedge"]:
            if cand.is_file():
                return BrowserResolution(
                    preference=preference,
                    label="Microsoft Edge (system)",
                    executable_path=str(cand),
                )
        return BrowserResolution(
            preference=preference, label="Microsoft Edge (channel)", channel="msedge"
        )

    if preference == "chromium":
        cached = _find_playwright_cached_chromium()
        if cached:
            return BrowserResolution(
                preference=preference,
                label="Playwright Chromium (cached)",
                executable_path=str(cached),
            )
        for cand in candidates["chromium"]:
            if cand.is_file():
                return BrowserResolution(
                    preference=preference,
                    label="Chromium (system)",
                    executable_path=str(cand),
                )
        return BrowserResolution(preference=preference, label="Playwright Chromium (default)")

    # auto: prefer already-installed system Chrome -> Edge -> Playwright Chromium -> system Chromium
    for key, label in (
        ("chrome", "Google Chrome (system)"),
        ("msedge", "Microsoft Edge (system)"),
    ):
        for cand in candidates[key]:
            if cand.is_file():
                return BrowserResolution(
                    preference=preference,
                    label=label,
                    executable_path=str(cand),
                )

    cached = _find_playwright_cached_chromium()
    if cached:
        return BrowserResolution(
            preference=preference,
            label="Playwright Chromium (cached)",
            executable_path=str(cached),
        )

    for cand in candidates["chromium"]:
        if cand.is_file():
            return BrowserResolution(
                preference=preference,
                label="Chromium (system)",
                executable_path=str(cand),
            )

    raise QARuntimeError(
        "No Chromium-family browser found (checked system Chrome, Edge, Chromium, and Playwright "
        "cache). Install Chrome/Edge, set FOLIO_QA_BROWSER_PATH, or run "
        "`npx playwright-core install chromium`."
    )


def inspect_qa_runtime(
    *,
    runtime_dir: Path | str | None = None,
    browser: BrowserPreference = "auto",
    executable_path: Path | str | None = None,
) -> QARuntimeStatus:
    """Inspect Node, cached foliate-js / playwright-core packages, and browser availability."""
    rdir = resolve_qa_runtime_dir(runtime_dir)
    node_path, node_ver = _detect_node()
    npm_path = _detect_npm()

    foliate_ok, foliate_ver, foliate_lic = _read_pkg_meta(rdir / "node_modules" / "foliate-js")
    pw_ok, pw_ver, pw_lic = _read_pkg_meta(rdir / "node_modules" / "playwright-core")

    browser_res: BrowserResolution | None = None
    browser_err: str | None = None
    try:
        browser_res = resolve_browser(browser, executable_path)
    except QARuntimeError as exc:
        browser_err = str(exc)

    missing: list[str] = []
    if not node_path:
        missing.append("node")
    if not foliate_ok:
        missing.append("foliate-js")
    if not pw_ok:
        missing.append("playwright-core")
    if browser_res is None:
        missing.append("browser")

    ready = not missing
    if ready:
        b_label = browser_res.label if browser_res else "none"
        msg = (
            f"Ready (Node {node_ver}, foliate-js {foliate_ver} [{foliate_lic}], "
            f"playwright-core {pw_ver} [{pw_lic}], browser={b_label})"
        )
    else:
        msg = f"Missing QA runtime components: {', '.join(missing)}"
        if browser_err:
            msg = f"{msg} ({browser_err})"

    return QARuntimeStatus(
        ready=ready,
        node_path=node_path,
        node_version=node_ver,
        npm_path=npm_path,
        runtime_dir=str(rdir),
        foliate_js_ready=foliate_ok,
        foliate_js_version=foliate_ver,
        foliate_js_license=foliate_lic,
        playwright_ready=pw_ok,
        playwright_version=pw_ver,
        playwright_license=pw_lic,
        browser=browser_res,
        message=msg,
    )


def ensure_qa_runtime(
    *,
    runtime_dir: Path | str | None = None,
    browser: BrowserPreference = "auto",
    executable_path: Path | str | None = None,
    auto_install: bool = True,
    install_timeout_sec: float = 180.0,
) -> QARuntimeStatus:
    """Verify (and optionally install in user cache) foliate-js (MIT) + playwright-core."""
    status = inspect_qa_runtime(
        runtime_dir=runtime_dir,
        browser=browser,
        executable_path=executable_path,
    )
    if not status.node_path:
        raise QARuntimeError(
            "Node.js (>=18) is required for foliate-js reader QA but was not found on PATH."
        )

    rdir = Path(status.runtime_dir)
    if (not status.foliate_js_ready or not status.playwright_ready) and auto_install:
        if not status.npm_path:
            raise QARuntimeError(
                "npm is required to install foliate-js and playwright-core into the folio cache."
            )
        rdir.mkdir(parents=True, exist_ok=True)
        pkg_json = rdir / "package.json"
        if not pkg_json.is_file():
            pkg_json.write_text(
                json.dumps(
                    {
                        "name": "folio-qa-runtime",
                        "private": True,
                        "type": "module",
                        "description": (
                            "Cached permissive-license QA runtime for folio "
                            "(foliate-js MIT + playwright-core Apache-2.0)"
                        ),
                    },
                    indent=2,
                )
                + "\n",
                encoding="utf-8",
            )
        proc = subprocess.run(
            [
                status.npm_path,
                "install",
                "--ignore-scripts",
                "--no-audit",
                "--no-fund",
                FOLIATE_JS_SPEC,
                PLAYWRIGHT_CORE_SPEC,
            ],
            cwd=str(rdir),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=install_timeout_sec,
            check=False,
        )
        if proc.returncode != 0:
            err_msg = (proc.stderr or proc.stdout)[:800]
            raise QARuntimeError(f"Failed to install QA Node packages in {rdir}: {err_msg}")
        status = inspect_qa_runtime(
            runtime_dir=rdir,
            browser=browser,
            executable_path=executable_path,
        )

    if not status.foliate_js_ready or not status.playwright_ready:
        raise QARuntimeError(status.message)

    # Permissive license guardrail check (direct + transitive npm packages)
    for pkg_name, lic in (
        ("foliate-js", status.foliate_js_license),
        ("playwright-core", status.playwright_license),
    ):
        if not lic or lic not in ALLOWED_QA_LICENSES:
            raise QARuntimeError(
                f"License guardrail violation: {pkg_name} declares {lic!r}, "
                f"expected permissive license in {sorted(ALLOWED_QA_LICENSES)}"
            )

    forbidden_lic_tokens = ("gpl", "agpl", "lgpl", "sspl", "openrail")
    nm_dir = rdir / "node_modules"
    if nm_dir.is_dir():
        for pkg_json in nm_dir.rglob("package.json"):
            _, _, dep_lic = _read_pkg_meta(pkg_json.parent)
            if dep_lic:
                low_lic = dep_lic.lower()
                if any(tok in low_lic for tok in forbidden_lic_tokens):
                    raise QARuntimeError(
                        f"Transitive QA npm license guardrail violation in "
                        f"{pkg_json.parent.name}: {dep_lic!r}"
                    )

    if status.browser is None:
        raise QARuntimeError(status.message)

    return status
