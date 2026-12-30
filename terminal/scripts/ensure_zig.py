#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Prepare Zig and the vendored Ghostty package cache for Cargo with integrity verification."""

from __future__ import annotations

import argparse
import errno
import hashlib
import json
import os
import re
import shutil
import stat
import subprocess
import sys
import tarfile
import tempfile
import urllib.request
import zipfile
from pathlib import Path, PurePosixPath, PureWindowsPath
from urllib.error import URLError

__all__ = [
    "archive_url",
    "cache_directory",
    "dependency_urls",
    "download_file",
    "host_platform",
    "install_compiler",
    "main",
    "prepare_dependencies",
]

_DOWNLOAD_CHUNK_BYTES = 65_536
_DOWNLOAD_TIMEOUT_SECONDS = 120
_ZIG_INDEX_URL = "https://ziglang.org/download/index.json"
_USER_AGENT = "ForeRSI terminal dependency bootstrap"

# Official SHA-256 digests and byte sizes from https://ziglang.org/download/index.json.
_KNOWN_ZIG_RELEASES: dict[tuple[str, str], tuple[str, int]] = {
    ("0.16.0", "aarch64-linux"): (
        "ea4b09bfb22ec6f6c6ceac57ab63efb6b46e17ab08d21f69f3a48b38e1534f17",
        51_211_944,
    ),
    ("0.16.0", "x86_64-linux"): (
        "70e49664a74374b48b51e6f3fdfbf437f6395d42509050588bd49abe52ba3d00",
        55_478_392,
    ),
    ("0.16.0", "aarch64-macos"): (
        "b23d70deaa879b5c2d486ed3316f7eaa53e84acf6fc9cc747de152450d401489",
        52_238_004,
    ),
    ("0.16.0", "x86_64-macos"): (
        "0387557ed1877bc6a2e1802c8391953baddba76081876301c522f52977b52ba7",
        57_396_836,
    ),
    ("0.16.0", "aarch64-windows"): (
        "aee38316ee4111717900f45dd3130145c39289e105541d737eb8c5ed653c78ef",
        93_109_828,
    ),
    ("0.16.0", "x86_64-windows"): (
        "68659eb5f1e4eb1437a722f1dd889c5a322c9954607f5edcf337bc3684a75a7e",
        97_217_739,
    ),
}
UNNEEDED_LIB_VT_DEPENDENCY_NAMES: frozenset[str] = frozenset(
    {"jetbrains_mono", "nerd_fonts_symbols_only", "iterm2_themes"}
)
UNNEEDED_LIB_VT_ARCHIVE_PREFIXES: tuple[str, ...] = (
    "JetBrainsMono-",
    "NerdFontsSymbolsOnly-",
    "ghostty-themes-release-",
)
_ZON_DEP_START_RE = re.compile(r"^\s*\.([A-Za-z0-9_]+)\s*=\s*\.\{")
_ZON_URL_RE = re.compile(r'^\s*\.url\s*=\s*"([^"]+)"')


def main() -> None:
    """Print the compiler and Zig global-cache paths for the Cargo build script."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", required=True, help="Cargo host triple")
    parser.add_argument("--version", required=True, help="Compiler version selected by build.rs")
    parser.add_argument("--vendor-dir", required=True, type=Path, help="Vendored libghostty-vt dir")
    parser.add_argument("--zig", type=Path, help="Use an existing compiler instead of cached one")
    args = parser.parse_args()

    architecture, system = host_platform(args.host)
    directory = f"zig-{architecture}-{system}-{args.version}"
    destination = cache_directory() / directory
    if args.zig is not None:
        found_zig = shutil.which(str(args.zig)) if not args.zig.is_file() else str(args.zig)
        executable = Path(found_zig).absolute() if found_zig else args.zig
    else:
        executable = destination / ("zig.exe" if system == "windows" else "zig")
        if not _verify_zig_installation(destination, expected_version=args.version, system=system):
            if destination.exists() or destination.is_symlink():
                print(
                    f"Cached Zig toolchain at {destination} is incomplete; redownloading",
                    file=sys.stderr,
                )
                _remove_cache_entry(destination)
            suffix = "zip" if system == "windows" else "tar.xz"
            url = f"https://ziglang.org/download/{args.version}/{directory}.{suffix}"
            print(f"Downloading Zig {args.version} for {architecture}-{system}", file=sys.stderr)
            install_compiler(
                url, destination, version=args.version, architecture=architecture, system=system
            )
    if not executable.is_file():
        raise SystemExit(f"Zig executable does not exist: {executable}")

    env_global_cache = os.environ.get("ZIG_GLOBAL_CACHE_DIR", "").strip()
    global_cache = (
        Path(env_global_cache).expanduser().resolve()
        if env_global_cache
        else destination.parent / f"{directory}-global-cache"
    )
    prepare_dependencies(executable, args.vendor_dir, global_cache)
    print(executable)
    print(global_cache)


def host_platform(host: str) -> tuple[str, str]:
    """Select an official compiler archive for the machine running Cargo."""
    architecture = host.split("-", 1)[0]
    if architecture not in {"aarch64", "x86_64"}:
        raise SystemExit(f"No Zig download configured for host {host}")
    if host.endswith("apple-darwin"):
        return architecture, "macos"
    if host.endswith(("linux-gnu", "linux-musl")):
        return architecture, "linux"
    if host.endswith(("windows-msvc", "windows-gnu")):
        return architecture, "windows"
    raise SystemExit(f"No Zig download configured for host {host}")


def cache_directory() -> Path:
    """Keep downloaded toolchains outside the source checkout."""
    if os.name == "nt":
        base = Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData/Local")
    elif sys.platform == "darwin":
        base = Path.home() / "Library/Caches"
    else:
        base = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
    return (base / "forersi" / "zig").resolve()


def download_file(
    url: str,
    destination: Path,
    *,
    expected_sha256: str | None = None,
    expected_size: int | None = None,
) -> None:
    """Download a file through a verified temp path, checking Content-Length and SHA-256."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    expected_digest = expected_sha256.lower() if expected_sha256 is not None else None
    for attempt in range(3):
        temporary = destination.with_name(f".{destination.name}.{os.getpid()}.{attempt}")
        try:
            req = urllib.request.Request(url, headers={"User-Agent": _USER_AGENT})
            digest = hashlib.sha256()
            written = 0
            with (
                urllib.request.urlopen(req, timeout=_DOWNLOAD_TIMEOUT_SECONDS) as resp,
                temporary.open("wb") as out,
            ):
                encoding = (resp.headers.get("Content-Encoding") or "").strip().lower()
                raw_len = resp.headers.get("Content-Length")
                header_len = (
                    int(raw_len.strip()) if (raw_len and encoding in ("", "identity")) else None
                )
                if header_len is not None and header_len < 0:
                    raise ValueError(f"Negative Content-Length for {url}: {header_len}")
                while chunk := resp.read(_DOWNLOAD_CHUNK_BYTES):
                    out.write(chunk)
                    digest.update(chunk)
                    written += len(chunk)
            if written == 0 or (header_len is not None and written != header_len):
                raise ValueError(
                    f"Truncated download for {url}: got {written}, expected {header_len} bytes"
                )
            if expected_size is not None and written != expected_size:
                raise ValueError(
                    f"Size mismatch for {url}: got {written}, expected {expected_size} bytes"
                )
            if expected_digest is not None and digest.hexdigest().lower() != expected_digest:
                raise ValueError(
                    f"SHA-256 mismatch for {url}: got {digest.hexdigest().lower()}, expected {expected_digest}"
                )
            temporary.replace(destination)
            return
        except (OSError, URLError, ValueError) as error:
            temporary.unlink(missing_ok=True)
            if attempt == 2:
                raise
            print(f"download attempt {attempt + 1} failed; retrying: {error}", file=sys.stderr)


def install_compiler(
    url: str,
    destination: Path,
    *,
    version: str | None = None,
    architecture: str | None = None,
    system: str | None = None,
) -> None:
    """Download, verify, safely extract, smoke-test, and atomically publish the Zig toolchain."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    effective_system = system or ("windows" if os.name == "nt" else "posix")
    expected_sha256, expected_size = (
        _resolve_zig_release_metadata(version, f"{architecture}-{effective_system}")
        if version and architecture and system
        else (None, None)
    )
    with tempfile.TemporaryDirectory(prefix="zig-", dir=destination.parent) as temporary:
        staging = Path(temporary)
        archive = staging / url.rsplit("/", 1)[-1]
        download_file(url, archive, expected_sha256=expected_sha256, expected_size=expected_size)
        extracted = staging / "extracted"
        extracted.mkdir()
        _extract_archive_safely(archive, extracted)
        installation = extracted / destination.name
        if not _verify_zig_installation(
            installation, expected_version=version, system=effective_system
        ):
            raise ValueError(f"Extracted Zig toolchain at {installation} failed verification")
        try:
            installation.rename(destination)
        except OSError as error:
            if error.errno not in {errno.EEXIST, errno.ENOTEMPTY}:
                raise
            if not _verify_zig_installation(
                destination, expected_version=version, system=effective_system
            ):
                _remove_cache_entry(destination)
                installation.rename(destination)


def archive_url(url: str) -> tuple[str, str]:
    """Map a package URL to a local-download URL and stable cache filename."""
    if url.startswith("git+https://github.com/"):
        repo, commit = url[len("git+https://github.com/") :].rsplit("#", 1)
        repo = repo.removesuffix(".git")
        return (
            f"https://codeload.github.com/{repo}/tar.gz/{commit}",
            f"{repo.rsplit('/', 1)[-1]}-{commit}.tar.gz",
        )
    return url, url.rsplit("/", 1)[-1].split("?", 1)[0]


def dependency_urls(vendor_dir: Path) -> list[str]:
    """Collect URLs from the top-level and nested packages required by `-Demit-lib-vt`."""
    return sorted(
        {
            url
            for manifest in sorted(vendor_dir.rglob("build.zig.zon"))
            for url in _extract_manifest_urls(manifest.read_text(encoding="utf-8"))
        }
    )


def prepare_dependencies(zig: Path, vendor_dir: Path, global_cache: Path) -> None:
    """Recursively prefetch Ghostty packages before Zig builds the vendored source."""
    manifest = global_cache / "forersi-dependencies.txt"
    downloads = global_cache / "downloads"
    downloads.mkdir(parents=True, exist_ok=True)
    processed = set(manifest.read_text().splitlines()) if manifest.is_file() else set()
    processed.discard("")
    fetch_cmd = [str(zig), "fetch", "--global-cache-dir", str(global_cache)]

    while True:
        urls = dependency_urls(vendor_dir)
        pending = [url for url in urls if url not in processed]
        if not pending:
            expected = "\n".join(urls) + "\n"
            if not manifest.is_file() or manifest.read_text(encoding="utf-8") != expected:
                tmp = manifest.with_name(f".{manifest.name}.{os.getpid()}.tmp")
                tmp.write_text(expected, encoding="utf-8")
                tmp.replace(manifest)
            return
        for url in pending:
            download, filename = archive_url(url)
            archive = downloads / filename
            existed = archive.is_file()
            if not existed:
                print(f"Downloading terminal dependency {filename}", file=sys.stderr)
                download_file(download, archive)
            try:
                subprocess.run(
                    [*fetch_cmd, str(archive)],
                    check=True,
                    cwd=vendor_dir,
                    stdout=subprocess.DEVNULL,
                )
            except subprocess.CalledProcessError:
                if not existed:
                    raise
                print(f"zig fetch failed for cached {filename}; redownloading", file=sys.stderr)
                archive.unlink(missing_ok=True)
                download_file(download, archive)
                subprocess.run(
                    [*fetch_cmd, str(archive)],
                    check=True,
                    cwd=vendor_dir,
                    stdout=subprocess.DEVNULL,
                )
            processed.add(url)


def _resolve_zig_release_metadata(version: str, target_key: str) -> tuple[str | None, int | None]:
    """Look up official `(sha256, size)` from pinned releases or `ziglang.org/download/index.json`."""
    if pinned := _KNOWN_ZIG_RELEASES.get((version, target_key)):
        return pinned
    try:
        req = urllib.request.Request(_ZIG_INDEX_URL, headers={"User-Agent": _USER_AGENT})
        with urllib.request.urlopen(req, timeout=30) as resp:
            index_data = json.loads(resp.read().decode("utf-8"))
    except (OSError, URLError, ValueError) as error:
        print(
            f"Warning: could not fetch Zig checksum index ({error}); skipping SHA-256 pin",
            file=sys.stderr,
        )
        return None, None
    release = index_data.get(version) if isinstance(index_data, dict) else None
    entry = release.get(target_key) if isinstance(release, dict) else None
    if not isinstance(entry, dict):
        return None, None
    raw_sha, raw_size = entry.get("shasum"), entry.get("size")
    sha = (
        raw_sha.strip().lower()
        if isinstance(raw_sha, str) and re.fullmatch(r"[0-9a-fA-F]{64}", raw_sha.strip())
        else None
    )
    size = (
        int(raw_size)
        if (isinstance(raw_size, int) and not isinstance(raw_size, bool) and raw_size > 0)
        or (isinstance(raw_size, str) and raw_size.isdigit() and int(raw_size) > 0)
        else None
    )
    return sha, size


def _extract_archive_safely(archive: Path, destination: Path) -> None:
    """Safely extract a Zig `.zip` or `.tar.xz` archive using Python 3.13 `filter='data'`."""
    root = destination.resolve()
    if archive.suffix == ".zip":
        with zipfile.ZipFile(archive) as handle:
            for info in handle.infolist():
                normalized = info.filename.replace("\\", "/")
                if (
                    stat.S_ISLNK(info.external_attr >> 16)
                    or not info.filename
                    or "\x00" in info.filename
                    or normalized.startswith("/")
                    or PureWindowsPath(info.filename).drive
                    or ".." in PurePosixPath(normalized).parts
                    or not (root / Path(*PurePosixPath(normalized).parts))
                    .resolve()
                    .is_relative_to(root)
                ):
                    raise ValueError(f"Unsafe ZIP member entry: {info.filename!r}")
            if (bad := handle.testzip()) is not None:
                raise zipfile.BadZipFile(f"Corrupted ZIP member: {bad}")
            handle.extractall(root)
        return
    with tarfile.open(archive, "r:xz" if archive.name.endswith(".tar.xz") else "r:*") as handle:
        handle.extractall(root, filter="data")


def _verify_zig_installation(
    installation: Path, *, expected_version: str | None, system: str
) -> bool:
    """Confirm the cached Zig binary, stdlib, and `zig version` output are intact."""
    exe = installation / ("zig.exe" if system == "windows" else "zig")
    if not exe.is_file() or not (installation / "lib" / "std" / "std.zig").is_file():
        return False
    try:
        done = subprocess.run(
            [str(exe), "version"], capture_output=True, text=True, timeout=15, check=False
        )
    except (OSError, subprocess.SubprocessError):
        return False
    reported = done.stdout.strip()
    return done.returncode == 0 and (
        reported == expected_version if expected_version is not None else bool(reported)
    )


def _remove_cache_entry(destination: Path) -> None:
    """Move a broken cache directory aside atomically when possible before deleting it."""
    if destination.is_symlink() or destination.is_file():
        destination.unlink(missing_ok=True)
        return
    if not destination.exists():
        return
    quarantine = destination.with_name(f".{destination.name}.broken.{os.getpid()}")
    shutil.rmtree(quarantine, ignore_errors=True)
    try:
        destination.rename(quarantine)
        shutil.rmtree(quarantine, ignore_errors=True)
    except OSError:
        shutil.rmtree(destination, ignore_errors=True)


def _extract_manifest_urls(manifest_text: str) -> list[str]:
    """Extract `.url` entries from one `build.zig.zon`, skipping lazy GUI font/theme blocks."""
    urls: list[str] = []
    skip_depth = 0
    for line in manifest_text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("//"):
            continue
        if skip_depth > 0:
            skip_depth = max(0, skip_depth + line.count("{") - line.count("}"))
            continue
        if (dep := _ZON_DEP_START_RE.match(line)) and dep.group(
            1
        ) in UNNEEDED_LIB_VT_DEPENDENCY_NAMES:
            skip_depth = max(0, line.count("{") - line.count("}"))
            continue
        if (url_match := _ZON_URL_RE.match(line)) and not any(
            archive_url(url_match.group(1))[1].startswith(p)
            for p in UNNEEDED_LIB_VT_ARCHIVE_PREFIXES
        ):
            urls.append(url_match.group(1))
    return urls


if __name__ == "__main__":
    main()
