#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Prepare Zig and the vendored Ghostty package cache for Cargo."""

from __future__ import annotations

import argparse
import bz2
import errno
import gzip
import http.client
import lzma
import os
import re
import shutil
import struct
import subprocess
import sys
import tarfile
import tempfile
import urllib.request
import zipfile
import zlib
from pathlib import Path
from typing import BinaryIO
from urllib.error import URLError

_DOWNLOAD_CHUNK_BYTES = 65_536
_GZIP_MAGIC = b"\x1f\x8b"
_XZ_MAGIC = b"\xfd7zXZ\x00"
_BZ2_MAGIC = b"BZh"
_ZIP_MAGIC = b"PK"
_ZSTD_FRAME_MAGIC = 0xFD2FB528
_ZSTD_SKIPPABLE_MAGIC_MIN = 0x184D2A50
_ZSTD_SKIPPABLE_MAGIC_MAX = 0x184D2A5F
_DOWNLOAD_ERRORS = (
    OSError,
    EOFError,
    URLError,
    http.client.HTTPException,
    ValueError,
    tarfile.TarError,
    zipfile.BadZipFile,
    zlib.error,
    lzma.LZMAError,
)


def main() -> None:
    """Print the compiler and Zig global-cache paths for the Cargo build script."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", required=True, help="Cargo host triple")
    parser.add_argument(
        "--version", required=True, help="Compiler version selected by the build script"
    )
    parser.add_argument(
        "--vendor-dir", required=True, type=Path, help="Vendored libghostty-vt directory"
    )
    parser.add_argument(
        "--zig", type=Path, help="Use an existing compiler instead of the cached one"
    )
    args = parser.parse_args()

    architecture, system = host_platform(args.host)
    directory = f"zig-{architecture}-{system}-{args.version}"
    destination = cache_directory() / directory
    resolved_arg_zig: Path | None = None
    if args.zig is not None:
        found_zig = shutil.which(str(args.zig)) if not args.zig.is_file() else str(args.zig)
        resolved_arg_zig = Path(found_zig).absolute() if found_zig else args.zig
    executable = resolved_arg_zig or destination / ("zig.exe" if system == "windows" else "zig")
    if args.zig is None and not executable.is_file():
        archive_suffix = "zip" if system == "windows" else "tar.xz"
        url = f"https://ziglang.org/download/{args.version}/{directory}.{archive_suffix}"
        print(f"Downloading Zig {args.version} for {architecture}-{system}", file=sys.stderr)
        install_compiler(url, destination)
    if not executable.is_file():
        raise SystemExit(f"Zig executable does not exist: {executable}")

    global_cache = destination.parent / f"{directory}-global-cache"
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


def _parse_expected_content_length(headers: object) -> int | None:
    """Return expected byte length from `Content-Length` unless a content encoding is active."""
    get_header = getattr(headers, "get", None)
    if get_header is None:
        return None
    content_encoding = str(get_header("Content-Encoding") or "").strip().lower()
    if content_encoding and content_encoding != "identity":
        return None
    raw_length = get_header("Content-Length")
    if raw_length is None:
        return None
    try:
        parsed = int(str(raw_length).strip())
    except ValueError:
        return None
    return parsed if parsed >= 0 else None


def _verify_tar_stream(stream: BinaryIO, *, archive_name: str) -> None:
    """Validate tar headers and drain `stream` to EOF so compression trailers/CRCs are checked."""
    with tarfile.open(fileobj=stream, mode="r:") as handle:
        handle.getmembers()
    while stream.read(_DOWNLOAD_CHUNK_BYTES):
        pass
    if stream.tell() == 0:
        raise ValueError(f"Empty tar stream in {archive_name}")


def _verify_zstd_stream(path: Path, *, archive_name: str) -> None:
    """Validate Zstandard frame headers, RFC 8878 block boundaries, and trailing checksum presence."""
    file_size = path.stat().st_size
    if file_size < 4:
        raise ValueError(f"Truncated Zstandard archive {archive_name} ({file_size} bytes)")
    frames_seen = 0
    with path.open("rb") as handle:
        while True:
            position = handle.tell()
            if position == file_size:
                break
            raw_magic = handle.read(4)
            if len(raw_magic) < 4:
                raise ValueError(f"Truncated Zstandard frame magic in {archive_name}")
            (magic,) = struct.unpack("<I", raw_magic)
            if _ZSTD_SKIPPABLE_MAGIC_MIN <= magic <= _ZSTD_SKIPPABLE_MAGIC_MAX:
                raw_skip = handle.read(4)
                if len(raw_skip) < 4:
                    raise ValueError(f"Truncated Zstandard skippable frame size in {archive_name}")
                (skip_size,) = struct.unpack("<I", raw_skip)
                next_pos = handle.tell() + skip_size
                if next_pos > file_size:
                    raise ValueError(f"Truncated Zstandard skippable frame in {archive_name}")
                handle.seek(next_pos)
                continue
            if magic != _ZSTD_FRAME_MAGIC:
                raise ValueError(
                    f"Invalid Zstandard magic {magic:#010x} in {archive_name} at offset {position}"
                )
            frames_seen += 1
            raw_fhd = handle.read(1)
            if not raw_fhd:
                raise ValueError(f"Truncated Zstandard frame header descriptor in {archive_name}")
            fhd = raw_fhd[0]
            if fhd & 0x08:
                raise ValueError(f"Invalid Zstandard reserved header bit in {archive_name}")
            fcs_flag = (fhd >> 6) & 0x03
            single_segment = bool((fhd >> 5) & 0x01)
            content_checksum = bool((fhd >> 2) & 0x01)
            dict_id_flag = fhd & 0x03
            header_tail = (
                (0 if single_segment else 1)
                + (0, 1, 2, 4)[dict_id_flag]
                + (1 if single_segment else 0, 2, 4, 8)[fcs_flag]
            )
            header_end = handle.tell() + header_tail
            if header_end > file_size:
                raise ValueError(f"Truncated Zstandard frame header in {archive_name}")
            handle.seek(header_end)
            while True:
                raw_block = handle.read(3)
                if len(raw_block) < 3:
                    raise ValueError(f"Truncated Zstandard block header in {archive_name}")
                block_header = raw_block[0] | (raw_block[1] << 8) | (raw_block[2] << 16)
                last_block = bool(block_header & 0x01)
                block_type = (block_header >> 1) & 0x03
                block_size = block_header >> 3
                if block_type == 3:
                    raise ValueError(f"Reserved Zstandard block type in {archive_name}")
                payload_size = 1 if block_type == 1 else block_size
                block_end = handle.tell() + payload_size
                if block_end > file_size:
                    raise ValueError(
                        f"Truncated Zstandard block payload in {archive_name} "
                        f"(needed {block_end} bytes, file has {file_size})"
                    )
                handle.seek(block_end)
                if last_block:
                    break
            if content_checksum:
                checksum_end = handle.tell() + 4
                if checksum_end > file_size:
                    raise ValueError(f"Truncated Zstandard content checksum in {archive_name}")
                handle.seek(checksum_end)
    if frames_seen == 0:
        raise ValueError(f"No Zstandard data frames found in {archive_name}")


def verify_archive_integrity(path: Path, *, archive_name: str | None = None) -> None:
    """Verify archive magic header and full stream/member integrity before caching."""
    label = archive_name or path.name
    lower_name = label.lower()
    if not path.is_file() or path.stat().st_size == 0:
        raise ValueError(f"Archive {label} is missing or empty")
    with path.open("rb") as header_handle:
        magic = header_handle.read(8)
    if lower_name.endswith(".zip"):
        if not magic.startswith(_ZIP_MAGIC):
            raise ValueError(f"Invalid zip header in {label}")
        with zipfile.ZipFile(path) as handle:
            bad_member = handle.testzip()
            if bad_member is not None:
                raise ValueError(f"Corrupt zip member {bad_member} in {label}")
        return
    if lower_name.endswith((".tar.gz", ".tgz")):
        if not magic.startswith(_GZIP_MAGIC):
            raise ValueError(f"Invalid gzip header in {label}")
        with gzip.open(path, "rb") as stream:
            _verify_tar_stream(stream, archive_name=label)
        return
    if lower_name.endswith((".tar.xz", ".txz")):
        if not magic.startswith(_XZ_MAGIC):
            raise ValueError(f"Invalid xz header in {label}")
        with lzma.open(path, "rb") as stream:
            _verify_tar_stream(stream, archive_name=label)
        return
    if lower_name.endswith((".tar.bz2", ".tbz2")):
        if not magic.startswith(_BZ2_MAGIC):
            raise ValueError(f"Invalid bzip2 header in {label}")
        with bz2.open(path, "rb") as stream:
            _verify_tar_stream(stream, archive_name=label)
        return
    if lower_name.endswith((".tar.zst", ".zst")):
        _verify_zstd_stream(path, archive_name=label)
        return
    if lower_name.endswith(".tar"):
        with path.open("rb") as stream:
            _verify_tar_stream(stream, archive_name=label)


def download_file(url: str, destination: Path, *, verify_archive: bool = True) -> None:
    """Download a file through a temporary path, verifying `Content-Length` and archive integrity."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(3):
        temporary = destination.with_name(f".{destination.name}.{os.getpid()}.{attempt}")
        replaced = False
        try:
            request = urllib.request.Request(
                url,
                headers={"User-Agent": "ForeRSI terminal dependency bootstrap"},
            )
            bytes_written = 0
            expected_length: int | None = None
            with (
                urllib.request.urlopen(request, timeout=120) as response,
                temporary.open("wb") as output,
            ):
                expected_length = _parse_expected_content_length(response.headers)
                while chunk := response.read(_DOWNLOAD_CHUNK_BYTES):
                    output.write(chunk)
                    bytes_written += len(chunk)
            if bytes_written == 0:
                raise OSError(f"Downloaded 0 bytes from {url}")
            if expected_length is not None and bytes_written != expected_length:
                raise OSError(
                    f"Truncated download for {destination.name}: "
                    f"expected {expected_length} bytes, received {bytes_written}"
                )
            if verify_archive:
                verify_archive_integrity(temporary, archive_name=destination.name)
            temporary.replace(destination)
            replaced = True
            return
        except _DOWNLOAD_ERRORS as error:
            if attempt == 2:
                raise
            print(f"download attempt {attempt + 1} failed; retrying: {error}", file=sys.stderr)
        finally:
            if not replaced:
                temporary.unlink(missing_ok=True)


def install_compiler(url: str, destination: Path) -> None:
    """Extract an official archive and atomically publish the complete toolchain."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    last_error: Exception | None = None
    for attempt in range(3):
        try:
            with tempfile.TemporaryDirectory(prefix="zig-", dir=destination.parent) as temporary:
                staging = Path(temporary)
                archive = staging / url.rsplit("/", 1)[-1]
                download_file(url, archive)
                extracted = staging / "extracted"
                extracted.mkdir()
                if archive.suffix == ".zip":
                    with zipfile.ZipFile(archive) as handle:
                        handle.extractall(extracted)
                else:
                    with tarfile.open(archive, "r:xz") as handle:
                        for member in handle.getmembers():
                            target = (extracted / member.name).resolve()
                            if not (member.isfile() or member.isdir()) or not target.is_relative_to(
                                extracted
                            ):
                                raise ValueError(f"Unsupported path in Zig archive: {member.name}")
                        handle.extractall(extracted)
                installation = extracted / destination.name
                executable = installation / ("zig.exe" if os.name == "nt" else "zig")
                if not executable.is_file():
                    raise FileNotFoundError(f"Zig archive does not contain {executable.name}")
                try:
                    installation.rename(destination)
                except OSError as error:
                    if (
                        error.errno not in {errno.EEXIST, errno.ENOTEMPTY}
                        or not (destination / executable.name).is_file()
                    ):
                        raise
                return
        except _DOWNLOAD_ERRORS as error:
            last_error = error
            if attempt == 2:
                raise
            print(
                f"Zig extraction attempt {attempt + 1} failed; retrying: {error}", file=sys.stderr
            )
    raise RuntimeError(f"Zig installation failed: {last_error}")


def archive_url(url: str) -> tuple[str, str]:
    """Map a package URL to a local-download URL and stable cache filename."""
    if url.startswith("git+https://github.com/"):
        repository, commit = url[len("git+https://github.com/") :].rsplit("#", 1)
        repository = repository.removesuffix(".git")
        name = repository.rsplit("/", 1)[-1]
        return (
            f"https://codeload.github.com/{repository}/tar.gz/{commit}",
            f"{name}-{commit}.tar.gz",
        )
    return url, url.rsplit("/", 1)[-1].split("?", 1)[0]


UNNEEDED_LIB_VT_DEPENDENCY_NAMES: frozenset[str] = frozenset(
    {
        "jetbrains_mono",
        "nerd_fonts_symbols_only",
        "iterm2_themes",
    }
)
UNNEEDED_LIB_VT_ARCHIVE_PREFIXES: tuple[str, ...] = (
    "JetBrainsMono-",
    "NerdFontsSymbolsOnly-",
    "ghostty-themes-release-",
)
_ZON_DEP_START_RE = re.compile(r"^\s*\.([A-Za-z0-9_]+)\s*=\s*\.\{")
_ZON_URL_RE = re.compile(r'^\s*\.url\s*=\s*"([^"]+)"')


def _is_unneeded_lib_vt_url(url: str) -> bool:
    """Return `True` for lazy GUI font/theme archives unused by `-Demit-lib-vt`."""
    _, filename = archive_url(url)
    return any(filename.startswith(prefix) for prefix in UNNEEDED_LIB_VT_ARCHIVE_PREFIXES)


def _extract_manifest_urls(manifest_text: str) -> list[str]:
    """Extract `.url` entries from one `build.zig.zon`, skipping lazy GUI font/theme blocks."""
    urls: list[str] = []
    skipped_block_depth = 0
    for raw_line in manifest_text.splitlines():
        stripped = raw_line.strip()
        if not stripped or stripped.startswith("//"):
            continue
        if skipped_block_depth > 0:
            skipped_block_depth += raw_line.count("{") - raw_line.count("}")
            if skipped_block_depth < 0:
                skipped_block_depth = 0
            continue
        dep_match = _ZON_DEP_START_RE.match(raw_line)
        if dep_match and dep_match.group(1) in UNNEEDED_LIB_VT_DEPENDENCY_NAMES:
            delta = raw_line.count("{") - raw_line.count("}")
            skipped_block_depth = max(0, delta)
            continue
        url_match = _ZON_URL_RE.match(raw_line)
        if url_match:
            url = url_match.group(1)
            if not _is_unneeded_lib_vt_url(url):
                urls.append(url)
    return urls


def dependency_urls(vendor_dir: Path) -> list[str]:
    """Collect URLs from the top-level and nested packages required by `-Demit-lib-vt`."""
    manifests = sorted(vendor_dir.rglob("build.zig.zon"))
    return sorted(
        {
            url
            for manifest in manifests
            for url in _extract_manifest_urls(manifest.read_text(encoding="utf-8"))
        }
    )


def prepare_dependencies(zig: Path, vendor_dir: Path, global_cache: Path) -> None:
    """Recursively prefetch Ghostty packages before Zig builds the vendored source."""
    manifest = global_cache / "forersi-dependencies.txt"
    downloads = global_cache / "downloads"
    downloads.mkdir(parents=True, exist_ok=True)
    processed: set[str] = set()
    if manifest.is_file():
        processed.update(line for line in manifest.read_text().splitlines() if line)

    while True:
        urls = dependency_urls(vendor_dir)
        pending = [url for url in urls if url not in processed]
        if not pending:
            expected_manifest = "\n".join(urls) + "\n"
            if not manifest.is_file() or manifest.read_text(encoding="utf-8") != expected_manifest:
                temp_manifest = manifest.with_name(f".{manifest.name}.{os.getpid()}.tmp")
                manifest_replaced = False
                try:
                    temp_manifest.write_text(expected_manifest, encoding="utf-8")
                    temp_manifest.replace(manifest)
                    manifest_replaced = True
                finally:
                    if not manifest_replaced:
                        temp_manifest.unlink(missing_ok=True)
            return
        for url in pending:
            download, filename = archive_url(url)
            archive = downloads / filename
            for attempt in range(3):
                if not archive.is_file():
                    print(f"Downloading terminal dependency {filename}", file=sys.stderr)
                    download_file(download, archive, verify_archive=True)
                completed = subprocess.run(
                    [str(zig), "fetch", "--global-cache-dir", str(global_cache), str(archive)],
                    check=False,
                    cwd=vendor_dir,
                    stdout=subprocess.DEVNULL,
                )
                if completed.returncode == 0:
                    processed.add(url)
                    break
                archive.unlink(missing_ok=True)
                if attempt == 2:
                    raise subprocess.CalledProcessError(completed.returncode, completed.args)
                print(
                    f"zig fetch failed for {filename} (exit {completed.returncode}); "
                    f"cleared cached archive and retrying ({attempt + 2}/3)",
                    file=sys.stderr,
                )


if __name__ == "__main__":
    main()
