# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Build ForeRSI's private terminal as part of its Python distribution."""

import hashlib
import os
import platform
import re
import shutil
import sys
import tomllib
from collections.abc import Sequence
from contextlib import suppress
from pathlib import Path

from setuptools import Distribution, setup
from setuptools.command.bdist_wheel import bdist_wheel
from setuptools_rust import Binding, RustExtension
from setuptools_rust.build import build_rust

REPO_URL = "https://github.com/shiweijiezero/fore-rsi"
RAW_REPO_URL = "https://raw.githubusercontent.com/shiweijiezero/fore-rsi"
TERMINAL_CACHE_DIR_ENV = "FORERSI_TERMINAL_CACHE_DIR"
TERMINAL_CACHE_SCHEMA_VERSION = "forersi-terminal-bin-v1"
MAX_CACHED_TERMINAL_FINGERPRINTS = 4
_TERMINAL_FINGERPRINT_EXPLICIT_FILES: tuple[str, ...] = (
    "setup.py",
    "docs/assets/forersi-dark.png",
    "docs/assets/forersi-light.png",
    "terminal/Cargo.toml",
    "terminal/Cargo.lock",
    "terminal/build.rs",
    "terminal/rust-toolchain.toml",
    "terminal/.cargo/config.toml",
)
_TERMINAL_FINGERPRINT_TREES: tuple[str, ...] = (
    "terminal/src",
    "terminal/crates",
    "terminal/scripts",
    "terminal/assets/sounds",
    "terminal/vendor",
)
_TERMINAL_FINGERPRINT_SKIPPED_DIRS: frozenset[str] = frozenset(
    {
        "target",
        ".zig-cache",
        "zig-pkg",
        "__pycache__",
        ".pytest_cache",
        ".ruff_cache",
    }
)
_TERMINAL_FINGERPRINT_SKIPPED_FILES: frozenset[str] = frozenset(
    {
        ".DS_Store",
        "forersi-terminal",
        "forersi-terminal.exe",
    }
)


def compute_terminal_build_fingerprint(
    project_root: Path,
    *,
    version: str,
    toolchain: str,
) -> str:
    """Compute a deterministic SHA-256 fingerprint across all Rust/Zig/asset/packaging build inputs."""
    hasher = hashlib.sha256()
    resolved_root = project_root.expanduser().resolve()
    libc_env = os.environ.get("LIBGHOSTTY_VT_WINDOWS_LIBC", "").strip()
    metadata_fields = (
        TERMINAL_CACHE_SCHEMA_VERSION,
        sys.platform,
        platform.machine().lower(),
        os.environ.get("CARGO_BUILD_TARGET", "").strip(),
        toolchain.strip(),
        version.strip(),
        os.environ.get("HERDR_BUILD_CHANNEL", "").strip(),
        os.environ.get("HERDR_BUILD_ID", "").strip(),
        os.environ.get("HERDR_BUILD_COMMIT", "").strip(),
        os.environ.get("RUSTFLAGS", "").strip(),
        os.environ.get("CARGO_ENCODED_RUSTFLAGS", "").strip(),
        os.environ.get("MACOSX_DEPLOYMENT_TARGET", "").strip(),
        os.environ.get("LIBGHOSTTY_VT_OPTIMIZE", "ReleaseFast").strip(),
        os.environ.get("LIBGHOSTTY_VT_SIMD", "").strip(),
        os.environ.get("LIBGHOSTTY_VT_ZIG_SYSTEM_DIR", "").strip(),
        libc_env,
    )
    for field_val in metadata_fields:
        hasher.update(field_val.encode("utf-8"))
        hasher.update(b"\0")

    def _hash_file(file_path: Path, rel_label: str) -> None:
        hasher.update(rel_label.encode("utf-8"))
        hasher.update(b"\0")
        if os.name != "nt":
            is_exec = bool(file_path.stat().st_mode & 0o111)
            hasher.update(b"x" if is_exec else b"-")
        with file_path.open("rb") as handle:
            while chunk := handle.read(65536):
                hasher.update(chunk)
        hasher.update(b"\0")

    if libc_env:
        libc_path = Path(libc_env).expanduser()
        if libc_path.is_file():
            _hash_file(libc_path, "env:LIBGHOSTTY_VT_WINDOWS_LIBC")

    for explicit_rel in _TERMINAL_FINGERPRINT_EXPLICIT_FILES:
        candidate = resolved_root / explicit_rel
        if candidate.is_file() and not candidate.is_symlink():
            _hash_file(candidate, explicit_rel)

    for rel_tree in _TERMINAL_FINGERPRINT_TREES:
        tree_root = resolved_root / rel_tree
        if not tree_root.is_dir():
            continue
        for dirpath, dirnames, filenames in os.walk(tree_root):
            dirnames[:] = sorted(d for d in dirnames if d not in _TERMINAL_FINGERPRINT_SKIPPED_DIRS)
            base = Path(dirpath)
            for fname in sorted(filenames):
                if fname in _TERMINAL_FINGERPRINT_SKIPPED_FILES or fname.endswith((".pyc", ".pyo")):
                    continue
                fpath = base / fname
                if fpath.is_symlink() or not fpath.is_file():
                    continue
                _hash_file(fpath, fpath.relative_to(resolved_root).as_posix())
    return hasher.hexdigest()


def _prune_terminal_binary_cache(cache_root: Path, *, keep_dir: Path) -> None:
    """Keep the newest fingerprinted terminal binary directories so local/CI caches stay bounded."""
    try:
        entries = [
            entry
            for entry in cache_root.iterdir()
            if entry.is_dir() and not entry.is_symlink() and entry.resolve() != keep_dir.resolve()
        ]
    except OSError as error:
        print(
            f"[terminal-cache] Could not inspect cache dir {cache_root}: {error}", file=sys.stderr
        )
        return
    entries.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    for stale in entries[max(0, MAX_CACHED_TERMINAL_FINGERPRINTS - 1) :]:
        try:
            shutil.rmtree(stale)
        except OSError as error:
            print(f"[terminal-cache] Could not prune stale cache {stale}: {error}", file=sys.stderr)


class DataDistribution(Distribution):
    """Expose installed data to setuptools' editable-wheel command."""

    def has_data(self) -> bool:
        """Bridge editable_wheel's has_data probe to the standard data-files predicate."""
        return self.has_data_files()


class BuildTerminalData(build_rust):
    """Install the native executable as wheel data, reusing fingerprinted cached binaries when configured."""

    def initialize_options(self) -> None:
        super().initialize_options()
        self._terminal_cache_target: Path | None = None

    def run(self) -> None:
        """Reuse a fingerprinted `forersi-terminal` binary on cache hit; otherwise build via Cargo."""
        cache_dir_env = os.environ.get(TERMINAL_CACHE_DIR_ENV, "").strip()
        if cache_dir_env:
            fingerprint = compute_terminal_build_fingerprint(
                root,
                version=project["version"],
                toolchain=os.environ.get("RUSTUP_TOOLCHAIN") or toolchain,
            )
            binary_name = "forersi-terminal.exe" if os.name == "nt" else "forersi-terminal"
            cached_bin = Path(cache_dir_env).expanduser().resolve() / fingerprint / binary_name
            if cached_bin.is_file() and cached_bin.stat().st_size > 0:
                if os.name != "nt" and (cached_bin.stat().st_mode & 0o777) != 0o755:
                    with suppress(OSError):
                        cached_bin.chmod(0o755)
                print(
                    f"[terminal-cache] Reusing fingerprinted {binary_name} ({fingerprint[:12]})",
                    file=sys.stderr,
                )
                self.distribution.data_files.append(
                    (f"libexec/{self.distribution.get_name()}", [str(cached_bin)])
                )
                return
            self._terminal_cache_target = cached_bin
        super().run()

    def install_extension(
        self,
        ext: RustExtension,
        dylib_paths: Sequence[tuple[str, str]],
        build_artifact_dir: Path | None,
    ) -> None:
        """Give Cargo's executable to the standard installer and populate the fingerprint cache on miss."""
        self.distribution.data_files.append(
            (f"libexec/{self.distribution.get_name()}", [path for _, path in dylib_paths])
        )
        cache_target = getattr(self, "_terminal_cache_target", None)
        if cache_target is not None and dylib_paths:
            built_bin = Path(dylib_paths[0][1])
            if built_bin.is_file():
                try:
                    cache_target.parent.mkdir(parents=True, exist_ok=True)
                    tmp_path = cache_target.with_name(f".{cache_target.name}.{os.getpid()}.tmp")
                    shutil.copy2(built_bin, tmp_path)
                    if os.name != "nt":
                        tmp_path.chmod(0o755)
                    tmp_path.replace(cache_target)
                    _prune_terminal_binary_cache(
                        cache_target.parent.parent, keep_dir=cache_target.parent
                    )
                    print(
                        f"[terminal-cache] Cached fingerprinted {cache_target.name} ({cache_target.parent.name[:12]})",
                        file=sys.stderr,
                    )
                except OSError as error:
                    print(
                        f"[terminal-cache] Failed to populate binary cache at {cache_target}: {error}",
                        file=sys.stderr,
                    )


class PlatformWheel(bdist_wheel):
    """Keep the native platform tag without imposing a CPython ABI on the executable."""

    def get_tag(self) -> tuple[str, str, str]:
        """Return the platform-specific, Python-ABI-independent wheel tag."""
        _, _, wheel_platform = super().get_tag()
        if wheel_platform.endswith("_universal2"):
            # Cargo builds `forersi-terminal` for a single target CPU, never a fat universal2
            # Mach-O binary, even when invoked under a universal2 CPython interpreter.
            cargo_target = os.environ.get("CARGO_BUILD_TARGET", "").lower()
            if cargo_target.startswith("x86_64-"):
                target_arch = "x86_64"
            elif cargo_target.startswith("aarch64-"):
                target_arch = "arm64"
            else:
                host_arch = platform.machine().lower()
                target_arch = "arm64" if host_arch in ("arm64", "aarch64") else host_arch
            if target_arch in ("arm64", "x86_64"):
                wheel_platform = f"{wheel_platform.removesuffix('_universal2')}_{target_arch}"
        return "py3", "none", wheel_platform


def build_pypi_readme(readme_path: Path, version: str) -> str:
    """Resolve relative repository asset and document links in `README.md` for PyPI rendering."""
    ref = f"v{version}"
    text = readme_path.read_text(encoding="utf-8")
    text = re.sub(
        r'(\b(?:src|srcset)=")(?!https?://|/|#)([^"]+)',
        rf"\1{RAW_REPO_URL}/{ref}/\2",
        text,
    )
    text = re.sub(
        r'(\bhref=")(?!https?://|mailto:|#)([^"]+)',
        rf"\1{REPO_URL}/blob/{ref}/\2",
        text,
    )
    text = re.sub(
        r"(!\[[^\]]*\]\()(?!https?://|/|#)([^)\s]+)(\))",
        rf"\1{RAW_REPO_URL}/{ref}/\2\3",
        text,
    )
    return re.sub(
        r"((?<!!)\[[^\]]+\]\()(?!https?://|mailto:|#)([^)\s]+)(\))",
        rf"\1{REPO_URL}/blob/{ref}/\2\3",
        text,
    )


def local_shared_build_env(project_root: Path) -> dict[str, str]:
    """Share one TCC-free Cargo/Zig cache and cap Cargo jobs inside local Git checkouts."""
    if (
        os.environ.get("CI")
        or os.environ.get("GITHUB_ACTIONS") == "true"
        or not (project_root / ".git").exists()
    ):
        return {}
    if os.name == "nt":
        cache_base = Path(os.environ.get("LOCALAPPDATA") or (Path.home() / "AppData" / "Local"))
        cache_root = cache_base / "forersi" / "Cache" / "worktree-build"
    elif platform.system() == "Darwin":
        cache_root = Path.home() / "Library" / "Caches" / "forersi" / "worktree-build"
    else:
        cache_base = Path(os.environ.get("XDG_CACHE_HOME") or (Path.home() / ".cache"))
        cache_root = cache_base / "forersi" / "worktree-build"
    try:
        cache_root.mkdir(parents=True, exist_ok=True)
    except OSError:
        return {}
    overrides: dict[str, str] = {}
    if not os.environ.get("CARGO_TARGET_DIR"):
        overrides["CARGO_TARGET_DIR"] = str(cache_root / "cargo-target")
    linux_shm_writable = (
        sys.platform.startswith("linux")
        and os.path.isdir("/dev/shm")
        and os.access("/dev/shm", os.W_OK | os.X_OK)
    )
    if not os.environ.get("ZIG_LOCAL_CACHE_DIR"):
        local_zig_cache = (
            Path(f"/dev/shm/forersi-zig-local-cache-{os.getuid()}")
            if linux_shm_writable
            else cache_root / "zig-cache"
        )
        try:
            local_zig_cache.mkdir(parents=True, exist_ok=True)
        except OSError:
            local_zig_cache = cache_root / "zig-cache"
        overrides["ZIG_LOCAL_CACHE_DIR"] = str(local_zig_cache)
    if linux_shm_writable and not os.environ.get("ZIG_GLOBAL_CACHE_DIR"):
        shm_zig_global = Path(f"/dev/shm/forersi-zig-global-cache-{os.getuid()}")
        try:
            shm_zig_global.mkdir(parents=True, exist_ok=True)
        except OSError:
            pass
        else:
            overrides["ZIG_GLOBAL_CACHE_DIR"] = str(shm_zig_global)
    if not os.environ.get("CARGO_BUILD_JOBS"):
        overrides["CARGO_BUILD_JOBS"] = "2"
    return overrides


def collect_packaged_tree_data_files(
    project_root: Path,
    source_subdir: str,
    install_prefix: str,
) -> list[tuple[str, list[str]]]:
    """Collect relative files under `source_subdir/` grouped by target directory under `install_prefix`."""
    tree_root = project_root / source_subdir
    if not tree_root.is_dir():
        return []
    grouped: dict[str, list[str]] = {}
    for file_path in sorted(tree_root.rglob("*")):
        rel_parts = file_path.relative_to(tree_root).parts
        if (
            not file_path.is_file()
            or file_path.is_symlink()
            or file_path.name.startswith(".")
            or file_path.name.endswith((".pyc", ".pyo", ".local.md"))
            or "__pycache__" in rel_parts
            or any(part.startswith(".") for part in rel_parts[:-1])
        ):
            continue
        rel_file = file_path.relative_to(project_root).as_posix()
        rel_parent = file_path.parent.relative_to(tree_root).as_posix()
        install_dir = install_prefix if rel_parent == "." else f"{install_prefix}/{rel_parent}"
        grouped.setdefault(install_dir, []).append(rel_file)
    return list(grouped.items())


def collect_packaged_skills_data_files(project_root: Path) -> list[tuple[str, list[str]]]:
    """Collect relative files under `skills/` grouped by target directory under `share/forersi/skills`."""
    return collect_packaged_tree_data_files(project_root, "skills", "share/forersi/skills")


def collect_packaged_knowledge_data_files(project_root: Path) -> list[tuple[str, list[str]]]:
    """Collect relative files under `knowledge/` grouped under `share/forersi/knowledge`."""
    return collect_packaged_tree_data_files(
        project_root,
        "knowledge",
        "share/forersi/knowledge",
    )


root = Path(__file__).parent
with (root / "pyproject.toml").open("rb") as source:
    project = tomllib.load(source)["project"]
with (root / "terminal/rust-toolchain.toml").open("rb") as source:
    toolchain = tomllib.load(source)["toolchain"]["channel"]

# Cargo owns compilation; wheel data installs the private executable in both
# regular and editable environments. Only project.scripts adds a PATH command.
setup(
    distclass=DataDistribution,
    long_description=build_pypi_readme(root / "README.md", project["version"]),
    long_description_content_type="text/markdown",
    data_files=[
        (
            "libexec/forersi",
            [
                # Companion runtime scripts mirrored by `stage_runtime_asset` with `libexec/` fallback.
                "src/forersi/agent_runtimes/pi/herdr-agent-state.ts",
                "src/forersi/agent_runtimes/pi/tool_mcp.ts",
                "src/forersi/agent_runtimes/pi/ipc.ts",
                "src/forersi/agent_runtimes/pi/context_window.ts",
                "src/forersi/agent_runtimes/pi/login.ts",
                "src/forersi/agent_runtimes/tools/tool_stdio.py",
                "src/forersi/agent_runtimes/antigravity/agy_launch.py",
                "src/forersi/agent_runtimes/antigravity/native_status.py",
                "src/forersi/agent_runtimes/antigravity/turn_events.py",
            ],
        ),
        (
            "libexec/forersi/turn_events/.claude-plugin",
            [
                "src/forersi/agent_runtimes/claude_code/turn_events/.claude-plugin/plugin.json",
            ],
        ),
        (
            "libexec/forersi/turn_events/hooks",
            [
                "src/forersi/agent_runtimes/claude_code/turn_events/hooks/hooks.json",
                "src/forersi/agent_runtimes/claude_code/turn_events/hooks/input_stream.py",
                "src/forersi/agent_runtimes/claude_code/turn_events/hooks/register.js",
            ],
        ),
        (
            "share/forersi/tasks/kaggle",
            [
                "tasks/kaggle/house-prices-cpu.md",
                "tasks/kaggle/house-prices-cpu_zh.md",
            ],
        ),
        (
            "share/forersi/tasks/kaggle/data",
            [
                "tasks/kaggle/data/ames_housing.csv.gz",
                "tasks/kaggle/data/LICENSE-MODELDATA-MIT.txt",
            ],
        ),
        *collect_packaged_skills_data_files(root),
        *collect_packaged_knowledge_data_files(root),
    ],
    rust_extensions=[
        RustExtension(
            target="forersi-terminal",
            path=str(root / "terminal/Cargo.toml"),
            binding=Binding.Exec,
            cargo_manifest_args=[
                "--locked",
                "--config",
                str(root / "terminal/.cargo/config.toml"),
            ],
            env={
                **os.environ,
                **local_shared_build_env(root),
                "RUSTUP_TOOLCHAIN": os.environ.get("RUSTUP_TOOLCHAIN") or toolchain,
                "FORERSI_VERSION": project["version"],
            },
        ),
    ],
    cmdclass={"bdist_wheel": PlatformWheel, "build_rust": BuildTerminalData},
)
