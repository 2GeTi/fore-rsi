# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Self-contained stdlib SSH stdio responder package and remote single-payload bundler.

Organizes the remote responder into seven strictly acyclic Python 3.8+ stdlib modules
(`primitives`, `host_env`, `session_state`, `harness_streams`, `delta_sync`, `controls`,
`responder`) while preserving single-line `ssh -T` stdin bootstrap via
`build_remote_responder_bundle()` with zero remote temp files or `sys.path` requirements.
"""

from __future__ import annotations

from importlib import resources

from .host_env import resolve_workflow_record_python, sample_host_resources
from .primitives import (
    INNER_MIRROR_PREFIX,
    REMOTE_HOST_RESOURCES_RELATIVE_PATH,
    REMOTE_PROTOCOL_PREFIX,
)
from .responder import run_remote_stdio_responder

__all__ = [
    "INNER_MIRROR_PREFIX",
    "REMOTE_HOST_RESOURCES_RELATIVE_PATH",
    "REMOTE_PROTOCOL_PREFIX",
    "build_remote_responder_bundle",
    "resolve_workflow_record_python",
    "run_remote_stdio_responder",
    "sample_host_resources",
]

# Topological module load order matching the package's acyclic dependency DAG.
_BUNDLE_MODULE_ORDER: tuple[str, ...] = (
    "primitives",
    "host_env",
    "session_state",
    "harness_streams",
    "delta_sync",
    "controls",
    "responder",
)

_REMOTE_BUNDLE_LOADER = """
import sys
import types

_PKG = "_forersi_remote_responder"
_pkg_module = types.ModuleType(_PKG)
_pkg_module.__path__ = []
_pkg_module.__package__ = _PKG
sys.modules[_PKG] = _pkg_module

for _mod_name, _mod_source in _BUNDLE_MODULES:
    _full_name = f"{_PKG}.{_mod_name}"
    _module = types.ModuleType(_full_name)
    _module.__package__ = _PKG
    _module.__file__ = f"remote_responder/{_mod_name}.py"
    sys.modules[_full_name] = _module
    setattr(_pkg_module, _mod_name, _module)
    exec(compile(_mod_source, _module.__file__, "exec"), _module.__dict__)

if __name__ == "__main__":
    sys.modules[f"{_PKG}.responder"].run_remote_stdio_responder()
""".lstrip()


def build_remote_responder_bundle() -> bytes:
    """Assemble the seven stdlib responder modules into one executable UTF-8 Python 3.8+ script.

    Called by `forersi.sessions.remote_mirror.protocol.open_remote_responder_handshake` so remote hosts
    run the exact package source in memory over `ssh -T` stdin without writing temporary files or
    requiring `forersi` on the remote Python's `sys.path`.
    """
    package_root = resources.files(__name__)
    entries = [
        (module_name, (package_root / f"{module_name}.py").read_text(encoding="utf-8"))
        for module_name in _BUNDLE_MODULE_ORDER
    ]
    script = f"_BUNDLE_MODULES = {entries!r}\n{_REMOTE_BUNDLE_LOADER}"
    return script.encode("utf-8")
