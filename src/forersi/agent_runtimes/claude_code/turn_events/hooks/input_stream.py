# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Pipe the member's loopback input stream into the Claude mod's native process reader."""

import sys
from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import ProxyHandler, build_opener

__all__ = ["stream_member_inputs"]


def stream_member_inputs(address_file: Path) -> None:
    """Connect to the member's loopback `/inputs` route and forward NDJSON lines to stdout."""
    address = urlsplit(address_file.read_text(encoding="utf-8").strip())
    if address.scheme != "http" or address.hostname != "127.0.0.1" or address.port is None:
        raise ValueError("ForeRSI input stream requires a local workflow address.")
    capability_root = address.path.rsplit("/", 1)[0]
    url = f"http://127.0.0.1:{address.port}{capability_root}/inputs"
    with build_opener(ProxyHandler({})).open(url) as stream:
        for line in stream:
            sys.stdout.buffer.write(line)
            sys.stdout.buffer.flush()


if __name__ == "__main__":
    stream_member_inputs(Path(sys.argv[1]))
