"""Run a command and keep Windows from suspending on idle until it ends.

    uv run python tools/keep_awake.py sh tools/fila_fase_1_5.sh

Uses SetThreadExecutionState: the request dies with this process, so no power setting of the
machine changes. It does not stop the user from suspending or shutting down by hand.
"""

from __future__ import annotations

import ctypes
import subprocess
import sys

ES_CONTINUOUS = 0x80000000
ES_SYSTEM_REQUIRED = 0x00000001


def main() -> int:
    if len(sys.argv) < 2:
        print("uso: keep_awake.py COMANDO [ARGUMENTOS...]")
        return 2
    if not ctypes.windll.kernel32.SetThreadExecutionState(
        ctypes.c_uint(ES_CONTINUOUS | ES_SYSTEM_REQUIRED)
    ):
        print("aviso: o Windows recusou o pedido para não suspender", flush=True)
    return subprocess.run(sys.argv[1:]).returncode


if __name__ == "__main__":
    sys.exit(main())
