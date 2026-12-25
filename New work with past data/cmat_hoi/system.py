"""Keep Windows awake while a long job runs (no system settings are changed).

Uses SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED): idle sleep is
blocked only while the calling process is alive; Windows restores normal power
behaviour automatically when it exits. (Closing a laptop lid can still force
sleep, depending on the lid-close setting.) No-op on other platforms.
"""

import sys

ES_CONTINUOUS = 0x80000000
ES_SYSTEM_REQUIRED = 0x00000001


def keep_awake() -> bool:
    if sys.platform != "win32":
        return False
    try:
        import ctypes
        return bool(ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED))
    except Exception:
        return False
