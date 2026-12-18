"""Windows readiness probe for timed benchmarks: one cheap, non-blocking check.

READY requires: AC power, >=3 min without keyboard/mouse input, low CPU, and all
GPU engines (3D/compute/others, grouped per engine across PIDs) <=10% busy over
3 one-second Get-Counter samples. Fails closed on any error. Exit 0 either way.
"""

from __future__ import annotations

import base64
import ctypes
import math
import os
import subprocess
import sys
import time

IS_WINDOWS = os.name == "nt"  # module-local platform flag; tests monkeypatch this

MIN_IDLE_S = 180.0
MAX_CPU_CORES = 1.0
MAX_GPU_PCT = 10.0
SAMPLES = 3
SAMPLE_INTERVAL_S = 1.0
CTR_TIMEOUT_S = 25.0

COUNTERS = [r"\GPU Engine(*)\Utilization Percentage"]
TOTAL_SUFFIX = "_total"  # Get-Counter appends this to per-process engine instances
_PS_ERROR = "ERR"  # sentinel line the PS script emits on a bad counter status/value


def _idle_seconds() -> float:
    """Seconds since last keyboard/mouse input (DWORD wrap-safe; duration only)."""

    if not IS_WINDOWS:  # no Win32 user32/kernel32 here: fail closed, never probe
        raise OSError("input-idle probe requires Windows")

    class LASTINPUTINFO(ctypes.Structure):
        _fields_ = [("cbSize", ctypes.c_uint32), ("dwTime", ctypes.c_uint32)]

    user32 = ctypes.windll.user32
    kernel32 = ctypes.windll.kernel32
    kernel32.GetTickCount.restype = ctypes.c_uint32
    info = LASTINPUTINFO()
    info.cbSize = ctypes.sizeof(info)
    if not user32.GetLastInputInfo(ctypes.byref(info)):
        raise OSError("GetLastInputInfo failed")
    return ((kernel32.GetTickCount() - info.dwTime) & 0xFFFFFFFF) / 1000.0


def _on_ac() -> bool:
    import psutil

    batt = psutil.sensors_battery()
    return batt is not None and bool(batt.power_plugged)


def _cpu_cores() -> float:
    import psutil

    t0 = psutil.cpu_times()
    time.sleep(SAMPLE_INTERVAL_S)
    t1 = psutil.cpu_times()
    busy = (t1.user - t0.user) + (t1.system - t0.system)
    return busy / SAMPLE_INTERVAL_S


def _run_counters() -> list[dict[str, float]] | None:
    """3 samples of per-engine GPU utilization; None if any sample fails."""
    # PowerShell owns the sample boundaries: one output line per 1-second sample,
    # rows joined by ';' as "<base64(UTF-8 counter path)>|<value>". Base64 keeps
    # parsing free of backslashes/parens/localization and transport mangling.
    # Per-sample scrape: ANY counter whose Status is neither PDH_CSTATUS_VALID_DATA (0)
    # nor PDH_CSTATUS_NEW_DATA (1) is a fault: emit "ERR" so the probe fails closed
    # rather than treating a partial error as idle.
    cmd = [
        "powershell.exe",
        "-NoProfile",
        "-NonInteractive",
        "-Command",
        "$ProgressPreference='SilentlyContinue'; $all=@(); for ($i=0; $i -lt %d; $i++) {"
        ' $cs=(Get-Counter -Counter "%s" -SampleInterval %.1f -MaxSamples 1).'
        " CounterSamples;"
        " if ($cs | Where-Object {$_.Status -ne 0 -and $_.Status -ne 1}) {'ERR'; exit 0};"
        " $rows=$cs | ForEach-Object {"
        " $b=[Convert]::ToBase64String([Text.Encoding]::UTF8.GetBytes($_.Path));"
        " $b+'|'+('{0:F2}' -f $_.CookedValue)};"
        " $all+=($rows -join ';')};"
        " $all -join [Environment]::NewLine" % (SAMPLES, COUNTERS[0], SAMPLE_INTERVAL_S),
    ]
    if not IS_WINDOWS:  # PowerShell Get-Counter is Windows-only: fail closed
        return None
    try:
        # CREATE_NO_WINDOW exists only on Windows; mocked runs must work on Linux CI.
        popen_kwargs = {}
        no_window = getattr(subprocess, "CREATE_NO_WINDOW", None)
        if no_window is not None:
            popen_kwargs["creationflags"] = no_window
        out = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=CTR_TIMEOUT_S,
            **popen_kwargs,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if out.returncode != 0:
        return None
    # Get-Counter can emit nonterminating errors (invalid/status paths, partial failure)
    # while still exiting 0 with usable rows: any stderr means the probe is a fault.
    if out.stderr and out.stderr.strip():
        return None
    sem = ";"
    pipe = "|"
    lines = [ln.strip() for ln in out.stdout.splitlines() if ln.strip()]
    if len(lines) != SAMPLES:
        return None
    if any(ln == _PS_ERROR for ln in lines):
        return None  # PS script flagged a bad counter status or invalid value
    samples: list[dict[str, float]] = []
    for ln in lines:
        agg: dict[str, float] = {}
        for row in ln.split(sem):
            f = row.split(pipe)
            if len(f) != 2:
                return None
            try:
                path = base64.b64decode(f[0], validate=True).decode("utf-8")
                v = float(f[1])
            except (ValueError, UnicodeDecodeError):
                return None
            if not math.isfinite(v) or v < 0.0:
                return None  # NaN/inf/negative cooked value: fault, not idle
            tok = _instance_tokens(path)
            if tok is None:
                return None  # unrecognized instance: whole probe invalid
            eng = _engine_from_tokens(tok)
            agg[eng] = agg.get(eng, 0.0) + v  # sum pid contributions per engine
        if not agg:
            return None
        samples.append(agg)
    # Engines appear only while some process uses them: keep every engine seen in any sample.
    order = list(dict.fromkeys(e for d in samples for e in d))
    return [{e: d.get(e, 0.0) for e in order} for d in samples]


def _instance_tokens(path: str) -> list[str] | None:
    """Instance-name tokens from "...engine(<instance>)\\counter"; None if unlike."""
    o = path.find("(")
    c = path.find(")", o) if o >= 0 else -1
    if o < 0 or c < 0:
        return None
    return path[o + 1 : c].split("_")


def _engine_from_tokens(tok: list[str]) -> str:
    """Engine identity: drop pid_<pid>_ prefix and _total, lowercase."""
    if tok[0] == "pid" and len(tok) > 2 and tok[1].isdigit():
        tok = tok[2:]  # merge all processes on one LUID/phys/engine
    return "_".join(tok).replace(TOTAL_SUFFIX, "").strip("_").lower() or TOTAL_SUFFIX


def check() -> tuple[bool, str]:
    """Return (ready, reason). Never raises; fails closed."""
    try:
        if not IS_WINDOWS:
            return False, "probe requires Windows (not a probe host)"
        if not _on_ac():
            return False, "not on AC power"
        idle = _idle_seconds()
        if idle < MIN_IDLE_S:
            return False, "input activity %.0fs ago (<%.0fs)" % (idle, MIN_IDLE_S)
        cpu = _cpu_cores()
        if cpu > MAX_CPU_CORES:
            return False, "cpu busy %.2f cores (>%.1f)" % (cpu, MAX_CPU_CORES)
        gpu = _run_counters()
        if gpu is None:
            return False, "gpu counter probe failed"
        worst = max(max(d.values()) for d in gpu)
        if worst > MAX_GPU_PCT:
            return False, "gpu engine busy %.1f%% (>%.0f%%)" % (worst, MAX_GPU_PCT)
        if not _on_ac():
            return False, "ac power lost during probe"
        idle2 = _idle_seconds()
        if idle2 < MIN_IDLE_S:
            return False, "input activity during probe (%.0fs)" % idle2
        return True, "idle %.0fs, cpu %.2f cores, gpu max %.1f%%" % (idle2, cpu, worst)
    except Exception as exc:  # fail closed
        return False, "probe error: %s: %s" % (type(exc).__name__, exc)


if __name__ == "__main__":
    ready, why = check()
    print(("READY " if ready else "BUSY ") + why)
    sys.exit(0)
