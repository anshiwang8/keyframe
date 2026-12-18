"""Focused mocked tests for the deadline_idle readiness probe (no real probing)."""

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

_spec = importlib.util.spec_from_file_location(
    "deadline_idle", Path(__file__).resolve().parents[1] / "scripts" / "deadline_idle.py"
)
mod = importlib.util.module_from_spec(_spec)
assert _spec.loader is not None
sys.modules["deadline_idle"] = mod
_spec.loader.exec_module(mod)


def _win_only(monkeypatch):
    """Pin the module's platform flag so Windows paths run on the Linux CI runner.

    Monkeypatches the module constant IS_WINDOWS, never global os.name (which would
    affect pathlib and other stdlib internals for the duration of the test).
    """
    monkeypatch.setattr(mod, "IS_WINDOWS", True)


def _win_off(monkeypatch):
    """Simulate a non-Windows host for the module's guards without touching os.name."""
    monkeypatch.setattr(mod, "IS_WINDOWS", False)


def _patch(monkeypatch, *, ac=True, idle=3600.0, cpu=0.2, gpu=None, gpu_fail=False):
    _win_only(monkeypatch)
    monkeypatch.setattr(mod, "_on_ac", lambda: ac)
    monkeypatch.setattr(mod, "_idle_seconds", lambda: idle)
    monkeypatch.setattr(mod, "_cpu_cores", lambda: cpu)
    if gpu_fail:
        monkeypatch.setattr(mod, "_run_counters", lambda: None)
    else:
        monkeypatch.setattr(
            mod, "_run_counters", lambda: gpu if gpu is not None else [{"eng": 1.0}]
        )


def test_free(monkeypatch):
    _patch(monkeypatch)
    ok, why = mod.check()
    assert ok and "idle" in why


def test_busy_cpu_and_gpu(monkeypatch):
    _patch(monkeypatch, cpu=2.5)
    ok, why = mod.check()
    assert not ok and "cpu" in why
    _patch(monkeypatch, gpu=[{"eng": 5.0}, {"eng": 42.0}])
    ok, why = mod.check()
    assert not ok and "gpu" in why


def test_lost_ac(monkeypatch):
    _patch(monkeypatch)
    calls = iter([True, False])  # AC drops on the post-GPU recheck
    monkeypatch.setattr(mod, "_on_ac", lambda: next(calls))
    ok, why = mod.check()
    assert not ok and "ac" in why.lower()
    _patch(monkeypatch, ac=False)
    ok, why = mod.check()
    assert not ok and "ac" in why.lower()


def test_failed_probe_fails_closed(monkeypatch):
    _patch(monkeypatch, gpu_fail=True)
    ok, why = mod.check()
    assert not ok and "failed" in why
    monkeypatch.setattr(mod, "_idle_seconds", lambda: (_ for _ in ()).throw(OSError("boom")))
    ok, why = mod.check()
    assert not ok and "error" in why


def test_input_reset_blocks(monkeypatch):
    _patch(monkeypatch, idle=5.0)
    ok, why = mod.check()
    assert not ok and "input" in why
    ids = iter([3600.0, 2.0])  # input arrives during the GPU sampling window
    monkeypatch.setattr(mod, "_idle_seconds", lambda: next(ids))
    ok, why = mod.check()
    assert not ok and "during probe" in why


def _row(inst: str, v) -> str:
    """One Get-Counter row as the probe emits it: b64(utf8 path)|value."""
    import base64

    path = "\\\\host" + chr(92) + "gpu engine(" + inst + ")" + chr(92) + "utilization percentage"
    b64 = base64.b64encode(path.encode("utf-8")).decode("ascii")
    return b64 + "|" + repr(float(v))


def _sample(vals):
    """One sample line: rows joined by ';'; two pids share the 3D engine."""
    eng = "luid_0x0_0x1_phys_0_eng_0_engtype_3d"
    comp = "luid_0x0_0x1_phys_0_eng_2_engtype_compute 0"
    return ";".join(
        [
            _row("pid_1234_" + eng, vals[0]),
            _row("pid_999_" + eng, vals[1]),
            _row("pid_1234_" + comp, vals[2]),
        ]
    )


def _stdout(samples):
    return "\n".join(_sample(s) for s in samples)


def test_counter_parser_groups_pids(monkeypatch):
    # pids on one engine merge (sum), a late pid appears in sample 3, pid_999 vanishes in 2.
    _win_only(monkeypatch)
    s1, s2, s3 = (7.0, 3.0, 4.0), (2.0, 0.0, 0.0), (20.0, 30.0, 0.0)
    fake = MagicMock()
    fake.run.return_value = SimpleNamespace(returncode=0, stdout=_stdout([s1, s2, s3]), stderr="")
    monkeypatch.setattr(mod.subprocess, "run", fake.run)
    res = mod._run_counters()
    assert res is not None and len(res) == 3
    e3d = "luid_0x0_0x1_phys_0_eng_0_engtype_3d"
    ecomp = "luid_0x0_0x1_phys_0_eng_2_engtype_compute 0"
    assert set(res[0]) == {e3d, ecomp}
    assert res[0][e3d] == 10.0  # pids merged onto the engine (7 + 3)
    assert res[0][ecomp] == 4.0
    assert res[1][e3d] == 2.0  # vanished pid rows handled
    assert res[2][e3d] == 50.0  # late-appearing pid raises the engine (20 + 30)

    # an engine absent from sample 1 (no process using it yet) must still count later
    video = "luid_0x0_0x1_phys_0_eng_5_engtype_videodecode"
    late = _stdout([s1, s2]) + "\n" + _sample(s3) + ";" + _row("pid_77_" + video, 60.0)
    fake.run.return_value = SimpleNamespace(returncode=0, stdout=late, stderr="")
    res = mod._run_counters()
    assert res is not None and res[2][video] == 60.0 and res[0][video] == 0.0

    fake.run.return_value = SimpleNamespace(returncode=1, stdout="", stderr="nope")
    assert mod._run_counters() is None
    fake.run.side_effect = OSError("no powershell")
    assert mod._run_counters() is None
    fake.run.side_effect = None
    # too few samples -> invalid probe, treated as busy
    fake.run.return_value = SimpleNamespace(returncode=0, stdout=_stdout([s1, s2]), stderr="")
    assert mod._run_counters() is None
    # unparseable row -> fail closed
    bad = _stdout([s1, s2, s3]) + "\nzz|1.00"
    fake.run.return_value = SimpleNamespace(returncode=0, stdout=bad, stderr="")
    assert mod._run_counters() is None
    # a row whose path has no recognizable instance -> fail closed
    weird = ("h" * 8) + "|1.00"
    fake.run.return_value = SimpleNamespace(
        returncode=0, stdout="\n".join([weird] + _stdout([s2, s3]).splitlines()), stderr=""
    )
    assert mod._run_counters() is None


def test_no_create_no_window_on_other_platforms(monkeypatch):
    # Simulate Linux: subprocess.CREATE_NO_WINDOW absent while the module believes it
    # runs on Windows. The mocked run must not receive creationflags, parsing must work.
    _win_only(monkeypatch)
    monkeypatch.delattr(mod.subprocess, "CREATE_NO_WINDOW", raising=False)
    s = (7.0, 3.0, 4.0)
    fake = MagicMock()
    fake.run.return_value = SimpleNamespace(
        returncode=0, stdout="\n".join([_sample(s)] * 3), stderr=""
    )
    monkeypatch.setattr(mod.subprocess, "run", fake.run)
    res = mod._run_counters()
    assert res is not None and len(res) == 3
    kwargs = fake.run.call_args.kwargs
    assert "creationflags" not in kwargs

    # Live non-Windows run: refuse to spawn PowerShell at all (fail closed).
    _win_off(monkeypatch)
    fake.run.reset_mock()
    assert mod._run_counters() is None
    fake.run.assert_not_called()


def test_non_windows_check_fails_closed_without_probing(monkeypatch):
    # check() on a non-probe host must fail closed without touching Win32/psutil/etc.
    _win_off(monkeypatch)

    def boom():
        raise AssertionError("must not probe on non-Windows")

    monkeypatch.setattr(mod, "_on_ac", boom)
    monkeypatch.setattr(mod, "_idle_seconds", boom)
    monkeypatch.setattr(mod, "_cpu_cores", boom)
    monkeypatch.setattr(mod, "_run_counters", boom)
    ok, why = mod.check()
    assert not ok and "windows" in why.lower()


def test_invalid_cooked_values_fail_closed(monkeypatch):
    # NaN/inf/negative cooked values are faults, not idle readings.
    _win_only(monkeypatch)
    eng = "luid_0x0_0x1_phys_0_eng_0_engtype_3d"

    def raw_row(inst, raw):
        import base64

        path = (
            "\\\\host" + chr(92) + "gpu engine(" + inst + ")" + chr(92) + "utilization percentage"
        )
        b64 = base64.b64encode(path.encode("utf-8")).decode("ascii")
        return b64 + "|" + raw

    line = raw_row("pid_1_" + eng, "nan")
    lines = "\n".join([line] * 3)
    fake = MagicMock()
    fake.run.return_value = SimpleNamespace(returncode=0, stdout=lines, stderr="")
    monkeypatch.setattr(mod.subprocess, "run", fake.run)
    assert mod._run_counters() is None
    for raw in ("inf", "-inf", "-0.01"):
        line = raw_row("pid_1_" + eng, raw)
        fake.run.return_value = SimpleNamespace(
            returncode=0, stdout="\n".join([line] * 3), stderr=""
        )
        assert mod._run_counters() is None
    # a finite 0-value row is still fine (sanity: only bad values rejected)
    line = raw_row("pid_1_" + eng, "0.00")
    fake.run.return_value = SimpleNamespace(returncode=0, stdout="\n".join([line] * 3), stderr="")
    res = mod._run_counters()
    assert res is not None and all(d[eng] == 0.0 for d in res)


def test_counter_status_error_sentinel_fails_closed(monkeypatch):
    # The PS script rejects counters whose Status is neither 0 (VALID_DATA) nor
    # 1 (NEW_DATA), emitting an "ERR" line -> probe invalid.
    _win_only(monkeypatch)
    s = (7.0, 3.0, 4.0)
    lines = "\n".join([_sample(s), "ERR", _sample(s)])
    fake = MagicMock()
    fake.run.return_value = SimpleNamespace(returncode=0, stdout=lines, stderr="")
    monkeypatch.setattr(mod.subprocess, "run", fake.run)
    assert mod._run_counters() is None
    # the script itself must filter Status to 0/1 (no invented properties)
    joined = " ".join(str(part) for part in fake.run.call_args.args[-1])
    assert "$_.Status -ne 0 -and $_.Status -ne 1" in joined
    assert "ValidValue" not in joined
    assert "'ERR'" in joined


def test_counter_stderr_partial_error_fails_closed(monkeypatch):
    # Get-Counter partial/status errors exit 0 but write stderr -> whole probe invalid.
    _win_only(monkeypatch)
    s = (7.0, 3.0, 4.0)
    fake = MagicMock()
    fake.run.return_value = SimpleNamespace(
        returncode=0,
        stdout="\n".join([_sample(s)] * 3),
        stderr="WARNING: Data '01/01/2026 12:00:00 AM' : The counter with an invalid status",
    )
    monkeypatch.setattr(mod.subprocess, "run", fake.run)
    assert mod._run_counters() is None
