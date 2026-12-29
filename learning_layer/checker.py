"""Sandboxed execution of candidate code against a task's hidden cases.

The candidate source plus a result-reporting runner is executed in a separate
isolated interpreter (``python -I``: no site-packages, no env hooks, no cwd on
sys.path) with a hard timeout. Each case reports structured evidence — args,
expected, got, exception — because the distiller mines those failure shapes.

The eval is real: pass/fail comes from actually running the code, never from
any metadata about the task.
"""

from __future__ import annotations

import json
import subprocess
import sys

MARKER = "###LL###"

_RUNNER_BODY = """
_ll_f = globals().get(_LL_FN)
_ll_out = []
if _ll_f is None:
    print(_LL_MARKER + _ll_json.dumps({"fatal": "function %s is not defined" % _LL_FN}))
else:
    for _ll_i, _ll_case in enumerate(_LL_CASES):
        _ll_rec = {
            "case": _ll_i,
            "args": repr(tuple(_ll_case["args"])),
            "expected": repr(_ll_case["expected"]),
            "got": None,
            "exception": None,
            "message": None,
            "ok": False,
        }
        try:
            _ll_got = _ll_f(*_ll_case["args"])
            _ll_rec["got"] = repr(_ll_got)
            _ll_rec["ok"] = (_ll_got == _ll_case["expected"]) and (
                isinstance(_ll_got, bool) == isinstance(_ll_case["expected"], bool)
            )
        except Exception as _ll_e:
            _ll_rec["exception"] = type(_ll_e).__name__
            _ll_rec["message"] = str(_ll_e)[:200]
        _ll_out.append(_ll_rec)
    print(_LL_MARKER + _ll_json.dumps({"results": _ll_out}))
"""


def run_checks(source: str, fn_name: str, cases: list[dict], timeout: float = 10.0) -> dict:
    """Execute *source* against *cases*; return a structured outcome document.

    Outcome statuses (matching cl-layer vocabulary):
      completed — every case passed
      failed    — ran, but at least one case failed
      error     — did not produce results (syntax error, crash, timeout,
                  missing function)
    """
    total = len(cases)
    script = (
        source
        + "\n\n"
        + "import json as _ll_json\n"
        + f"_LL_CASES = _ll_json.loads({json.dumps(json.dumps(cases))})\n"
        + f"_LL_FN = {fn_name!r}\n"
        + f"_LL_MARKER = {MARKER!r}\n"
        + _RUNNER_BODY
    )
    try:
        proc = subprocess.run(
            [sys.executable, "-I", "-c", script],
            capture_output=True,
            text=True,
            timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        return _error_outcome(total, "timeout after %.1fs" % timeout)

    lines = [l for l in proc.stdout.splitlines() if l.startswith(MARKER)]
    if not lines:
        detail = (proc.stderr or "").strip().splitlines()
        return _error_outcome(total, detail[-1][:200] if detail else "no result marker emitted")

    payload = json.loads(lines[-1][len(MARKER):])
    if "fatal" in payload:
        return _error_outcome(total, payload["fatal"])

    results = payload["results"]
    passed = sum(1 for r in results if r["ok"])
    return {
        "status": "completed" if passed == total else "failed",
        "passed": passed,
        "total": total,
        "error": None,
        "cases": results,
    }


def _error_outcome(total: int, message: str) -> dict:
    return {"status": "error", "passed": 0, "total": total, "error": message, "cases": []}


def failures(outcome: dict) -> list[dict]:
    """The failing case records of an outcome (empty for error outcomes)."""
    return [c for c in outcome.get("cases", []) if not c["ok"]]
