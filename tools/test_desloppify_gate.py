"""The desloppify gate can fail: a new finding fails it, moved lines and fixes do not."""

import collections
import json
import tempfile
from pathlib import Path

from desloppify_gate import compare, open_findings


def state(*keys, status="open"):
    return {"work_items": {k: {"status": status, "suppressed": False} for k in keys}}


with tempfile.TemporaryDirectory() as tmp:
    d = Path(tmp)
    (d / "state-python.json").write_text(
        json.dumps(
            state(
                "security::a.py::security::log_sensitive::a.py::230",
                "security::a.py::security::log_sensitive::a.py::240",
                "structural::b.py",
            )
        ),
        encoding="utf-8",
    )
    (d / "state-typescript.json").write_text(json.dumps(state("smells::c.ts::x", status="fixed")), encoding="utf-8")
    found = open_findings(d)

assert found == {"security::a.py::security::log_sensitive::a.py": 2, "structural::b.py": 1}, found
baseline = collections.Counter(found)

# The same findings on other lines: nothing new.
assert compare(baseline, found) == (collections.Counter(), collections.Counter())
# A third of the same kind in the same file is new, even with another one fixed elsewhere.
more = collections.Counter({"security::a.py::security::log_sensitive::a.py": 3})
new, gone = compare(baseline, more)
assert new == {"security::a.py::security::log_sensitive::a.py": 1} and gone == {"structural::b.py": 1}
print("desloppify gate: ok")
