"""desloppify ratchet: fail the build on any finding the committed baseline does not list.

desloppify (https://github.com/peteromallet/desloppify) scores the code but never fails a build,
and it has no baseline of its own. This reads the state its scan leaves in .desloppify/ and
compares the open findings with .desloppify-baseline.json:

    PYTHONHASHSEED=0 desloppify scan --path . --profile ci --no-badge
    python tools/desloppify_gate.py            # exit 1 on a new finding
    python tools/desloppify_gate.py --update   # rewrite the baseline after paying findings down

A finding is keyed by its desloppify id without line numbers, so code moving up or down a file
does not count as new; two of the same kind in one file count twice. Scan with the
hash seed fixed, and on Linux like CI, or the baseline will not match CI's scan.
"""

import argparse
import collections
import json
import os
import re
from pathlib import Path

BASELINE = Path(".desloppify-baseline.json")
LINE_NUMBER = re.compile(r"::\d+(?=::|$)")


def _atomic_write(path: Path, content: str) -> None:
    tmp = path.with_suffix(f"{path.suffix}.tmp")
    tmp.write_text(content, encoding="utf-8")
    os.replace(tmp, path)


def open_findings(state_dir: Path = Path(".desloppify")) -> collections.Counter:
    states = sorted(state_dir.glob("state-*.json"))
    if not states:
        raise RuntimeError(f"no desloppify state in {state_dir}/: run `desloppify scan` first")
    found = collections.Counter()
    for state in states:
        items = json.loads(state.read_text(encoding="utf-8"))["work_items"]
        for key, item in items.items():
            if item.get("status") == "open" and not item.get("suppressed"):
                found[LINE_NUMBER.sub("", key)] += 1
    return found


def compare(
    baseline: collections.Counter, current: collections.Counter
) -> tuple[collections.Counter, collections.Counter]:
    """Return (new, gone): findings above the baseline, and baseline findings no longer there."""
    return current - baseline, baseline - current


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--update", action="store_true", help="write the current findings as the baseline")
    args = parser.parse_args()

    current = open_findings()
    if args.update:
        _atomic_write(BASELINE, json.dumps(dict(sorted(current.items())), indent=1) + "\n")
        print(f"{BASELINE}: {sum(current.values())} findings")
        return 0

    baseline = collections.Counter(json.loads(BASELINE.read_text(encoding="utf-8")))
    new, gone = compare(baseline, current)
    for key, count in sorted(new.items()):
        print(f"NEW {key}" + (f"  (x{count})" if count > 1 else ""))
    if gone:
        print(
            f"{sum(gone.values())} baseline findings are fixed: run `python tools/desloppify_gate.py --update`"
            " and commit the baseline so they cannot come back."
        )
    if new:
        print(
            f"\n{sum(new.values())} new desloppify findings. Fix them (`desloppify show <detector>`"
            " explains each), or, for a deliberate exception, add it to the baseline with --update."
        )
        return 1
    print(f"desloppify: no new findings ({sum(current.values())} open, all in the baseline)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
