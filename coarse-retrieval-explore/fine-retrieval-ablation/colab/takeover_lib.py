"""Small parsers for the Colab takeover scripts (offline-testable).
  takeover_lib.py fraction FILE|-          max checkpoint fraction in a log.jsonl (0.0 if none)
  takeover_lib.py released LSJSON          exit 0 if a RELEASED_* file is newer than TAKEOVER (rclone lsjson of live/)
  takeover_lib.py quiet LSJSON SECONDS     exit 0 if no run file under live/<run>/ changed in the last SECONDS
"""
import json
import re
import sys
from datetime import datetime, timezone


def max_fraction(lines):
    best = 0.0
    for ln in lines:
        try:
            d = json.loads(ln)
        except ValueError:
            continue
        if isinstance(d, dict) and d.get("event") == "checkpoint":
            try:
                best = max(best, float(d.get("fraction", 0.0)))
            except (TypeError, ValueError):
                pass
    return best


def parse_ts(s):
    s = re.sub(r"(\.\d{6})\d+", r"\1", s.replace("Z", "+00:00"))
    return datetime.fromisoformat(s).astimezone(timezone.utc)


def released_after_takeover(entries):
    t = [parse_ts(e["ModTime"]) for e in entries if e["Path"] == "TAKEOVER"]
    if not t:
        return False
    return any(parse_ts(e["ModTime"]) > t[0] for e in entries if e["Path"].startswith("RELEASED_"))


def quiet_for(entries, seconds, now=None):
    now = now or datetime.now(timezone.utc)
    for e in entries:
        if "/" not in e["Path"]:      # top-level markers (TAKEOVER, RELEASED_*, CHAIN_DONE) are not training output
            continue
        if (now - parse_ts(e["ModTime"])).total_seconds() < seconds:
            return False
    return True


def main(argv):
    cmd = argv[1]
    if cmd == "fraction":
        f = sys.stdin if argv[2] == "-" else open(argv[2])
        print(f"{max_fraction(f):.4f}")
        return 0
    entries = json.load(open(argv[2]))
    if cmd == "released":
        return 0 if released_after_takeover(entries) else 1
    if cmd == "quiet":
        return 0 if quiet_for(entries, float(argv[3])) else 1
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv))
