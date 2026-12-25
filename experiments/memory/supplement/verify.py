"""Recompute the published metrics with standard Python. No weights, simulator or NumPy."""

import gzip
import json
import math
import sys
from collections import defaultdict
from statistics import mean

from closed import MODELS, OUT, summarize


def read(name):
    return json.loads((OUT / (name + ".json")).read_text(encoding="utf-8"))


def lines(name):
    with gzip.open(OUT / (name + ".jsonl.gz"), "rt", encoding="utf-8") as f:
        yield from map(json.loads, f)


def check(cond, what):
    if not cond:
        raise ValueError(what)


def pct(a, q):
    a = sorted(a)
    x = (len(a) - 1) * q
    return a[int(x)] + (a[math.ceil(x)] - a[int(x)]) * (x - int(x))


def matrix():
    specs = read("matrix")
    check(set(specs) == {"radial", "strict", "axis", "oracle"}, "conditions")
    for variant, summary in specs.items():
        rows = defaultdict(list)
        reference = {}
        seen = set()
        for r in lines(variant):
            arm = (r["model"], str(r["noise"]), r["mode"])
            case = (r["regime"], r["seed"], r["family"], r["i"])
            check((arm, case) not in seen, "duplicate")
            seen.add((arm, case))
            check(
                r["regime"] in ("A", "B", "C", "D50", "D200", "D500")
                and r["seed"] in range(5)
                and r["family"] in range(4)
                and r["i"] in range(6),
                "case",
            )
            check(
                1 <= r["steps"] <= 4
                and r["steps"] == len(r["events"]) == len(r["actions"])
                and r["success"] == (r["events"][-1] == "OK")
                and 0 <= r["tokens"] <= 150
                and r["axis"] == (variant == "axis")
                and (r["hit"] or not r["stale"]),
                "rollout",
            )
            if r["mode"] == "B0":
                check(reference.setdefault(case, r["actions"]) == r["actions"], "B0 actions changed")
            rows[arm].append(r)
        check(len(seen) == 45360 and len(rows) == 63 and len(reference) == 720, "unpaired")
        for m in MODELS:
            for noise in ("0", "10", "20"):
                result = summary[m][noise]
                arms = result["arms"]
                for a in ("B0", "B1", "B2", "B3", "B4", "A1", "A2"):
                    rs = rows[m, noise, a]
                    check(len(rs) == 720, "incomplete arm")
                    for group, s in arms[a].items():

                        def keep(r):
                            g = r["regime"]
                            return (
                                group == "all"
                                or group == g
                                or (group == "BD" and g[0] in "BD")
                                or (group == "D" and g.startswith("D"))
                                or (group == "novel" and g == "C" and r["i"] >= 3)
                            )

                        sub = list(filter(keep, rs))
                        check(
                            (
                                len(sub),
                                sum(r["success"] for r in sub),
                                sum(r["hit"] for r in sub),
                                sum(r["stale"] for r in sub),
                                max(r["tokens"] for r in sub),
                            )
                            == tuple(s[k] for k in ("n", "wins", "hits", "stale", "max_tokens")),
                            (variant, m, a, group),
                        )
                        check(
                            all(math.isclose(mean(r[k] for r in sub), s[k]) for k in ("tokens", "steps"))
                            and math.isclose(pct([r["lookup_ms"] for r in sub], 0.95), s["p95_ms"]),
                            "continuous metrics",
                        )
                for a in ("B3", "B4"):
                    check(
                        math.isclose(
                            1 - arms[a]["BD"]["stale"] / arms["B1"]["BD"]["stale"], result["stale_reduction"][a]
                        ),
                        "stale",
                    )
                check(
                    math.isclose(
                        (arms["B4"]["novel"]["wins"] - arms["B3"]["novel"]["wins"]) * 100 / 60,
                        result["transfer_gain_pp"],
                    ),
                    "novel",
                )
        print(variant, len(seen))


def perception():
    summary = read("perception")
    frames = set()
    for stage in ("explore", "holdout"):
        rows = list(lines(stage))
        rgb = {r["rgb_sha256"] for r in rows}
        check(len(rgb) == 100 and not (frames & rgb) and len(rows) == 700, "unpaired views")
        frames.update(rgb)
        for name, s in summary[stage].items():
            assigned = {}
            seen = set()
            n = wrong = links = splits = repeats = 0
            for r in rows:
                target = r["truth"]
                if not target:
                    continue
                n += 1
                c = r["pred"][name]
                repeats += target in seen
                if c in assigned:
                    wrong += assigned[c] != target
                    links += 1
                else:
                    assigned[c] = target
                    splits += target in seen
                seen.add(target)
            check(n == 600 and s == dict(n=n, wrong=wrong, links=links, splits=splits, repeats=repeats), name)
    timings = read("latency")
    check(len({tuple(r["obs"] for r in v) for v in timings.values()}) == 1, "latency samples")
    for name, rs in timings.items():
        check(
            len(rs) == 140
            and all(
                math.isclose(pct([x["ms"] for x in rs], q), s)
                for q, s in zip([0.5, 0.95], summary["latency_ms"][name], strict=True)
            ),
            "latency",
        )
    print("identity", len(frames), "views")


def rotation():
    d = read("rotation")
    eligible = [r for r in d["records"] if r["eligible"]]
    check(len(eligible) == d["eligible"] and len(d["records"]) == d["n"], "receipts")
    for turn, result in d["turns"].items():
        raw = []
        for r in eligible:
            u, v = r["local"][:2]
            a = math.radians(r["yaw"])
            x, y = r["delta"][:2]
            check(
                math.dist((x, y), (u * math.cos(a) - v * math.sin(a), u * math.sin(a) + v * math.cos(a))) < 1e-12,
                "round trip",
            )
            raw.append(2000 * math.hypot(x, y) * math.sin(math.radians(int(turn) / 2)))
        check(
            sum(v > 9 for v in raw) == result["raw_over_9mm"]
            and result["max_local_mm"] < 1e-9
            and math.isclose(pct(raw, 0.5), result["raw_median_mm"], abs_tol=1e-10),
            "rotation",
        )
    print("rotation", len(eligible))


if __name__ == "__main__":
    matrix()
    perception()
    rotation()
    if "--components-only" not in sys.argv:
        check(summarize(read("closed")) == read("closed-summary"), "closed-loop summary")
        print("closed-loop 36/36")
