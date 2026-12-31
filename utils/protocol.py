"""Shared Dense-Haze protocol. Importing this module performs no I/O."""
import json
import math
from pathlib import Path
from statistics import mean
from tempfile import mkdtemp

ROOT = Path(__file__).resolve().parents[1]
TEST_IDS = ("12", *map(str, range(46, 56)))
SEED = 42


def training_ids(paired):
    expected = [f"{i:02d}" for i in range(1, 56)]
    if sorted(paired) != expected:
        raise ValueError("Expected exactly one pair per scene 01-55. "
                         f"Missing {sorted(set(expected) - set(paired))}, "
                         f"unexpected {sorted(set(paired) - set(expected))}.")
    return [sid for sid in expected if sid not in TEST_IDS]


def new_run(model):
    root = ROOT / "runs"
    root.mkdir(exist_ok=True)
    return Path(mkdtemp(prefix=model + "-", dir=root))


def summarize(rows):
    if [row["scene_id"] for row in rows] != list(TEST_IDS):
        raise ValueError("Expected each held-out scene exactly once in protocol order")
    averages = {}
    for method, scores in rows[0].items():
        if method == "scene_id":
            continue
        averages[method] = {}
        for metric in scores:
            values = [row[method][metric] for row in rows]
            # Never silently average over a smaller subset.
            averages[method][metric] = mean(values) if all(map(math.isfinite, values)) else None
    return averages


def save_report(directory, model, rows, **metadata):
    averages = summarize(rows)
    for method, scores in averages.items():
        print(method, scores)
    clean = []
    for row in rows:
        entry = {"scene_id": row["scene_id"]}
        for method in averages:
            entry[method] = {k: v if math.isfinite(v) else None
                             for k, v in row[method].items()}
        clean.append(entry)
    report = dict(model=model, test_scenes=TEST_IDS, per_scene=clean,
                  averages=averages, **metadata)
    path = directory / "results.json"
    path.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print(f"Saved {path}")
