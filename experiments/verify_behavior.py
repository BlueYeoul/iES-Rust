"""Check aggregates and optionally compare a fresh experiment directory to recorded rows."""

import argparse
import json
from pathlib import Path

from behavior_figure import svg
from behavior_summary import read, summarize

PANELS = (
    ("behavior", "initial"),
    ("behavior_rays", "followup"),
    ("behavior_transfer", "transfer"),
)
ROOT = Path(__file__).resolve().parents[1] / "results"


def key(row):
    return tuple(row[k] for k in ("task", "model", "levels", "seed", "arm"))


def stable(rows):
    return {key(r): {k: v for k, v in r.items() if k != "train_s"} for r in rows}


def verify(replay=None):
    for stem, folder in PANELS:
        rows = read(ROOT / (stem + ".jsonl"))
        kw = {"followup": folder == "followup", "transfer": folder == "transfer"}
        saved = json.loads((ROOT / (stem + ".json")).read_text())
        assert summarize(rows, **kw) == saved, stem + " aggregate changed"
        if replay is not None:
            fresh = read(replay / folder)
            summarize(fresh, **kw)
            before, after = stable(rows), stable(fresh)
            assert before.keys() == after.keys()
            for k, r in before.items():
                if r != after[k]:
                    raise ValueError(
                        f"Replay mismatch for {k} in {[f for f in r if r[f] != after[k][f]]}"
                    )
        print(stem, len(rows), "runs validated", flush=True)
    assert (ROOT / "behavior.svg").read_text() == svg()
    print("Figure matches both response experiments.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", type=Path)
    args = parser.parse_args()
    verify(args.replay)
