from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from canvas_vln.evaluate import summarize_episode_metrics


def read_jsonl(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
    ]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    with open(path, "w", encoding="utf-8") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_reachable_summary(
    split_dir: Path,
    rows: list[dict],
    exclusions: dict,
) -> None:
    excluded = {
        (exclusions["scene_id"], episode_id)
        for episode_id in exclusions["episode_ids"]
    }
    present = {(row["scene_id"], str(row["episode_id"])) for row in rows}
    assert excluded <= present
    reachable = [
        row
        for row in rows
        if (row["scene_id"], str(row["episode_id"])) not in excluded
    ]
    summary = {
        "scope": "reachable_only",
        "episodes": len(reachable),
        "excluded_episodes": len(excluded),
        "exclusion_reason": exclusions["reason"],
        **summarize_episode_metrics(reachable),
    }
    (split_dir / "summary_reachable.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval-dir", type=Path, required=True)
    parser.add_argument("--splits", nargs="+", required=True)
    parser.add_argument("--reachable-exclusions", type=Path)
    args = parser.parse_args()
    exclusions = (
        json.loads(args.reachable_exclusions.read_text(encoding="utf-8"))
        if args.reachable_exclusions
        else None
    )

    for split in args.splits:
        split_dir = args.eval_dir / split
        rows = read_jsonl(split_dir / "episodes.jsonl")
        for row in rows:
            valid = math.isfinite(float(row["ne"]))
            row["geodesic_valid"] = valid
            if not valid:
                row["spl"] = 0.0
        write_jsonl(split_dir / "episodes.jsonl", rows)

        summary_path = split_dir / "summary.json"
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        summary.update(
            {
                "episodes": len(rows),
                **summarize_episode_metrics(rows),
            }
        )
        summary_path.write_text(
            json.dumps(summary, indent=2),
            encoding="utf-8",
        )
        if exclusions is not None and split == exclusions["split"]:
            write_reachable_summary(split_dir, rows, exclusions)

        print(
            split,
            json.dumps(summarize_episode_metrics(rows), indent=2),
        )


if __name__ == "__main__":
    main()
