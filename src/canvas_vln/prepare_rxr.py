from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path


def english_guide(source: Path, output: Path) -> dict:
    with gzip.open(source, "rt", encoding="utf-8") as file:
        data = json.load(file)
    episodes = data["episodes"]
    english = []
    for episode in episodes:
        instruction = episode["instruction"]
        if not instruction["language"].startswith("en-"):
            continue
        episode["instruction"] = {
            "instruction_text": instruction["instruction_text"],
            "instruction_tokens": None,
        }
        english.append(episode)
    data["episodes"] = english
    data["instruction_vocab"] = {
        "word_list": ["<pad>", "<unk>", "<s>", "</s>"]
    }
    payload = json.dumps(
        data,
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")
    output.write_bytes(gzip.compress(payload, mtime=0))
    return {
        "source": str(source),
        "output": str(output),
        "available_episodes": len(episodes),
        "english_episodes": len(english),
    }


def prepare_root(root: Path) -> list[dict]:
    records = []
    for source in sorted(root.glob("*/*_guide.json.gz")):
        output = source.with_name(source.name.replace("_guide.json.gz", "_guide_en.json.gz"))
        records.append(english_guide(source, output))
    return records


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    records = prepare_root(args.root)
    print(json.dumps(records, indent=2))


if __name__ == "__main__":
    main()
