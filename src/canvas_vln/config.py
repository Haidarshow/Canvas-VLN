from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import torch
import yaml


CODE_ROOT = Path(__file__).resolve().parents[2]
PROJECT_ROOT = CODE_ROOT.parent
PATH_KEYS = {
    "annotation_dir",
    "audit_output_dir",
    "camera_config",
    "checkpoint",
    "internnav_config",
    "episode_subset",
    "output_dir",
    "scene_root",
}


def project_path(path: str | Path, root: Path = CODE_ROOT) -> Path:
    path = Path(path)
    return path if path.is_absolute() else root / path


def _resolve_paths(value: Any, key: str | None = None) -> Any:
    if isinstance(value, dict):
        return {name: _resolve_paths(item, name) for name, item in value.items()}
    if isinstance(value, list):
        return [_resolve_paths(item, key) for item in value]
    if isinstance(value, str) and key in PATH_KEYS:
        return str(project_path(value))
    return value


def load_config(path: str | Path) -> dict:
    with open(path, encoding="utf-8") as file:
        config = yaml.safe_load(file)
    config = _resolve_paths(config)
    config["_config_path"] = str(Path(path).resolve())
    return config



def _source_sha256() -> str:
    digest = hashlib.sha256()
    for path in sorted((CODE_ROOT / "src").rglob("*.py")):
        digest.update(path.relative_to(CODE_ROOT).as_posix().encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def save_run_config(config: dict, output_dir: str | Path) -> None:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    with open(output_dir / "resolved_config.yaml", "w", encoding="utf-8") as file:
        yaml.safe_dump(config, file, sort_keys=False, allow_unicode=True)
    metadata = {
        "internnav_commit": "7a5c62400ac45b313d9b709c740b64191556a242",
        "model_revision": config.get("model", {}).get("revision"),
        "source_sha256": _source_sha256(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
    }
    with open(output_dir / "runtime_metadata.json", "w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=2)
