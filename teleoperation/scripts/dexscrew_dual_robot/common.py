from __future__ import annotations

import json
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
FRANKA_XHAND_TELEOP_ROOT = PROJECT_ROOT / "franka_xhand_teleoperator"
VR_DEX_RETARGET_ROOT = PROJECT_ROOT / "vr-dex-retargeting"


def _candidate_lerobot_roots() -> list[Path]:
    roots = []
    env_root = os.environ.get("LEROBOT_ROOT")
    if env_root:
        roots.append(Path(env_root).expanduser())
    roots.extend(
        [
            PROJECT_ROOT.parent / "lerobot",
            PROJECT_ROOT.parent.parent / "lerobot",
        ]
    )
    return roots


def setup_python_paths() -> None:
    candidate_paths = [
        PROJECT_ROOT / "src",
        FRANKA_XHAND_TELEOP_ROOT / "src",
        VR_DEX_RETARGET_ROOT / "src",
    ]
    for path in reversed(candidate_paths):
        if path.exists():
            path_str = str(path)
            if path_str not in sys.path:
                sys.path.insert(0, path_str)

    try:
        import lerobot
    except ModuleNotFoundError:
        return

    lerobot_pkg_paths = [PROJECT_ROOT / "src" / "lerobot"]
    lerobot_pkg_paths.extend(root / "src" / "lerobot" for root in _candidate_lerobot_roots())

    for lerobot_pkg_path in lerobot_pkg_paths:
        if not lerobot_pkg_path.exists():
            continue
        pkg_path = str(lerobot_pkg_path)
        if pkg_path not in list(lerobot.__path__):
            lerobot.__path__.append(pkg_path)


def parse_camera_specs(camera_specs: list[str]) -> dict[str, str]:
    parsed = {}
    for spec in camera_specs:
        if "=" not in spec:
            raise ValueError(f"Camera spec must be KEY=DEVICE, got '{spec}'")
        key, device = spec.split("=", 1)
        key = key.strip()
        device = device.strip()
        if not key or not device:
            raise ValueError(f"Invalid camera spec '{spec}'")
        parsed[key] = device
    return parsed


def resolve_pretrained_model_dir(path: str | Path) -> Path:
    path = Path(path).expanduser().resolve()
    if path.name == "pretrained_model" and path.is_dir():
        return path
    if (path / "pretrained_model").is_dir():
        return path / "pretrained_model"
    if (path / "last" / "pretrained_model").is_dir():
        return path / "last" / "pretrained_model"

    checkpoint_dirs = sorted([item for item in path.iterdir() if item.is_dir() and item.name.isdigit()]) if path.is_dir() else []
    if checkpoint_dirs and (checkpoint_dirs[-1] / "pretrained_model").is_dir():
        return checkpoint_dirs[-1] / "pretrained_model"

    raise FileNotFoundError(f"Could not resolve a pretrained_model directory from {path}")


def load_json(path: str | Path) -> dict:
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def infer_dataset_path_from_train_config(pretrained_model_dir: str | Path) -> Path | None:
    train_config_path = Path(pretrained_model_dir) / "train_config.json"
    if not train_config_path.is_file():
        return None

    train_config = load_json(train_config_path)
    dataset_cfg = train_config.get("dataset", {})
    repo_id = dataset_cfg.get("repo_id")
    root = dataset_cfg.get("root")

    if root:
        root_path = Path(root).expanduser()
        if root_path.exists():
            return root_path.resolve()

    if repo_id:
        repo_path = Path(repo_id).expanduser()
        if repo_path.exists():
            return repo_path.resolve()

    return None
