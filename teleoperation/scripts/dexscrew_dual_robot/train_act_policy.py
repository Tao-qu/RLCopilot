#!/usr/bin/env python3

from __future__ import annotations

import argparse
from pathlib import Path

from common import setup_python_paths

setup_python_paths()

from dexscrew import ACTION_KEYS_WITH_TRIGGER, EXPECTED_ACTION_DIM_WITH_TRIGGER, EXPECTED_STATE_DIM, TRIGGER_KEY
from lerobot.configs.default import DatasetConfig, WandBConfig
from lerobot.configs.train import TrainPipelineConfig
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.act.configuration_act import ACTConfig


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train ACT on DexScrew-triggered dual-robot data")
    parser.add_argument("--dataset-path", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("./outputs/policy/dual_robot_act_dexscrew"))
    parser.add_argument("--job-name", default="dual_robot_act_dexscrew")
    parser.add_argument("--repo-id", default="dual_robot_act_dexscrew")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--steps", type=int, default=100000)
    parser.add_argument("--save-freq", type=int, default=10000)
    parser.add_argument("--log-freq", type=int, default=100)
    parser.add_argument("--eval-freq", type=int, default=0)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--chunk-size", type=int, default=8)
    parser.add_argument("--n-action-steps", type=int, default=8)
    parser.add_argument("--wandb-project", default=None)
    parser.add_argument("--use-amp", action="store_true")
    return parser.parse_args()


def validate_dataset(dataset: LeRobotDataset) -> None:
    action_feature = dataset.meta.features["action"]
    state_feature = dataset.meta.features["observation.state"]
    action_names = action_feature["names"]

    if tuple(action_feature["shape"]) != (EXPECTED_ACTION_DIM_WITH_TRIGGER,):
        raise ValueError(f"Expected action shape {(EXPECTED_ACTION_DIM_WITH_TRIGGER,)}, got {action_feature['shape']}")
    if tuple(state_feature["shape"]) != (EXPECTED_STATE_DIM,):
        raise ValueError(f"Expected observation.state shape {(EXPECTED_STATE_DIM,)}, got {state_feature['shape']}")
    if action_names != ACTION_KEYS_WITH_TRIGGER:
        raise ValueError(f"Unexpected action ordering: {action_names}")
    if action_names[-1] != TRIGGER_KEY:
        raise ValueError(f"Expected final action dimension to be '{TRIGGER_KEY}', got '{action_names[-1]}'")


def main() -> None:
    args = parse_args()
    dataset_path = args.dataset_path.expanduser().resolve()
    dataset = LeRobotDataset(repo_id=dataset_path.name, root=dataset_path)
    validate_dataset(dataset)

    import lerobot.scripts.train as train_module

    train_func = train_module.train.__wrapped__
    cfg = TrainPipelineConfig(
        dataset=DatasetConfig(repo_id=str(dataset_path)),
        env=None,
        policy=ACTConfig(
            n_obs_steps=1,
            chunk_size=args.chunk_size,
            n_action_steps=args.n_action_steps,
            device=args.device,
            use_amp=args.use_amp,
            repo_id=args.repo_id,
            push_to_hub=False,
        ),
        output_dir=args.output_dir,
        job_name=args.job_name,
        batch_size=args.batch_size,
        steps=args.steps,
        save_freq=args.save_freq,
        log_freq=args.log_freq,
        eval_freq=args.eval_freq,
        num_workers=args.num_workers,
        wandb=WandBConfig(enable=bool(args.wandb_project), project=args.wandb_project),
    )

    print(f"Dataset: {dataset_path}")
    print(f"Action dim: {EXPECTED_ACTION_DIM_WITH_TRIGGER} (trigger key: {TRIGGER_KEY})")
    print(f"Output dir: {cfg.output_dir}")

    train_func(cfg)


if __name__ == "__main__":
    main()
