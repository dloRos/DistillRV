"""Command-line entry points for pretraining, training, and testing."""

import argparse
import math
import random
from pathlib import Path
from statistics import mean

import torch
from torch import nn

from .checkpoints import load_backbone, load_encoders, save_encoders
from .data import EpisodeSampler
from .evaluation import enroll, evaluate_episode
from .models import GaitEncoder, build_encoders
from .training import EpisodicTrainer, pretrain_backbone


def positive_int(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("Enter a positive integer.")
    return number


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Few-shot radar and silhouette gait recognition."
    )
    parser.set_defaults(
        checkpoint=None, backbone=None, cross_weight=0.0,
        intra_weight=0.1, gamma1=1.0, gamma2=1.0,
    )
    commands = parser.add_subparsers(dest="stage", required=True)
    descriptions = {
        "pretrain": "Independently adapt the radar and silhouette branches on source images.",
        "train": "Train on paired target captures and enroll the support identities.",
        "test": "Identify held-out queries by their nearest enrolled centroid.",
    }
    for stage, description in descriptions.items():
        command = commands.add_parser(
            stage,
            help=description,
            description=description,
            formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        )
        command.add_argument("--radar", type=Path, required=True, help="Radar image root.")
        command.add_argument(
            "--silhouette", type=Path, required=True, help="Silhouette image root."
        )
        command.add_argument(
            "--ways", type=positive_int, default=25, help="Classes per episode."
        )
        shot_help = {
            "pretrain": "Support images per source identity.",
            "train": "Target captures per identity. One is reused, otherwise one becomes the query.",
            "test": "Number of labeled images preceding the held-out queries in each identity folder.",
        }
        command.add_argument(
            "--shots",
            type=int,
            default={"pretrain": 4, "train": 1, "test": 0}[stage],
            help=shot_help[stage],
        )
        command.add_argument(
            "--queries",
            type=positive_int,
            default={"pretrain": 2, "train": 1, "test": 9}[stage],
            help="Query images per class and modality. Target training uses one.",
        )
        command.add_argument(
            "--episodes",
            type=positive_int,
            default=1,
            help="Episodes per epoch during training, or total episodes during testing.",
        )
        command.add_argument(
            "--device",
            choices=("auto", "cpu", "cuda"),
            default="auto",
            help="Device for the encoders.",
        )
        if stage == "test":
            command.add_argument(
                "--classifier",
                choices=("centroid",),
                default="centroid",
                help="Classify by squared Euclidean distance to the fused class centroids.",
            )
            command.add_argument(
                "--checkpoint", type=Path, required=True, help="Trained encoder checkpoint."
            )
            continue
        command.add_argument(
            "--epochs",
            type=positive_int,
            default=20,
            help="Number of training epochs.",
        )
        command.add_argument(
            "--learning-rate",
            type=float,
            default=1e-4 if stage == "pretrain" else 5e-5,
            help="Adam learning rate.",
        )
        command.add_argument(
            "--output",
            type=Path,
            default=Path("checkpoints") / f"{stage}.safetensors",
            help="Save the checkpoint from the final epoch here.",
        )
        command.add_argument(
            "--intra-weight",
            type=float,
            default=0.1,
            help="Weight of the intra-modal distillation loss.",
        )
        command.add_argument(
            "--gamma1",
            type=float,
            default=1.0,
            help="Weight of the vision term inside the intra-modal distillation loss.",
        )
        if stage == "pretrain":
            initialization = command.add_mutually_exclusive_group()
            initialization.add_argument(
                "--mini-imagenet",
                type=Path,
                help="Train the shared backbone on this Mini-ImageNet training split first.",
            )
            initialization.add_argument(
                "--backbone",
                type=Path,
                help="Load a pretrained Mini-ImageNet backbone into all four encoders.",
            )
            command.add_argument(
                "--backbone-epochs", type=positive_int, default=150,
                help="Epochs for the optional Mini-ImageNet training stage.",
            )
        if stage == "train":
            command.add_argument(
                "--cross-weight", type=float, default=0.1,
                help="Weight of the bidirectional cross-modal distillation loss.",
            )
            command.add_argument(
                "--gamma2", type=float, default=1.0,
                help="Weight of the vision-to-radar term inside the cross-modal distillation loss.",
            )
            command.add_argument(
                "--single-capture",
                action="store_true",
                help="Explicitly select the default 1-shot shared-capture protocol.",
            )
            command.add_argument(
                "--init",
                dest="checkpoint",
                type=Path,
                help="Initialize the global and local encoders and attention from source pretraining.",
            )
    args = parser.parse_args()
    if args.ways < 2:
        parser.error("--ways must be at least 2.")
    if args.shots < (0 if args.stage == "test" else 1):
        parser.error("Use positive --shots for training and nonnegative --shots for testing.")
    if args.stage == "train" and (args.queries != 1 or (args.single_capture and args.shots != 1)):
        parser.error("Target training uses one query. --single-capture requires --shots 1.")
    if args.stage != "test" and not (
        math.isfinite(args.learning_rate) and args.learning_rate > 0
    ):
        parser.error("--learning-rate must be positive and finite.")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable. Use --device cpu or --device auto.")
    if args.stage != "test" and not (
        math.isfinite(args.cross_weight) and args.cross_weight >= 0
    ):
        parser.error("--cross-weight must be nonnegative and finite.")
    if args.stage != "test" and not (
        math.isfinite(args.intra_weight) and args.intra_weight >= 0
    ):
        parser.error("--intra-weight must be nonnegative and finite.")
    for name in ("gamma1", "gamma2"):
        value = getattr(args, name, 1.0)
        if not (math.isfinite(value) and value >= 0):
            parser.error(f"--{name} must be nonnegative and finite.")
    initial = args.checkpoint or args.backbone
    if (
        args.stage != "test"
        and initial is not None
        and initial.resolve() == args.output.resolve()
    ):
        parser.error("Choose an --output file different from the initialization checkpoint.")
    return args


def train(encoders: nn.ModuleDict, sampler: EpisodeSampler, args: argparse.Namespace) -> None:
    pretraining = args.stage == "pretrain"
    trainer = EpisodicTrainer(
        encoders,
        args.learning_rate,
        momentum=0.998,
        intra_weight=args.intra_weight,
        cross_weight=args.cross_weight,
        gamma1=args.gamma1,
        gamma2=getattr(args, "gamma2", 1.0),
    )
    for epoch in range(1, args.epochs + 1):
        results = [
            trainer.train_episode(sampler.sample(), pretraining=pretraining)
            for _ in range(args.episodes)
        ]
        losses, accuracies = zip(*results)
        accuracy = mean(accuracies)
        print(
            f"Epoch {epoch}/{args.epochs}  loss {mean(losses):.4f}  training accuracy {accuracy:.2%}"
        )
    if pretraining:
        save_encoders(encoders, args.output)
    else:
        save_encoders(encoders, args.output, enroll(encoders, sampler))
    print(f"Saved {args.output}")


def main() -> None:
    args = parse_args()
    random.seed(0)
    torch.manual_seed(0)
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    sampler = EpisodeSampler(
        args.radar,
        args.silhouette,
        ways=args.ways,
        shots=max(1, args.shots - 1) if args.stage == "train" else args.shots,
        queries=args.queries,
        training=args.stage != "test",
        independent_classes=args.stage == "pretrain",
        single_capture=args.stage == "train" and args.shots == 1,
    )
    if args.stage == "test":
        encoders = nn.ModuleDict({"radar": GaitEncoder(), "silhouette": GaitEncoder()})
        centroids = load_encoders(encoders, args.checkpoint)
        if not centroids and args.shots == 0:
            raise ValueError("For a source checkpoint, provide enrollment images and set --shots.")
        if centroids and not sampler.radar.keys() <= centroids.keys():
            raise ValueError("Every test identity folder must match an identity enrolled during training.")
        encoders.to(device)
        scores = [
            evaluate_episode(
                encoders["radar"], encoders["silhouette"], sampler.sample(), args.classifier,
                centroids=centroids,
            )
            for _ in range(args.episodes)
        ]
        print(
            f"Mean query accuracy {mean(scores):.2%} over {len(scores)} episode(s) ({args.classifier})"
        )
    else:
        encoders = build_encoders().to(device)
        if args.stage == "pretrain" and args.mini_imagenet is not None:
            pretrain_backbone(encoders, args.mini_imagenet, sampler.global_transform, args.backbone_epochs)
        elif args.backbone is not None:
            load_backbone(encoders, args.backbone)
        elif args.checkpoint is not None:
            load_encoders(encoders, args.checkpoint)
        else:
            print("Starting from randomly initialized encoders.")
        train(encoders, sampler, args)


if __name__ == "__main__":
    main()
