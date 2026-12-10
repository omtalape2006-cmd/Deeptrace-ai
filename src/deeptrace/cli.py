"""Unified command line entry point across Phase 1 and the baseline review software."""

from pathlib import Path
import argparse
import json
import logging
import sys

from .pipeline import Config, PipelineError, inspect_video, preprocess


def parser():
    root = argparse.ArgumentParser(
        prog="deeptrace", description="DeepTrace AI video deepfake detection suite"
    )
    commands = root.add_subparsers(dest="command", required=True)
    inspect = commands.add_parser(
        "inspect", help="Validate and display video container metadata"
    )
    inspect.add_argument("video", type=Path)
    inspect.add_argument("--config", type=Path)
    prepare = commands.add_parser(
        "prepare", help="Extract chronological frames and save normalized tensors"
    )
    prepare.add_argument("video", type=Path)
    prepare.add_argument("--output", required=True, type=Path)
    prepare.add_argument("--config", type=Path)
    prepare.add_argument("--mode", choices=["full-frame", "face"])
    prepare.add_argument("--frames", type=int)
    prepare.add_argument("--size", type=int)
    demo = commands.add_parser(
        "demo", help="Generate and process the synthetic demo video"
    )
    demo.add_argument("--workspace", required=True, type=Path)
    demo.add_argument("--config", type=Path)
    sample = commands.add_parser(
        "sample",
        help="Generate explicit synthetic software fixtures, not research data",
    )
    sample.add_argument("--output", required=True, type=Path)
    dataset = commands.add_parser(
        "dataset", help="Validate annotations, group splits, and preprocess videos"
    )
    dataset.add_argument("--annotations", required=True, type=Path)
    dataset.add_argument("--video-root", required=True, type=Path)
    dataset.add_argument("--provenance", required=True, type=Path)
    dataset.add_argument("--output", required=True, type=Path)
    dataset.add_argument("--config", type=Path)
    dataset.add_argument("--allow-ungrouped", action="store_true")
    for command in ("train", "evaluate", "predict"):
        sub = commands.add_parser(
            command, help=f"CNN {command}; requires training dependencies"
        )
        sub.add_argument("--output", required=True, type=Path)
        sub.add_argument(
            "--software-test",
            action="store_true",
            help="Explicit fixture-only verification; never a research prediction",
        )
        if command in ("train", "evaluate"):
            sub.add_argument("--dataset", required=True, type=Path)
        if command in ("evaluate", "predict"):
            sub.add_argument("--checkpoint", required=True, type=Path)
        if command == "train":
            sub.add_argument("--config", type=Path)
            sub.add_argument(
                "--resume",
                type=Path,
                help="Continue from a last.pt checkpoint into a fresh run",
            )
        if command == "evaluate":
            sub.add_argument(
                "--split", choices=["validation", "test"], default="validation"
            )
        if command == "predict":
            sub.add_argument("video", type=Path)
    explain = commands.add_parser(
        "explain",
        help="Predict + Grad-CAM overlays for one video with a registered checkpoint",
    )
    explain.add_argument("video", type=Path)
    explain.add_argument("--checkpoint", required=True, type=Path)
    explain.add_argument("--output", required=True, type=Path)
    explain.add_argument("--software-test", action="store_true")
    check = commands.add_parser(
        "software-check",
        help="Execute synthetic preparation/train/save/load/evaluate/score verification",
    )
    check.add_argument("--output", required=True, type=Path)
    check.add_argument(
        "--architecture",
        default="frame_cnn_v1",
        help="frame_cnn_v1, dense_swish_bilstm_v1, or meso4",
    )
    return root


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        overrides = {
            "mode": getattr(args, "mode", None),
            "frame_count": getattr(args, "frames", None),
            "image_size": getattr(args, "size", None),
        }
        config = (
            Config.load(getattr(args, "config", None), overrides)
            if args.command in ("inspect", "prepare", "demo")
            else None
        )
        if args.command == "inspect":
            result = {"status": "inspected", "video": inspect_video(args.video, config)}
        elif args.command == "prepare":
            result = preprocess(args.video, args.output, config)
            result = {
                "status": "prepared",
                "valid_frames": result["valid_frames"],
                "tensor_shape": result["tensor_shape"],
                "report": str((args.output / "report.html").resolve()),
                "model_status": "not_trained",
                "prediction": None,
            }
        elif args.command == "demo":
            from .demo import create_demo

            if config.mode != "full-frame":
                raise PipelineError(
                    "invalid_config",
                    "Synthetic demo requires full-frame mode; use prepare for face videos",
                )
            if args.workspace.exists():
                raise PipelineError(
                    "output_exists",
                    "Demo workspace already exists; choose a fresh workspace",
                )
            video = create_demo(args.workspace / "synthetic_demo.avi")
            manifest = preprocess(video, args.workspace / "prepared", config)
            result = {
                "status": "demo_complete",
                "fixture": "synthetic, no real/fake labels",
                "valid_frames": manifest["valid_frames"],
                "tensor_shape": manifest["tensor_shape"],
                "report": str((args.workspace / "prepared/report.html").resolve()),
                "prediction": None,
            }
        elif args.command == "sample":
            from .data.sample import create_sample

            result = create_sample(args.output)
        elif args.command == "dataset":
            from .data.manifest import prepare_dataset

            result = prepare_dataset(
                args.annotations,
                args.video_root,
                args.provenance,
                args.output,
                args.config,
                args.allow_ungrouped,
            )
            print(json.dumps(result, indent=2, allow_nan=False))
            return 0 if result["status"] == "ready" else 2
        else:
            logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
            try:
                from .training import train_baseline, evaluate_baseline, predict_video
            except ImportError as error:
                raise PipelineError(
                    "missing_training_dependency",
                    "Install the documented CPU PyTorch requirements to run training/evaluation/inference",
                ) from error
            if args.command == "train":
                result = train_baseline(
                    args.dataset,
                    args.output,
                    args.config,
                    args.software_test,
                    resume=args.resume,
                )
            elif args.command == "evaluate":
                result = evaluate_baseline(
                    args.dataset,
                    args.checkpoint,
                    args.output,
                    args.split,
                    args.software_test,
                )
            elif args.command == "explain":
                from .prototype import add_explanation

                result = predict_video(
                    args.video, args.checkpoint, args.output, args.software_test
                )
                add_explanation(
                    result, args.checkpoint, args.output, args.software_test
                )
            elif args.command == "predict":
                result = predict_video(
                    args.video, args.checkpoint, args.output, args.software_test
                )
            else:
                from .software_check import run_software_check

                result = run_software_check(args.output, args.architecture)
        print(json.dumps(result, indent=2, allow_nan=False))
        return 0
    except (
        PipelineError,
        OSError,
        ValueError,
        TypeError,
        RuntimeError,
        KeyError,
    ) as error:
        print(
            json.dumps(
                {
                    "status": "error",
                    "code": getattr(error, "code", "invalid_input"),
                    "message": str(error),
                }
            ),
            file=sys.stderr,
        )
        return 2
