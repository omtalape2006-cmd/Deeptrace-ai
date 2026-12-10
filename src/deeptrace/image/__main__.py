"""Independent image CLI: python -m deeptrace.image --help."""

import argparse
import json
import sys
from pathlib import Path

from .preprocessing import ImageError, Preprocessing


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="DeepTrace independent three-class image pipeline"
    )
    subs = parser.add_subparsers(dest="command", required=True)
    fetch = subs.add_parser(
        "fetch-sid", help="Download bounded publisher preview derivatives with labels"
    )
    fetch.add_argument("--output", type=Path, required=True)
    fetch.add_argument("--per-class", type=int, default=30)
    fetch.add_argument("--max-rows", type=int, default=600)
    prepare = subs.add_parser("prepare")
    for name in ("annotations", "image-root", "provenance", "output"):
        prepare.add_argument("--" + name, type=Path, required=True)
    prepare.add_argument("--seed", type=int, default=42)
    prepare.add_argument("--allow-ungrouped", action="store_true")
    prepare.add_argument("--near-distance", type=int, default=6)
    prepare.add_argument("--size", type=int, default=224)
    prepare.add_argument("--resize", type=int, default=256)
    for command in ("train", "evaluate", "benchmark"):
        sub = subs.add_parser(command)
        sub.add_argument("--manifest", type=Path, required=True)
        sub.add_argument("--output", type=Path, required=True)
        sub.add_argument("--software-test", action="store_true")
        sub.add_argument(
            "--image-root",
            type=Path,
            help="Relocated source root for a frozen manifest",
        )
        if command in ("train", "benchmark"):
            sub.add_argument("--config", type=Path)
        if command == "train":
            sub.add_argument("--resume", type=Path)
        if command == "benchmark":
            sub.add_argument("--steps", type=int, default=3)
        if command == "evaluate":
            sub.add_argument("--checkpoint", type=Path, required=True)
            sub.add_argument("--split", choices=["validation", "test"], default="test")
    predict = subs.add_parser("predict")
    predict.add_argument("image", type=Path)
    predict.add_argument("--checkpoint", type=Path, required=True)
    predict.add_argument("--output", type=Path, required=True)
    predict.add_argument("--no-gradcam", action="store_true")
    predict.add_argument("--software-test", action="store_true")
    args = parser.parse_args(argv)
    try:
        if args.command == "fetch-sid":
            from .acquire import fetch_sid

            result = fetch_sid(args.output, args.per_class, args.max_rows)
        elif args.command == "prepare":
            from .data import prepare_manifest

            result = prepare_manifest(
                args.annotations,
                args.image_root,
                args.provenance,
                args.output,
                args.seed,
                near_distance=args.near_distance,
                allow_ungrouped=args.allow_ungrouped,
                policy=Preprocessing(size=args.size, resize=args.resize),
            )
        elif args.command == "predict":
            from .inference import predict

            result, _ = predict(
                args.image,
                args.checkpoint,
                args.output,
                not args.no_gradcam,
                args.software_test,
            )
        else:
            from .training import train, evaluate, benchmark

            if args.command == "train":
                result = train(
                    args.manifest,
                    args.output,
                    args.config,
                    args.resume,
                    args.software_test,
                    image_root=args.image_root,
                )
            elif args.command == "evaluate":
                result = evaluate(
                    args.manifest,
                    args.checkpoint,
                    args.output,
                    args.split,
                    args.software_test,
                    image_root=args.image_root,
                )
            else:
                result = benchmark(
                    args.manifest,
                    args.output,
                    args.steps,
                    args.config,
                    args.software_test,
                    image_root=args.image_root,
                )
        print(json.dumps(result, indent=2, allow_nan=False))
        return 0
    except (
        ImageError,
        OSError,
        ValueError,
        KeyError,
        TypeError,
        RuntimeError,
        ImportError,
    ) as error:
        print(json.dumps({"status": "error", "message": str(error)}), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
