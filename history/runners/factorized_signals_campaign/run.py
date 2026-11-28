"""Explicit preflight, one-arm training, and exact-checkpoint resumption commands."""

import argparse

from common import MODES, TRAIN_MODES, load_context


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("preflight", "train", "resume"))
    parser.add_argument("--source", required=True)
    parser.add_argument("--source-sha256", required=True)
    parser.add_argument("--reference-source", required=True)
    parser.add_argument("--reference-run", required=True)
    parser.add_argument(
        "--parent",
        required=True,
        help="Pinned V6 last.pt, used only for train-fitted knots.",
    )
    parser.add_argument("--data", required=True)
    parser.add_argument("--cache", required=True)
    parser.add_argument("--run", required=True)
    parser.add_argument("--mirror", required=True)
    parser.add_argument("--mode", choices=MODES)
    parser.add_argument("--cu-per-hour", type=float)
    parser.add_argument(
        "--epochs", type=float, help="Only an explicit resume extension; maximum 3."
    )
    parser.add_argument("--wall-minutes", type=float, default=360)
    args = parser.parse_args()
    if not 0 < args.wall_minutes <= 1440:
        parser.error("wall-minutes must be within (0, 1440].")
    if args.command == "preflight":
        if args.mode or args.epochs or args.cu_per_hour is None:
            parser.error("Preflight covers all three modes and requires --cu-per-hour.")
    elif args.mode is None or args.cu_per_hour is not None:
        parser.error(
            "Training/resume requires one --mode; CU/hour belongs to preflight."
        )
    elif args.mode not in TRAIN_MODES:
        parser.error(
            "Control is preflight-only; reuse the verified original compact endpoint."
        )
    if args.command != "resume" and args.epochs is not None:
        parser.error("Fresh arms stop at one epoch; --epochs applies only to resume.")
    ctx = load_context(args)
    if args.command == "preflight":
        from preflight import run_preflight

        run_preflight(ctx, args.cu_per_hour)
    else:
        from training import run_training

        run_training(
            ctx,
            args.mode,
            resume=args.command == "resume",
            epochs=args.epochs,
            wall_minutes=args.wall_minutes,
        )


if __name__ == "__main__":
    main()
