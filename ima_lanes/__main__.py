"""Command-line entry points for the research workflows."""

import argparse
import json
from pathlib import Path

from .advisory import plan, policy, verify


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="command", required=True)
    cmd = subs.add_parser("convert")
    cmd.add_argument("kind", choices=("tusimple", "culane", "bdd", "foggylane"))
    cmd.add_argument("root")
    cmd.add_argument("annotation")
    cmd.add_argument("output")
    cmd.add_argument("--domain", choices=("clear", "adverse", "auto"), required=True)
    cmd.add_argument("--image-prefix", default="", help="BDD100K image directory relative to the root")
    cmd = subs.add_parser("train")
    for arg in ("config", "root", "train", "val", "run"):
        cmd.add_argument(arg)
    cmd.add_argument("--test")
    cmd.add_argument("--device", default="cpu")
    cmd = subs.add_parser("evaluate")
    for arg in ("checkpoint", "root", "manifest", "output"):
        cmd.add_argument(arg)
    cmd.add_argument("--device", default="cpu")
    cmd.add_argument("--stress", action="store_true")
    cmd.add_argument("--overlays")
    cmd = subs.add_parser("operating-point", help="select a cutoff on validation and compare on holdout")
    for arg in ("checkpoint", "root", "val", "test", "output"):
        cmd.add_argument(arg)
    cmd.add_argument("--device", default="cpu")
    cmd = subs.add_parser("structured-support", help="select contiguous lane support on validation and score held-out frames")
    for arg in ("checkpoint", "root", "val", "test", "output"):
        cmd.add_argument(arg)
    cmd.add_argument("--device", default="cpu")
    cmd = subs.add_parser("predict")
    cmd.add_argument("checkpoint")
    cmd.add_argument("output")
    cmd.add_argument("images", nargs="+")
    cmd.add_argument("--device", default="cpu")
    cmd.add_argument("--dt", type=float)
    cmd.add_argument("--overlays")
    cmd.add_argument("--support-profile", help="Use a validation-selected profile for this checkpoint")
    cmd = subs.add_parser("advise")
    cmd.add_argument("reliability", type=float)
    cmd.add_argument("distance_km", type=float)
    cmd.add_argument("--proposal")
    args = parser.parse_args()
    if args.command == "advise":
        base = policy(args.reliability)
        effective, status = (verify(args.proposal, base) if args.proposal is not None
                             else (base, "no proposal"))
        print(json.dumps({"base": vars(base), "effective": vars(effective),
                          "status": status, "action": plan(effective, args.distance_km)}, indent=2))
    elif args.command == "convert":
        from .data import convert, save_manifest

        save_manifest(args.output, convert(args.root, args.annotation, args.kind, args.domain,
                                         args.image_prefix))
    elif args.command == "structured-support":
        from .structured import evaluate_support

        result = evaluate_support(args.checkpoint, args.root, args.val, args.test, args.output, args.device)
        print(json.dumps(result["test"], indent=2))
    elif args.command == "operating-point":
        from .operating import compare_operating_points

        result = compare_operating_points(args.checkpoint, args.root, args.val, args.test,
                                          args.output, args.device)
        print(json.dumps(result['test'], indent=2))
    else:
        from .experiment import evaluate, predict, train

        if args.command == "train":
            cfg = json.loads(Path(args.config).read_text(encoding="utf-8-sig"))
            manifests = {"train": args.train, "val": args.val}
            if args.test:
                manifests["test"] = args.test
            train(cfg, args.root, manifests, args.run, args.device)
        elif args.command == "evaluate":
            result = evaluate(args.checkpoint, args.root, args.manifest, args.output,
                              args.device, args.stress, args.overlays)
            print(json.dumps(result["metrics"], indent=2))
        else:
            predict(args.checkpoint, args.images, args.output, args.device,
                    args.dt, args.overlays, args.support_profile)


if __name__ == "__main__":
    main()
