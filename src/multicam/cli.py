"""CLI for one pipeline handling up to 8 heterogeneous video feeds."""
import argparse
import logging
from pathlib import Path

from .config import load_settings
from .runner import Runner


def main():
    parser = argparse.ArgumentParser(description="Multi-camera person ReID")
    parser.add_argument("--config", default="cameras.yaml", help="Path to YAML source configuration")
    parser.add_argument("--check", action="store_true", help="Validate configuration without loading AI models")
    parser.add_argument("--no-preview", action="store_true", help="Disable GUI for servers")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    cfg = load_settings(args.config)
    if args.check:
        print(f"Valid: {len(cfg.sources)} camera(s), {len(cfg.transitions)} directed transition rule(s)")
        for src in cfg.sources:
            print(f"  {src.id}: {src.kind} (target {src.fps:g} fps)")
        if not Path(cfg.reid_checkpoint).is_file():
            print("WARNING: no person-ReID checkpoint found; inference will fail until provided")
        if not cfg.transitions:
            print("WARNING: no camera topology; cross-camera matches are appearance-only")
        return
    if args.no_preview:
        from dataclasses import replace
        cfg = replace(cfg, preview=False)
    Runner(cfg).run()


if __name__ == "__main__":
    main()
