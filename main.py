import argparse
from dataclasses import replace
from pathlib import Path
import sys
import textwrap

import yaml
from toolbox import apply_overrides, from_dict, to_dict

import clevr  # noqa: F401  (registers clevr_hans)
from config import ClassifierConfig, ConceptConfig, Config
from utils import (
    train_classifier,
    train_concepts,
    run_all
)

CONFIG = Path(__file__).with_name("config.yaml")

# stage -> (settings, the setting given as the positional argument, stage function)
STAGES = {
    "classifier": (ClassifierConfig, None, train_classifier),
    "concepts": (ConceptConfig, "model", train_concepts),
    "all": (Config, None, run_all),
}


def load_settings(stage, path=CONFIG):
    """A stage's settings from a YAML file: all stages (like ``config.yaml``) or that stage's alone."""
    cls = STAGES[stage][0]
    raw = yaml.safe_load(Path(path).read_text()) or {}
    if stage != "all" and stage in raw:
        raw = raw[stage]
    return from_dict(cls, raw)


def parse_args(argv=None):
    """Parse ``<stage> [folder] [key=value ...] [--config file.yaml]`` into ``(stage, settings)``."""
    argv = sys.argv[1:] if argv is None else list(argv)
    if not argv or argv[0] not in STAGES:
        print(f"usage: main.py {{{','.join(STAGES)}}} [folder] [key=value ...] [--config file.yaml]")
        raise SystemExit(0 if argv and argv[0] in ("-h", "--help") else f"stages: {', '.join(STAGES)}")

    stage, (cls, positional, _) = argv[0], STAGES[argv[0]]
    defaults = textwrap.indent(yaml.safe_dump(to_dict(load_settings(stage)), sort_keys=False), "  ")

    p = argparse.ArgumentParser(
        prog=f"main.py {stage}", 
        description=cls.__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=f"defaults:\n{defaults}"
    )
    if positional:
        p.add_argument(
            positional, 
            help=f"folder (the {positional!r} setting)"
        )
    p.add_argument(
        "overrides", 
        nargs="*", 
        metavar="key=value",
        help="settings to change, e.g. model.name=resnet50 sae.k=16 optim.lr=3e-4"
    )
    p.add_argument(
        "--config",
        default=str(CONFIG),
        help="YAML file with settings to start from: all stages or this stage's (default: config.yaml)"
    )
    args = p.parse_args(argv[1:])

    try:
        cfg = apply_overrides(load_settings(stage, args.config), args.overrides)
    except (KeyError, ValueError) as e:
        p.error(str(e))

    if positional:
        cfg = replace(cfg, **{positional: getattr(args, positional)})

    if "out" in to_dict(cfg) and not cfg.out:
        p.error("out=<folder> is required")

    return stage, cfg


def main(argv=None):
    """Run the stage given on the command line."""
    stage, cfg = parse_args(argv)
    STAGES[stage][2](cfg)


if __name__ == "__main__":
    main()
