import glob
import os
import sys

import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def load_cfg(path):
    if not os.path.exists(path):
        sys.exit(f"Config file not found: {path}. Run the scripts from inside the hwleak folder.")
    with open(path) as fh:
        cfg = yaml.safe_load(fh)
    os.makedirs(cfg["output_dir"], exist_ok=True)
    return cfg


def out(cfg, *parts):
    p = os.path.join(cfg["output_dir"], *parts)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    return p


def need(path, step="scripts/01_build_manifest.py"):
    """Stop with a clear message if an input produced by an earlier step is missing."""
    if not os.path.exists(path):
        sys.exit(f"Missing {path}. Run {step} first.")
    return path


def manifests(cfg):
    files = sorted(glob.glob(os.path.join(cfg["output_dir"], "manifest_*.csv")))
    if not files:
        sys.exit(f"No manifest in {cfg['output_dir']}/. Run scripts/01_build_manifest.py first and check its summary.")
    return files
