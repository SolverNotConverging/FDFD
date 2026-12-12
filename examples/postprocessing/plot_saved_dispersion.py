"""Render a sweep archive with python examples/postprocessing/plot_saved_dispersion.py sweep.h5."""

import argparse
from pathlib import Path

import fdfd

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("archive", type=Path)
args = parser.parse_args()
sweep = fdfd.load(args.archive)
if not isinstance(sweep, fdfd.Sweep):
    parser.error("Expected an archive from solver.sweep().")
output = args.archive.with_suffix(".png")
sweep.plot().savefig(output, dpi=160)
print(output)
