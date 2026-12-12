"""Open any saved fdfd result in its interactive viewer, without re-solving.

python examples/postprocessing/inspect_result.py path/to/result.h5
"""

import argparse
from pathlib import Path

import fdfd

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("path", type=Path, help="an .h5 file written by Result.save()")
args = parser.parse_args()

result = fdfd.load(args.path)
print(f"{type(result).__name__} from the {result.family!r} solver")
case = result[0] if isinstance(result, fdfd.Sweep) else result
print("Grid resolution", case.grid.resolution)
print("Solve details", case.solve_info)
result.show()
