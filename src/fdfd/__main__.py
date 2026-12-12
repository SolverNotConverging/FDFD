"""Installation diagnostics, HDF5 archive inspection and desktop viewing."""

import argparse
from pathlib import Path

from . import __version__
from .core.errors import FDFDError, PersistenceError


def _info():
    from scipy import __version__ as scipy_version

    from .core._refined import native_kernels_available
    from .core.cuda import probe_eigen_available, probe_hybrid_available, require_available
    from .core.viewer import missing_viewer_dependencies

    print(f"fdfd {__version__}")
    missing = missing_viewer_dependencies()
    print("Viewer packages   " + (f"missing {', '.join(missing)} (viewer extra)" if missing else "installed"))
    print(f"scipy             ready ({scipy_version})")
    print(f"Compiled CPU Arnoldi kernels available = {native_kernels_available()}")
    for name, probe in (
        ("cuDSS direct", require_available),
        ("cuda-hybrid", probe_hybrid_available),
        ("cuda-resident", probe_eigen_available),
    ):
        try:
            probe()
        except Exception as error:
            # Optional drivers and CUDA libraries can raise vendor-specific errors.
            print(f"{name:<18}unavailable ({error})")
            if probe is require_available:
                print("Both cuda-hybrid and cuda-resident require cuDSS.")
                break
        else:
            print(f"{name:<18}ready")


def _inspect(path):
    """Inspect the archive header without decompressing any field arrays."""
    import h5py

    from .core.persistence import read_header

    with h5py.File(path, "r") as handle:
        family, kind = read_header(handle)
        if not isinstance(handle.get("result"), h5py.Group):
            raise PersistenceError("Archive has no result.")
        result = handle["result"]
        if kind == "sweep" and (not isinstance(result.get("cases"), h5py.Group) or not len(result["cases"])):
            raise PersistenceError("Archive has no sweep cases.")
        count = len(result["cases"]) if kind == "sweep" else 1
        print(f"path={path}")
        for name in ("schema", "fdfd_version", "units", "time_convention"):
            print(f"{name}={handle.attrs.get(name, 'unknown')}")
        print(f"solver_family={family}")
        print(f"result_kind={kind}")
        print(f"case_count={count}")


def main(argv=None):
    parser = argparse.ArgumentParser(prog="fdfd", description="FDFD electromagnetic solvers")
    parser.add_argument("--version", action="version", version=f"fdfd {__version__}")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("info", help="report the installation and check solver backends")
    commands.add_parser("view", help="open a solved case or sweep in the desktop viewer").add_argument(
        "archive", type=Path
    )
    commands.add_parser("inspect", help="read an HDF5 archive header and case count").add_argument(
        "archive", type=Path
    )
    args = parser.parse_args(argv)
    if args.command == "info":
        _info()
        return 0
    path = args.archive.expanduser().resolve()
    try:
        if args.command == "view":
            from .core.viewer import show

            show(path)
        else:
            _inspect(path)
    except (FDFDError, OSError, ImportError) as error:
        parser.error(str(error))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
