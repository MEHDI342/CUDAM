"""Command line interface: ``cudam translate kernel.cu -o out/``."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import List, Optional

from . import __version__, translate_file
from .generator.swift_generator import generate_swift
from .utils.error_handler import CudaError


def _inputs(paths: List[str]) -> List[Path]:
    files: List[Path] = []
    for raw in paths:
        path = Path(raw)
        if path.is_dir():
            files += sorted(p for p in path.rglob("*.cu"))
        elif path.is_file():
            files.append(path)
        else:
            raise FileNotFoundError(f"{raw}: no such file or directory")
    return files


def _translate(args) -> int:
    files = _inputs(args.inputs)
    if not files:
        print("cudam: no .cu file found", file=sys.stderr)
        return 1
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    failures = 0
    for source in files:
        try:
            result = translate_file(str(source), metal_version=args.metal_version)
        except CudaError as error:
            failures += 1
            print(f"{source}: {error.message}", file=sys.stderr)
            continue
        for warning in result.warnings:
            print(f"{source}: warning: {warning}", file=sys.stderr)

        metal_path = out_dir / f"{source.stem}.metal"
        metal_path.write_text(result.metal_source, encoding="utf-8")
        written = [metal_path]
        if args.swift and result.kernels:
            swift_path = out_dir / f"{source.stem}.swift"
            swift_path.write_text(generate_swift(result, source.name), encoding="utf-8")
            written.append(swift_path)
        names = ", ".join(k.name for k in result.kernels) or "no kernel"
        print(f"{source} -> {', '.join(str(p) for p in written)} ({names})")
    return 1 if failures else 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="cudam", description="Translate CUDA kernels to Metal for Apple GPUs."
    )
    parser.add_argument("--version", action="version", version=f"cudam {__version__}")
    parser.add_argument("-v", "--verbose", action="store_true", help="show debug logs")
    commands = parser.add_subparsers(dest="command", required=True)

    translate = commands.add_parser(
        "translate", help="translate .cu files (or directories of them)"
    )
    translate.add_argument("inputs", nargs="+", help=".cu files or directories")
    translate.add_argument("-o", "--output", default="metal_output",
                           help="output directory (default: metal_output)")
    translate.add_argument("--metal-version", default="3.0",
                           help="target Metal Shading Language version (default: 3.0)")
    translate.add_argument("--no-swift", dest="swift", action="store_false",
                           help="do not write the Swift launch code")
    translate.set_defaults(func=_translate)
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.ERROR,
        format="%(levelname)s %(name)s: %(message)s",
    )
    try:
        return args.func(args)
    except FileNotFoundError as error:
        print(f"cudam: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
