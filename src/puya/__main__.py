import argparse
import contextlib
import gzip
import sys
from collections.abc import Iterator
from importlib.metadata import version
from multiprocessing import freeze_support
from pathlib import Path

import attrs

from puya.errors import PuyaExitError
from puya.log import LogFormat, LogLevel, configure_logging, get_logger
from puya.main import main
from puya.service import start_puya_service

# Required to support multiprocessing in pyinstaller binaries
freeze_support()
logger = get_logger(__name__)


@attrs.define(kw_only=True)
class _PuyaCLIArgs:
    command: str | None = None
    options: Path | None = None
    awst: Path | None = None
    source_annotations: Path | None = None
    log_level: LogLevel = LogLevel.info
    log_format: LogFormat = LogFormat.default
    single_request: bool = False


def cli() -> None:
    parser = argparse.ArgumentParser(
        prog="puya", formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    # TODO: use version of puya instead once package is split
    parser.add_argument("--version", action="version", version=f"%(prog)s {version('puyapy')}")
    parser.add_argument(
        "--log-level", type=LogLevel.__getitem__, choices=list(LogLevel), default=LogLevel.info
    )
    parser.add_argument(
        "--log-format",
        type=LogFormat,
        choices=list(LogFormat),
        default=LogFormat.default,
    )

    # Add main arguments to the main parser
    parser.add_argument("--options", type=Path, required=False)
    parser.add_argument("--awst", type=Path, required=False)
    parser.add_argument("--source-annotations", type=Path)

    subparsers = parser.add_subparsers(dest="command", help="Commands")
    serve_parser = subparsers.add_parser(
        "serve", help="Run in service mode, for use by Puya Language Servers"
    )
    serve_parser.add_argument(
        "--single-request",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="exit after first request",
    )

    parsed_args = _PuyaCLIArgs()
    parser.parse_args(namespace=parsed_args)

    if parsed_args.command == "serve":
        with _handle_puya_exit():
            start_puya_service(
                log_level=parsed_args.log_level, single_request=parsed_args.single_request
            )
    else:
        # Regular execution requires options and awst
        if not parsed_args.options or not parsed_args.awst:
            parser.error("--options and --awst are required")

        configure_logging(min_log_level=parsed_args.log_level, log_format=parsed_args.log_format)

        options_json = parsed_args.options.read_text("utf8")
        assert parsed_args.awst
        awst_json = _read_text_from_maybe_compressed_file(parsed_args.awst)
        source_annotations_json = None
        if parsed_args.source_annotations:
            source_annotations_json = parsed_args.source_annotations.read_text("utf8")
        with _handle_puya_exit():
            main(
                options_json=options_json,
                awst_json=awst_json,
                source_annotations_json=source_annotations_json,
            )


@contextlib.contextmanager
def _handle_puya_exit() -> Iterator[None]:
    try:
        yield
    except PuyaExitError as ex:
        sys.exit(ex.exit_code)


def _read_text_from_maybe_compressed_file(path: Path) -> str:
    if path.suffix in (".gz", ".gzip"):
        with gzip.open(path, mode="rt", encoding="utf8") as fp:
            return fp.read()
    else:
        return path.read_text("utf8")


if __name__ == "__main__":
    cli()
