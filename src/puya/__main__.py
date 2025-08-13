import argparse
import contextlib
import gzip
import sys
from importlib.metadata import version
from multiprocessing import freeze_support
from pathlib import Path

import attrs

from puya.awst.serialize import get_converter
from puya.compile import awst_to_teal
from puya.errors import PuyaExitError, log_exceptions
from puya.log import LogFormat, LogLevel, configure_logging, get_logger, logging_context
from puya.main import main, match_compilation_set
from puya.puya_service import CompileParams
from puya.utils import get_cwd, set_cwd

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

    # Create subparsers for commands
    subparsers = parser.add_subparsers(dest="command", help="Commands")

    # Service command
    subparsers.add_parser("serve", help="Run in service mode")
    subparsers.add_parser("oneshot", help="Compile from stdin")

    parsed_args = _PuyaCLIArgs()
    parser.parse_args(namespace=parsed_args)

    if parsed_args.command == "serve":
        _serve(parsed_args.log_level)

        return
    elif parsed_args.command == "oneshot":
        _oneshot()
        return
    else:
        # Regular execution requires options and awst
        if not parsed_args.options or not parsed_args.awst:
            parser.error("--options and --awst are required when not running in service mode")

        configure_logging(min_log_level=parsed_args.log_level, log_format=parsed_args.log_format)

    options_json = parsed_args.options.read_text("utf8")
    assert parsed_args.awst
    awst_json = _read_text_from_maybe_compressed_file(parsed_args.awst)
    source_annotations_json = None
    if parsed_args.source_annotations:
        source_annotations_json = parsed_args.source_annotations.read_text("utf8")
    try:
        main(
            options_json=options_json,
            awst_json=awst_json,
            source_annotations_json=source_annotations_json,
        )
    except PuyaExitError as ex:
        sys.exit(ex.exit_code)


def _read_text_from_maybe_compressed_file(path: Path) -> str:
    if path.suffix in (".gz", ".gzip"):
        with gzip.open(path, mode="rt", encoding="utf8") as fp:
            return fp.read()
    else:
        return path.read_text("utf8")


def _serve(log_level: LogLevel) -> None:
    from puya.puya_service import create_server

    # log to stderr to prevent interference with jsonrpc
    configure_logging(min_log_level=log_level, file=sys.stderr)

    logger.info("Starting puyad server...")
    puyad_server = create_server()

    puyad_server.start_io()


def _oneshot() -> None:
    length = int(sys.stdin.readline())
    converter = get_converter()
    params = converter.loads(sys.stdin.read(length), CompileParams)
    configure_logging(min_log_level=params.log_level, log_format=LogFormat.json)
    with (
        logging_context() as log_ctx,
        contextlib.suppress(PuyaExitError),
        log_exceptions(),
        set_cwd(params.base_path or get_cwd()),
    ):
        compilation_set = match_compilation_set(params.options.compilation_set, params.awst)
        awst_to_teal(
            log_ctx,
            params.options,
            compilation_set,
            params.source_annotations,
            params.awst,
        )


if __name__ == "__main__":
    cli()
