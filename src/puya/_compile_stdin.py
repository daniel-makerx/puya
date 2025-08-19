from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import BinaryIO

import attrs
from immutabledict import immutabledict

from puya.awst.nodes import AWST
from puya.awst.serialize import get_converter
from puya.compile import awst_to_teal
from puya.errors import log_exceptions
from puya.log import (
    LogFormat,
    LoggingContext,
    LogLevel,
    configure_logging,
    get_logger,
    logging_context,
    wrap_io,
)
from puya.main import PuyaOptionsWithCompilationSet, match_compilation_set
from puya.utils import get_cwd, set_cwd

logger = get_logger(__name__)


@attrs.frozen
class CompileParams:
    awst: AWST
    options: PuyaOptionsWithCompilationSet
    """compilation options"""
    log_level: LogLevel = LogLevel.info
    """logs at and above this level will be in the response"""
    source_annotations: Mapping[Path, Sequence[str] | None] = immutabledict()
    """absolute paths mapped to their lines"""
    base_path: Path | None = None
    """base path to use when making paths relative"""


def compile_from_stdin(stdin: BinaryIO, stdout: BinaryIO) -> None:
    # initial configuration so we can log errors
    wrapped = wrap_io(stdout)
    configure_logging(
        min_log_level=LogLevel.error,
        log_format=LogFormat.json,
        file=wrapped,
        reconfigure_stdio=False,
        cache_logger=False,
    )
    with logging_context() as log_ctx, log_exceptions():
        length = _read_length(log_ctx, stdin)

        converter = get_converter()
        params = converter.loads(stdin.read(length), CompileParams)

        # reconfigure with the provided log level
        configure_logging(
            min_log_level=params.log_level,
            log_format=LogFormat.json,
            file=wrapped,
            reconfigure_stdio=False,
            cache_logger=False,
        )

        with (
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


_CONTENT_LENGTH_HEADER = "Content-Length:"


def _read_length(log_ctx: LoggingContext, stdin: BinaryIO) -> int:
    length = None
    while line_b := stdin.readline().strip():
        try:
            line = line_b.decode("utf8")
        except UnicodeDecodeError:
            logger.error(f"non utf8 header: {line_b!r}")  # noqa: TRY400
            continue

        if line.startswith(_CONTENT_LENGTH_HEADER):
            value = line.removeprefix(_CONTENT_LENGTH_HEADER)
            try:
                length = int(value)
            except ValueError:
                logger.error(f"malformed header: {line}")  # noqa: TRY400
        else:
            logger.error(f"unsupported header: {line}")
    log_ctx.exit_if_errors()
    if length is None:
        logger.error("content length not specified")
    log_ctx.exit_if_errors()
    assert length is not None
    return length
