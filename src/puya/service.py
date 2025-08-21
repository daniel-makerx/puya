import contextlib
import gc
import logging
import sys
import typing
from collections.abc import Callable, Mapping, Sequence
from importlib.metadata import version
from pathlib import Path

import attrs
from immutabledict import immutabledict
from pygls.protocol.json_rpc import JsonRPCProtocol
from pygls.server import JsonRPCServer

from puya.awst.nodes import AWST
from puya.awst.serialize import get_converter
from puya.compile import awst_to_teal
from puya.errors import PuyaExitError, log_exceptions
from puya.log import Log, LogLevel, configure_logging, configure_stdio, get_logger, logging_context
from puya.main import PuyaOptionsWithCompilationSet, match_compilation_set
from puya.options import PuyaOptions
from puya.utils import pushd

NAME = "puyad"
VERSION = version("puyapy")

# Set up logger
logger = get_logger(__name__)


@attrs.frozen
class AnalyseParams:
    awst: AWST
    compilation_set: dict[str, Path]
    base_path: Path | None = None
    """base path to use when making paths relative"""


@attrs.frozen
class AnalyseResult:
    logs: list[Log]
    timings: dict[str, tuple[float, int]]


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


@attrs.frozen
class CompileResult:
    logs: list[Log]


@attrs.frozen(kw_only=True)
class _RPCMessage:
    id: int | str
    jsonrpc: str = attrs.field(default="2.0")


@attrs.frozen(kw_only=True)
class AnalyseRequest(_RPCMessage):
    params: AnalyseParams
    method: str


@attrs.frozen(kw_only=True)
class AnalyseResponse(_RPCMessage):
    result: AnalyseResult


@attrs.frozen(kw_only=True)
class CompileRequest(_RPCMessage):
    params: CompileParams
    method: str


@attrs.frozen(kw_only=True)
class CompileResponse(_RPCMessage):
    result: CompileRequest


# Map of method name to (request type, response type)
_TYPES: dict[str, tuple[type | None, type | None]] = {
    "analyse": (AnalyseRequest, AnalyseResponse),
    "compile": (CompileRequest, CompileResponse),
}


class PuyaProtocol(JsonRPCProtocol):
    """Custom protocol implementation that adds type support for our methods."""

    def get_message_type(self, method: str) -> type | None:
        logger.info(f"get_message_type: {method}")
        try:
            return _TYPES[method][0]
        except KeyError:
            return None

    def get_result_type(self, method: str) -> type | None:
        logger.info(f"get_result_type: {method}")
        try:
            return _TYPES[method][1]
        except KeyError:
            return None


class PuyaServer(JsonRPCServer):
    def start_io(
        self,
        stdin: typing.BinaryIO | None = None,
        stdout: typing.BinaryIO | None = None,
    ) -> None:
        logger.info(f"{NAME} server started (version {VERSION})")
        super().start_io(stdin, stdout)


_TRequest = typing.TypeVar("_TRequest")
_TResponse = typing.TypeVar("_TResponse")
_Handler = Callable[[_TRequest], _TResponse]


def _with_shutdown(server: PuyaServer, f: _Handler) -> _Handler:
    def wrapped(p: _TRequest) -> _TResponse:
        result = f(p)
        logger.info("single request complete, shutting down")
        server.shutdown()
        return result

    return wrapped


def create_server(max_workers: int | None, *, single_request: bool = False) -> PuyaServer:
    server = PuyaServer(PuyaProtocol, get_converter, max_workers=max_workers)

    def feature(name: str, *, thread: bool = True) -> Callable[[_Handler], _Handler]:
        def decorator(f: _Handler) -> _Handler:
            f = server.feature(name)(f)
            if thread:
                f = server.thread()(f)
            if single_request:
                f = _with_shutdown(server, f)
            return f

        return decorator

    @server.feature("shutdown")  # , thread=False)
    def shutdown(ls: PuyaServer, _params: object) -> None:
        ls.shutdown()  # type: ignore[no-untyped-call]

    @server.feature("analyse")
    @server.thread()
    def analyse(params: AnalyseParams) -> AnalyseResult:
        # TODO: want to disable GC during analysis, and then perform a collect when idle
        gc.disable()
        options = PuyaOptions(
            optimization_level=0,
            debug_level=0,
            optimizations_override={
                "perform_subroutine_inlining": False,
                "merge_chained_aggregate_reads": True,
                "replace_aggregate_box_ops": True,
            },
        )

        with (
            logging_context() as log_ctx,
            contextlib.suppress(PuyaExitError),
            log_exceptions(),
            pushd(params.base_path),
        ):
            awst = params.awst
            compilation_set = match_compilation_set(params.compilation_set, params.awst)
            # Process the compilation
            awst_to_teal(
                log_ctx,
                options,
                compilation_set,
                {},
                awst,
            )

        timings = log_ctx.stopwatch.stop()
        result = AnalyseResult(
            logs=[log for log in log_ctx.logs if log.level >= LogLevel.info], timings=timings
        )
        return result

    @server.feature("compile")
    @server.thread()
    def compile_(params: CompileParams) -> CompileResult:
        with (
            logging_context() as log_ctx,
            contextlib.suppress(PuyaExitError),
            log_exceptions(),
            pushd(params.base_path),
        ):
            awst = params.awst
            options = params.options
            compilation_set = match_compilation_set(options.compilation_set, params.awst)
            # Process the compilation
            awst_to_teal(
                log_ctx,
                options,
                compilation_set,
                {},
                awst,
            )

        result = CompileResult(logs=[log for log in log_ctx.logs if log.level >= params.log_level])
        return result

    return server


def start_puya_service(log_level: LogLevel, *, single_request: bool) -> None:
    # log to stderr to prevent interference with jsonrpc
    # configure stdio before capturing stderr
    configure_stdio()
    configure_logging(min_log_level=log_level, file=sys.stderr)
    logging.basicConfig(
        # format="%(message)s",
        stream=sys.stderr,
        level=log_level.value,
    )
    logger.info("Starting puyad server...")
    max_workers = 1 if single_request else None
    puyad_server = create_server(max_workers, single_request=single_request)
    puyad_server.start_io()
