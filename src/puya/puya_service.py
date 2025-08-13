import contextlib
import gc
import logging
import os
import signal
import sys
import types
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
from puya.log import Log, LogLevel, logging_context
from puya.main import PuyaOptionsWithCompilationSet, match_compilation_set
from puya.options import PuyaOptions
from puya.utils import set_cwd

NAME = "puyad"
VERSION = version("puyapy")

# Set up logger
logger = logging.getLogger(__name__)


@attrs.frozen
class AnalyseParams:
    awst: AWST
    compilation_set: dict[str, Path]


@attrs.frozen
class AnalyseResult:
    logs: Sequence[Log]
    timings: Mapping[str, tuple[float, int]]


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
    logs: Sequence[Log]


@attrs.frozen(kw_only=True)
class _RPCMessage:
    id: int | str
    jsonrpc: str = attrs.field(default="2.0")


@attrs.frozen(kw_only=True)
class AnalyseRequest(_RPCMessage):
    params: AnalyseParams
    method: typing.Literal["analyse"] = "analyse"


@attrs.frozen(kw_only=True)
class AnalyseResponse(_RPCMessage):
    result: AnalyseResult


@attrs.frozen(kw_only=True)
class CompileRequest(_RPCMessage):
    params: CompileParams
    method: typing.Literal["compile"] = "compile"


@attrs.frozen(kw_only=True)
class CompileResponse(_RPCMessage):
    result: CompileResult


# Map of method name to (request type, response type)
_TYPES: dict[str, tuple[type | None, type | None]] = {
    "analyse": (AnalyseRequest, AnalyseResponse),
    "compile": (CompileRequest, CompileResponse),
}


class PuyaProtocol(JsonRPCProtocol):
    """Custom protocol implementation that adds type support for our methods."""

    def get_message_type(self, method: str) -> type | None:
        return _TYPES.get(method, (None, None))[0]

    def get_result_type(self, method: str) -> type | None:
        return _TYPES.get(method, (None, None))[1]


class PuyaServer(JsonRPCServer):
    """Extended JsonRPCServer with proper signal handling."""

    def __init__(
        self,
        protocol_cls: type[JsonRPCProtocol] = PuyaProtocol,
        converter_func: Callable[..., typing.Any] = get_converter,
        **kwargs: typing.Any,
    ) -> None:
        super().__init__(protocol_cls, converter_func, **kwargs)
        self._exit_handler_installed = False

    def install_signal_handlers(self) -> None:
        """Install signal handlers for clean shutdown."""
        if self._exit_handler_installed:
            return

        def handle_exit(sig: int, _frame: types.FrameType | None) -> typing.NoReturn:
            logger.info(f"Received signal {sig}, shutting down...")
            # Ensure all logging is flushed
            sys.stdout.flush()
            sys.stderr.flush()
            logging.shutdown()

            # Terminate the process
            os._exit(0)

        signal.signal(signal.SIGINT, handle_exit)
        signal.signal(signal.SIGTERM, handle_exit)
        self._exit_handler_installed = True

    def start_io(
        self,
        stdin: typing.BinaryIO | None = None,
        stdout: typing.BinaryIO | None = None,
    ) -> None:
        """Start the server with proper signal handling."""
        self.install_signal_handlers()
        logger.info(f"{NAME} server started (version {VERSION})")
        super().start_io(stdin, stdout)


def create_server(thread_count: int = 2) -> PuyaServer:
    """Create and configure a server with thread pooling."""
    server = PuyaServer(max_workers=thread_count)

    @server.feature("shutdown")
    def shutdown(ls: PuyaServer, _params: object) -> None:
        ls.shutdown()  # type: ignore[no-untyped-call]

    @server.feature("compile")
    @server.thread()
    def compile_(params: CompileParams) -> CompileResult:
        with (
            logging_context() as log_ctx,
            contextlib.suppress(PuyaExitError),
            log_exceptions(),
            set_cwd(params.base_path or Path.cwd()),
        ):
            compilation_set = match_compilation_set(params.options.compilation_set, params.awst)
            awst_to_teal(
                log_ctx,
                params.options,
                compilation_set,
                params.source_annotations,
                params.awst,
            )

        log_level = params.log_level
        result = CompileResult(logs=[log for log in log_ctx.logs if log.level >= log_level])
        return result

    @server.feature("analyse")
    @server.thread()
    def analyse(params: AnalyseParams) -> AnalyseResult:
        """Analyzes Python code to produce diagnostics."""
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

    return server
