import asyncio
import shutil
import sys
import time
from collections.abc import AsyncGenerator
from threading import Event

import pytest
import pytest_asyncio
from pygls.client import JsonRPCClient
from pygls.exceptions import JsonRpcException, PyglsError

from puya.awst.serialize import get_converter
from puya.log import LogLevel
from puya.main import PuyaOptionsWithCompilationSet
from puya.service import CompileParams, CompileResult, PuyaProtocol
from puya.utils import unique
from tests import EXAMPLES_DIR
from tests.utils import get_awst_cache, narrow_sources, narrowed_parse_result


class _JsonRPCClient(JsonRPCClient):
    def report_server_error(
        self, error: Exception, source: type[PyglsError] | type[JsonRpcException]
    ) -> None:
        _stderr(f"puya service error: {error=}, {source=}")
        self.protocol.send_request("shutdown")


def _stderr(msg: str) -> None:
    at = time.strftime("%H:%M:%S")
    print(f"server ({at}): {msg}", file=sys.stderr, flush=True)  # noqa: T201


async def _read_stderr(stderr: asyncio.StreamReader, stop_event: Event) -> None:
    while not stop_event.is_set():
        line = await stderr.readline()
        _stderr(line.decode("utf8"))


@pytest_asyncio.fixture(loop_scope="module", scope="module")
async def client() -> AsyncGenerator[JsonRPCClient]:
    # Find the puya executable path
    puya_path = shutil.which("puya")
    assert puya_path is not None, "could not find puya executable"
    client = _JsonRPCClient(PuyaProtocol, get_converter)
    # start the server
    await client.start_io(puya_path, "serve")
    stderr = client._server.stderr  # noqa: SLF001
    stop_event = client._stop_event  # noqa: SLF001
    task = asyncio.create_task(
        _read_stderr(stderr, stop_event),
    )
    client._async_tasks.append(task)  # noqa: SLF001

    try:
        # yield client for test to use
        yield client
    finally:
        # shutdown and clean up the client
        client.protocol.send_request("shutdown")
        # stderr = await client._server.stderr.read()
        # _stderr(stderr.decode("utf8"))
        await client.stop()  # type: ignore[no-untyped-call]
        assert client.stopped, "expected client to have stopped"


@pytest.fixture(scope="session")
def hello_world_arc4_compile_params() -> CompileParams:
    example_path = EXAMPLES_DIR / "hello_world_arc4"

    cache = get_awst_cache(EXAMPLES_DIR)
    narrow_sources_by_path, base_compilation_set = narrow_sources(cache, example_path)
    # this should be correct and exhaustive but relies on independence of examples
    awst = [n for n in cache.module_awst if n.source_location.file in narrow_sources_by_path]
    narrowed_parse_result(cache.parse_result, example_path)
    paths = narrow_sources_by_path.keys()

    return CompileParams(
        awst=awst,
        options=PuyaOptionsWithCompilationSet(
            compilation_set={k: v / "out" for k, v in base_compilation_set.items()},
            output_op_statistics=True,
            output_teal=True,
            output_bytecode=True,
            output_source_map=True,
            output_arc32=True,
            output_arc56=False,  # excluded due to different compiler version output
            output_ssa_ir=True,
            output_optimization_ir=True,
            output_destructured_ir=True,
            output_memory_ir=True,
        ),
        source_annotations={
            path: path.read_text("utf8").splitlines() for path in unique(paths) if path is not None
        },
        base_path=EXAMPLES_DIR,
        log_level=LogLevel.info,
    )


async def test_puya_service_compile(
    client: JsonRPCClient,
    hello_world_arc4_compile_params: CompileParams,
) -> None:
    _stderr("before send_request_async")
    response = await client.protocol.send_request_async("compile", hello_world_arc4_compile_params)
    _stderr("after send_request_async")
    assert isinstance(response, CompileResult)

    logs = response.logs

    log_errors = [log for log in logs if log.level == LogLevel.error]
    assert log_errors == [], "analysis contained errors"
    client.protocol.send_request("shutdown")
