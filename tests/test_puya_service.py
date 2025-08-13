import json
import shutil
import subprocess
import sys
from collections.abc import AsyncGenerator

import pytest
import pytest_asyncio
from pygls.client import JsonRPCClient
from pygls.exceptions import JsonRpcException, PyglsError

from puya.awst.serialize import get_converter
from puya.log import Log, LogLevel
from puya.main import PuyaOptionsWithCompilationSet
from puya.puya_service import (
    CompileParams,
    CompileResult,
    PuyaProtocol,
)
from puya.utils import unique
from tests import EXAMPLES_DIR
from tests.utils import get_awst_cache, narrow_sources, narrowed_parse_result


class _JsonRPCClient(JsonRPCClient):
    def report_server_error(
        self, error: Exception, source: type[PyglsError] | type[JsonRpcException]
    ) -> None:
        self.protocol.send_request("shutdown")
        print(f"puya service error: {error=}, {source=}", file=sys.stderr)  # noqa: T201


@pytest_asyncio.fixture(loop_scope="module", scope="module")
async def client() -> AsyncGenerator[JsonRPCClient]:
    # Find the puya executable path
    puya_path = shutil.which("puya")
    assert puya_path is not None, "could not find puya executable"
    client = _JsonRPCClient(PuyaProtocol, get_converter)
    # start the server
    await client.start_io(puya_path, "serve")

    try:
        # yield client for test to use
        yield client
    finally:
        # shutdown and clean up the client
        client.protocol.send_request("shutdown")
        await client.stop()  # type: ignore[no-untyped-call]
        assert client.stopped, "expected client to have stopped"


@pytest.fixture(scope="session")
def hello_world_arc4_compile_params() -> CompileParams:
    example_path = EXAMPLES_DIR / "hello_world_arc4"

    cache = get_awst_cache()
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
        log_level=LogLevel.debug,
    )


@pytest.mark.asyncio(loop_scope="module")
async def test_puya_service_compile(
    client: JsonRPCClient,
    hello_world_arc4_compile_params: CompileParams,
) -> None:
    response = await client.protocol.send_request_async("compile", hello_world_arc4_compile_params)
    assert isinstance(response, CompileResult), "expected compile result"

    log_errors = [log for log in response.logs if log.level == LogLevel.error]
    assert log_errors == [], "analysis contained errors"


def test_puya_oneshot(hello_world_arc4_compile_params: CompileParams) -> None:
    puya_path = shutil.which("puya")
    assert puya_path is not None, "could not find puya"
    process = subprocess.Popen(
        [puya_path, "oneshot"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
    )
    converter = get_converter()
    data = converter.dumps(hello_world_arc4_compile_params)
    stdout_data, stderr_data = process.communicate(input=f"{len(data)}\n{data}")

    assert process.returncode == 0, "expected process to end successfully"
    assert not stderr_data, "expected no stderr output"
    log_json = [json.loads(line) for line in stdout_data.splitlines()]
    logs = converter.structure(log_json, list[Log])

    log_errors = [log for log in logs if log.level == LogLevel.error]
    assert log_errors == [], "analysis contained errors"
