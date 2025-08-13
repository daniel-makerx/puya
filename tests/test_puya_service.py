import shutil
import sys
from collections.abc import AsyncGenerator

import pytest
import pytest_asyncio
from pygls.client import JsonRPCClient
from pygls.exceptions import JsonRpcException, PyglsError

from puya.awst.serialize import get_converter
from puya.log import LogLevel
from puya.main import PuyaOptionsWithCompilationSet
from puya.puya_service import (
    CompileParams,
    CompileResult,
    PuyaProtocol,
)
from puya.utils import unique
from tests import EXAMPLES_DIR
from tests.utils import get_awst_cache

pytestmark = pytest.mark.asyncio(loop_scope="module")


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

    cache = get_awst_cache(EXAMPLES_DIR)
    awst = cache.module_awst
    paths = [awst.source_location.file for awst in awst]

    return CompileParams(
        awst=awst,
        options=PuyaOptionsWithCompilationSet(
            compilation_set={
                "examples.hello_world_arc4.contract.HelloWorldContract": example_path / "out"
            },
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
    )


async def test_puya_service_compile(
    client: JsonRPCClient,
    hello_world_arc4_compile_params: CompileParams,
) -> None:
    """Integration test for Puya service mode."""

    response = await client.protocol.send_request_async("compile", hello_world_arc4_compile_params)
    assert isinstance(response, CompileResult), "expected compile result"

    log_errors = [log for log in response.logs if log.level == LogLevel.error]
    assert log_errors == [], "analysis contained errors"
