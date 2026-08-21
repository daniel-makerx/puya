import shutil
import sys
import time
from collections.abc import AsyncGenerator
from pathlib import Path

import pytest
import pytest_asyncio
from pygls.client import JsonRPCClient
from pygls.exceptions import JsonRpcException, PyglsError

from puya.awst.serialize import awst_from_json, get_converter
from puya.log import LogLevel
from puya.main import PuyaOptionsWithCompilationSet
from puya.puya_service import (
    AnalyseParams,
    AnalyseResult,
    CompileParams,
    CompileResult,
    PuyaProtocol,
)
from puya.utils import unique
from tests import EXAMPLES_DIR, TEST_CASES_DIR, VCS_ROOT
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
def analyse_params_all(tmp_path: Path) -> AnalyseParams:
    # Generate AWST for testing
    awst_cache_examples = get_awst_cache(EXAMPLES_DIR)
    awst_cache_test_cases = get_awst_cache(TEST_CASES_DIR)
    awst = [*awst_cache_examples.module_awst, *awst_cache_test_cases.module_awst]
    compilation_set_ids = (
        *awst_cache_examples.compilation_set,
        *awst_cache_test_cases.compilation_set,
    )
    compilation_set = {str(key): tmp_path / key for key in compilation_set_ids}
    return AnalyseParams(
        awst=awst,
        compilation_set=compilation_set,
    )


@pytest.fixture(scope="session")
def analyse_params() -> AnalyseParams:
    example_path = EXAMPLES_DIR / "hello_world_arc4"

    cache = get_awst_cache(EXAMPLES_DIR)
    awst = cache.module_awst

    compilation_set = {"examples.hello_world_arc4.contract.HelloWorldContract": example_path}

    return AnalyseParams(
        awst=awst,
        compilation_set=compilation_set,
    )


@pytest.fixture(scope="session")
def analyse_params_akita() -> AnalyseParams:
    akita_path = Path.home() / "Downloads" / "module.awst.json"
    awst = awst_from_json(akita_path.read_text("utf8"))
    compilation_set = {
        "smart_contracts/arc58/account/contract.algo.ts::AbstractedAccount": VCS_ROOT / "akita_out"
    }

    return AnalyseParams(
        awst=awst,
        compilation_set=compilation_set,
    )


async def test_puya_service_compile(
    client: JsonRPCClient,
    analyse_params: AnalyseParams,
) -> None:
    """Integration test for Puya service mode."""
    paths = [awst.source_location.file for awst in analyse_params.awst]
    params = CompileParams(
        awst=analyse_params.awst,
        options=PuyaOptionsWithCompilationSet(
            compilation_set={
                k: analyse_params.compilation_set[k] / "out"
                for k in analyse_params.compilation_set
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
    response = await client.protocol.send_request_async("compile", params)
    assert isinstance(response, CompileResult), "expected compile result"

    log_errors = [log for log in response.logs if log.level == LogLevel.error]
    assert log_errors == [], "analysis contained errors"


@pytest.mark.parametrize("n", [0, 1, 2, 3, 4])
async def test_puya_service_analyse(
    analyse_params: AnalyseParams,
    client: JsonRPCClient,
    n: int,  # noqa: ARG001
) -> None:
    """Integration test for Puya service mode."""

    start = time.time()
    response = await client.protocol.send_request_async("analyse", analyse_params)
    assert isinstance(response, AnalyseResult), "expected analyse result"
    timings = dict(response.timings)
    logs = response.logs
    request_duration = time.time() - start
    analyse_start, _ = timings.pop("Start")
    analyse_end, _ = timings.pop("End")
    analyse_duration = analyse_end - analyse_start
    timings["Analyse"] = analyse_duration, 1
    timings["Overhead"] = (request_duration - analyse_duration, 1)
    timings["Total"] = request_duration, 1
    print()  # noqa: T201
    print(_report_timings(timings))  # noqa: T201

    log_errors = [log for log in logs if log.level == LogLevel.error]
    assert log_errors == [], "analysis contained errors"


def _report_timings(timings: dict[str, tuple[float, int]]) -> str:
    import prettytable

    writer = prettytable.PrettyTable(
        field_names=["Lap", "Duration (s)", "count", "%"],
        float_format=".2",
        align="r",
    )
    writer.set_style(prettytable.TableStyle.MARKDOWN)
    writer.align["Lap"] = "l"
    total, _ = timings["Total"]
    for lap, (duration, count) in timings.items():
        percent = duration / total
        writer.add_row(row=[lap, f"{duration * 1000:.1f}ms", count, f"{percent:.1%}"])

    return writer.get_string()
