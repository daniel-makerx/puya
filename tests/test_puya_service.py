import contextlib
import shutil
import time
from collections import defaultdict
from collections.abc import AsyncGenerator, Mapping
from pathlib import Path

import pytest
from pygls.client import JsonRPCClient

from puya.awst.serialize import awst_from_json, get_converter
from puya.compile import awst_to_teal
from puya.errors import PuyaExitError, log_exceptions
from puya.log import LogLevel, logging_context
from puya.options import PuyaOptions
from puya.parse import DictSourceProvider
from puya.puya_service import AnalyseParams, AnalyseResult, PuyaProtocol
from tests import EXAMPLES_DIR, TEST_CASES_DIR
from tests.utils import get_awst_cache


@pytest.fixture
async def client() -> AsyncGenerator[JsonRPCClient]:
    # Find the puya executable path
    puya_path = shutil.which("puya")
    assert puya_path is not None, "could not find puya executable"
    client = JsonRPCClient(PuyaProtocol, get_converter)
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


@pytest.fixture
def analyse_params(tmp_path: Path) -> AnalyseParams:
    # Generate AWST for testing
    awst_cache_examples = get_awst_cache(EXAMPLES_DIR)
    awst_cache_test_cases = get_awst_cache(TEST_CASES_DIR)
    akita_path = Path.home() / "Downloads" / "module.awst.json"
    akita_awst = awst_from_json(akita_path.read_text("utf8"))
    awst = [*awst_cache_examples.module_awst, *awst_cache_test_cases.module_awst, *akita_awst]
    compilation_set_ids = (
        *awst_cache_examples.compilation_set,
        *awst_cache_test_cases.compilation_set,
        "smart_contracts/arc58/account/contract.algo.ts::AbstractedAccount",
    )
    compilation_set = {str(key): tmp_path / key for key in compilation_set_ids}
    compilation_set[compilation_set_ids[-1]] = Path(__file__).parent.parent / "akita_out"
    return AnalyseParams(
        awst=awst,
        compilation_set=compilation_set,
    )


def test_pipeline(analyse_params: AnalyseParams) -> None:
    options = PuyaOptions(
        output_teal=True,
        output_ssa_ir=True,
        output_optimization_ir=True,
        output_destructured_ir=True,
        output_arc56=True,
        optimization_level=0,
        optimizations_override={
            "repeated_expression_elimination": False,
            "perform_subroutine_inlining": False,
            "intrinsic_simplifier": False,
            "copy_propagation": False,
            "elide_itxn_field_calls": True,
            "simplify_control_ops, loop=True": True,
            # "remove_linear_jump": True,
            # "remove_empty_blocks": True,
            # "remove_unreachable_blocks": True,
            "encode_decode_pair_elimination": True,
            "merge_chained_aggregate_reads": True,
            "replace_aggregate_box_ops": True,
            "minimize_box_exist_asserts": True,
            "constant_reads_and_unobserved_writes_elimination": True,
        },
    )
    options = PuyaOptions(optimization_level=1)
    warm_up = 1
    num_loops = 5
    all_timings = []
    for loop in range(num_loops + warm_up):
        with (
            logging_context() as log_ctx,
            contextlib.suppress(PuyaExitError),
            log_exceptions(),
        ):
            # Process the compilation
            awst_to_teal(
                log_ctx,
                options,
                analyse_params.compilation_set,  # type: ignore[arg-type]
                DictSourceProvider({}),
                analyse_params.awst,
            )
        timings = log_ctx.stopwatch.stop()
        if loop >= warm_up:
            all_timings.append(timings)
    _average_and_report_timings(all_timings)


async def test_puya_service_analyse(analyse_params: AnalyseParams, client: JsonRPCClient) -> None:
    """Integration test for Puya service mode."""

    start = time.time()
    response = await client.protocol.send_request_async("analyse", analyse_params)
    assert isinstance(response, AnalyseResult), "expected analyse result"
    timings = dict(response.timings)
    logs = response.logs
    request_duration = time.time() - start
    analyse_start = timings.pop("Start")
    analyse_end = timings.pop("End")
    analyse_duration = analyse_end - analyse_start
    timings["overhead"] = request_duration - analyse_duration
    _report_timings(timings, analyse_duration)

    log_errors = [log for log in logs if log.level == LogLevel.error]
    assert log_errors == [], "analysis contained errors"


def _average_and_report_timings(timings: list[dict[str, float]]) -> None:
    num_timings = len(timings)
    total_duration = 0.0
    total_timings = defaultdict[str, float](float)
    for timing in timings:
        analyse_start = timing.pop("Start")
        analyse_end = timing.pop("End")
        total_duration += analyse_end - analyse_start
        for name, value in timing.items():
            total_timings[name] += value

    average_timings = {name: value / num_timings for name, value in total_timings.items()}
    _report_timings(average_timings, total_duration / num_timings)


def _report_timings(timings: Mapping[str, float], total: float) -> None:
    report = []
    for lap, duration in timings.items():
        percent = duration / total
        report.append(f"{lap}: {duration:.2f}s ({percent:.1%})")
    report.append(f"Total: {total:.2f}s")
    print(*report, sep="\n")  # noqa: T201
