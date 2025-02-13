import contextlib
import gzip
from pathlib import Path

import pytest

from puya.awst import nodes as awst_nodes
from puya.awst.serialize import awst_from_json
from puya.compile import awst_to_teal
from puya.errors import PuyaExitError, log_exceptions
from puya.log import get_logger, logging_context
from puya.options import PuyaOptions
from puya.parse import DictSourceProvider
from puya.service import AnalyseParams
from puya.utils import pushd
from tests import VCS_ROOT

logger = get_logger(__name__)


_ANALYSE_DIR = VCS_ROOT / "tests" / "analyse"
_RETI_AWST = _ANALYSE_DIR / "reti.awst.json.zip"


@pytest.fixture(scope="session")
def reti_analyse_params() -> AnalyseParams:
    reti_json = gzip.decompress(_RETI_AWST.read_bytes()).decode("utf-8")
    awst = awst_from_json(reti_json)
    return AnalyseParams(awst=awst)


def test_reti(reti_analyse_params: AnalyseParams) -> None:
    options = PuyaOptions(
        # options chosen to make analysis as fast as possible
        optimization_level=0,
        debug_level=0,
        optimizations_override={
            "perform_subroutine_inlining": False,
            "merge_chained_aggregate_reads": True,
            "replace_aggregate_box_ops": True,
        },
    )

    # path is not required for analysis, as nothing is output
    # and all results are returned with absolute paths
    dummy_path = Path.cwd()
    with (
        logging_context() as log_ctx,
        contextlib.suppress(PuyaExitError),
        log_exceptions(),
        pushd(dummy_path),
    ):
        awst = reti_analyse_params.awst
        compilation_set = {
            a.id: dummy_path
            for a in awst
            if isinstance(a, awst_nodes.Contract | awst_nodes.LogicSignature)
        }
        # Process the compilation
        awst_to_teal(
            log_ctx,
            options,
            compilation_set,
            DictSourceProvider(),
            awst,
        )
