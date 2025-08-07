import itertools
import typing
from collections import defaultdict
from collections.abc import Iterator, Mapping, Sequence

import attrs

from puya.ir import models as ir
from puya.ir._puya_lib import PuyaLibIR
from puya.ir._utils import multi_value_to_values
from puya.ir.models import MultiValue, Subroutine, Value, ValueProvider
from puya.ir.op_utils import assign_targets
from puya.ir.register_context import IRRegisterContext
from puya.ir.types_ import IRType
from puya.ir.visitor import IRTraverser
from puya.ir.visitor_mutator import IRMutator
from puya.parse import SourceLocation


@attrs.define(kw_only=True)
class MutatingRegisterContext(IRMutator, IRRegisterContext):
    temp_prefix: str
    subroutine: ir.Subroutine
    _versions: dict[str, int] = attrs.field()
    _tmp_counters: defaultdict[str, Iterator[int]] = attrs.field(
        factory=lambda: defaultdict(itertools.count)
    )
    _embedded_funcs: Mapping[PuyaLibIR, Subroutine]

    @_versions.default
    def _versions_factory(self) -> dict[str, int]:
        return _VersionGatherer.gather(self.subroutine)

    def process_and_validate(self) -> None:
        for block in self.subroutine.body:
            self.visit_block(block)
        self.subroutine.validate_with_ssa()

    @typing.override
    def resolve_embedded_func(self, full_name: PuyaLibIR) -> Subroutine:
        return self._embedded_funcs[full_name]

    @typing.override
    def materialise_value_provider(
        self, value_provider: ValueProvider, description: str | Sequence[str]
    ) -> list[Value]:
        if isinstance(value_provider, MultiValue):
            return multi_value_to_values(value_provider)
        descriptions = (
            [description] * len(value_provider.types)
            if isinstance(description, str)
            else description
        )
        targets = [
            self.new_register(self.next_tmp_name(desc), ir_type, value_provider.source_location)
            for ir_type, desc in zip(value_provider.types, descriptions, strict=True)
        ]
        assign_targets(
            self,
            source=value_provider,
            targets=targets,
            assignment_location=value_provider.source_location,
        )
        return list(targets)

    def _next_version(self, name: str) -> int:
        try:
            version = self._versions[name] + 1
        except KeyError:
            version = 0
        self._versions[name] = version
        return version

    @typing.override
    def new_register(
        self, name: str, ir_type: IRType, location: SourceLocation | None
    ) -> ir.Register:
        return ir.Register(
            name=name,
            version=self._next_version(name),
            ir_type=ir_type,
            source_location=location,
        )

    @typing.override
    def next_tmp_name(self, description: str) -> str:
        counter_value = next(self._tmp_counters[description])
        # temp prefix should ensure uniqueness with other temps
        return ir.TMP_VAR_INDICATOR.join(
            (
                self.temp_prefix,
                description,
                str(counter_value),
            )
        )

    @typing.override
    def add_assignment(
        self, targets: list[ir.Register], source: ir.ValueProvider, loc: SourceLocation | None
    ) -> None:
        self.add_op(ir.Assignment(targets=targets, source=source, source_location=loc))

    @typing.override
    def add_op(self, op: ir.Op) -> None:
        self.current_block_ops.append(op)

    # region performance overrides
    def visit_compiled_contract_reference(
        self, const: ir.CompiledContractReference
    ) -> ir.CompiledContractReference:
        return const

    def visit_compiled_logicsig_reference(
        self, const: ir.CompiledLogicSigReference
    ) -> ir.CompiledLogicSigReference:
        return const

    def visit_read_slot(self, read: ir.ReadSlot) -> ir.ReadSlot:
        return read

    def visit_write_slot(self, write: ir.WriteSlot) -> ir.WriteSlot:
        return write

    def visit_box_read(self, read: ir.BoxRead) -> ir.ValueProvider:
        return read

    def visit_bytes_encode(self, encode: ir.BytesEncode) -> ir.ValueProvider:
        return encode

    def visit_decode_bytes(self, decode: ir.DecodeBytes) -> ir.ValueProvider:
        return decode

    def visit_phi(self, phi: ir.Phi) -> ir.Phi | None:
        return phi

    def visit_phi_argument(self, arg: ir.PhiArgument) -> ir.PhiArgument:
        return arg

    def visit_intrinsic_op(self, intrinsic: ir.Intrinsic) -> ir.Intrinsic | None:
        return intrinsic

    def visit_inner_transaction_field(
        self, field: ir.InnerTransactionField
    ) -> ir.InnerTransactionField | ir.Intrinsic:
        return field

    def visit_invoke_subroutine(self, callsub: ir.InvokeSubroutine) -> ir.InvokeSubroutine:
        return callsub

    def visit_conditional_branch(self, branch: ir.ConditionalBranch) -> ir.ControlOp:
        return branch

    def visit_goto_nth(self, goto_nth: ir.GotoNth) -> ir.ControlOp:
        return goto_nth

    def visit_goto(self, goto: ir.Goto) -> ir.ControlOp:
        return goto

    def visit_switch(self, switch: ir.Switch) -> ir.ControlOp:
        return switch

    def visit_subroutine_return(self, retsub: ir.SubroutineReturn) -> ir.ControlOp:
        return retsub

    def visit_program_exit(self, exit_: ir.ProgramExit) -> ir.ControlOp:
        return exit_

    def visit_fail(self, fail: ir.Fail) -> ir.ControlOp:
        return fail

    def visit_value_tuple(self, tup: ir.ValueTuple) -> ir.ValueTuple:
        return tup

    # endregion


@attrs.define
class _VersionGatherer(IRTraverser):
    versions: dict[str, int] = attrs.field(factory=dict)

    @classmethod
    def gather(cls, sub: ir.Subroutine) -> dict[str, int]:
        visitor = cls()
        visitor.visit_all_blocks(sub.body)
        return visitor.versions

    def visit_register(self, reg: ir.Register) -> None:
        self.versions[reg.name] = max(self.versions.get(reg.name, 0), reg.version)
