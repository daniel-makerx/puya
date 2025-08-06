import functools
import inspect
import typing
from collections.abc import Sequence

from puya.errors import InternalError
from puya.ir import models
from puya.ir.visitor import IRTraverser


def get_definition(
    subroutine: models.Subroutine, register: models.Register, *, should_exist: bool = True
) -> models.Assignment | models.Phi | None:
    if register in subroutine.parameters:
        return None
    for block in subroutine.body:
        for phi in block.phis:
            if phi.register == register:
                return phi
        for op in block.ops:
            if isinstance(op, models.Assignment) and register in op.targets:
                return op
    if should_exist:
        raise InternalError(f"Register is not defined: {register}", subroutine.source_location)
    return None


class _HasOpError(Exception):
    pass


class HasOpsOfType(IRTraverser):
    @classmethod
    @functools.cache
    def _get_visitor(cls, types: tuple[type[models.IRVisitable], ...]) -> typing.Self:
        visitor = cls()
        type_names = {t.__name__: True for t in types}

        def raise_has_op_error(_value: models.IRVisitable) -> None:
            raise _HasOpError

        # replace visitation methods for supplied types
        # with an implementation that just raises
        for member_name in dir(visitor):
            if not member_name.startswith("visit_"):
                continue
            method = getattr(visitor, member_name)

            fullspec = inspect.getfullargspec(method)
            try:
                _self, ir_arg = fullspec.args
            except ValueError:
                continue
            annotation = fullspec.annotations[ir_arg].rsplit(".")[-1]
            if type_names.pop(annotation, None):
                setattr(visitor, member_name, raise_has_op_error)
        if type_names:
            raise InternalError(f"could not find visitor methods for: {','.join(type_names)}")
        return visitor

    @classmethod
    def check(
        cls, types: tuple[type[models.IRVisitable], ...], body: Sequence[models.BasicBlock]
    ) -> bool:
        visitor = cls._get_visitor(types)

        try:
            for block in body:
                for op in block.ops:
                    op.accept(visitor)
        except _HasOpError:
            return True
        return False


def has_high_level_ops(body: Sequence[models.BasicBlock]) -> bool:
    return HasOpsOfType.check(
        (
            models.BoxRead,
            models.BoxWrite,
            models.ArrayLength,
            models.ExtractValue,
            models.ReplaceValue,
            models.BytesEncode,
            models.DecodeBytes,
        ),
        body,
    )
