"""
AST for the subset of CUDA that CUDAM translates.

The parser (``clang_parser.py``) builds these nodes from libclang cursors, and
the kernel translator walks them to emit Metal Shading Language. Nodes are
plain dataclasses so tests can also build them by hand.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Iterator, List, Optional


class CUDAQualifier(Enum):
    GLOBAL = "__global__"
    DEVICE = "__device__"
    HOST = "__host__"
    SHARED = "__shared__"
    CONSTANT = "__constant__"
    EXTERN = "extern"


@dataclass
class SourceLocation:
    line: int = 0
    column: int = 0
    file: str = ""

    def __str__(self) -> str:
        where = f"{self.file}:" if self.file else ""
        return f"{where}{self.line}:{self.column}"


@dataclass
class CUDAType:
    """A C type reduced to what the translator needs.

    ``name`` is the canonical base type ("float", "unsigned int", "float4",
    a struct name...). ``pointer_depth`` counts ``*``; ``is_const`` is the
    const-ness of the pointee (or of the value for non-pointers);
    ``array_sizes`` holds the dimensions of a C array, ``None`` for ``[]``.
    """

    name: str
    pointer_depth: int = 0
    is_const: bool = False
    array_sizes: List[Optional[int]] = field(default_factory=list)

    @property
    def is_pointer(self) -> bool:
        return self.pointer_depth > 0

    @property
    def is_array(self) -> bool:
        return bool(self.array_sizes)

    def __str__(self) -> str:
        text = ("const " if self.is_const else "") + self.name + "*" * self.pointer_depth
        for size in self.array_sizes:
            text += f"[{'' if size is None else size}]"
        return text


@dataclass
class CUDANode:
    location: SourceLocation = field(default_factory=SourceLocation, kw_only=True,
                                     repr=False, compare=False)

    def children(self) -> List["CUDANode"]:
        return []

    def traverse(self) -> Iterator["CUDANode"]:
        """Yield this node and every node below it, depth first."""
        yield self
        for child in self.children():
            if child is not None:
                yield from child.traverse()


# --------------------------------------------------------------------------
# Expressions
# --------------------------------------------------------------------------

@dataclass
class CUDAExpressionNode(CUDANode):
    """Base class of expressions. ``type`` is the clang type spelling."""

    type: str = field(default="", kw_only=True, repr=False, compare=False)


@dataclass
class Literal(CUDAExpressionNode):
    """Integer, floating point, boolean or character literal, kept verbatim."""

    text: str


@dataclass
class DeclRef(CUDAExpressionNode):
    name: str


@dataclass
class BinaryOp(CUDAExpressionNode):
    """Binary operator, including assignment and compound assignment."""

    op: str
    lhs: CUDAExpressionNode
    rhs: CUDAExpressionNode

    def children(self):
        return [self.lhs, self.rhs]


@dataclass
class UnaryOp(CUDAExpressionNode):
    op: str
    operand: CUDAExpressionNode
    postfix: bool = False

    def children(self):
        return [self.operand]


@dataclass
class Call(CUDAExpressionNode):
    callee: str
    args: List[CUDAExpressionNode] = field(default_factory=list)

    def children(self):
        return list(self.args)


@dataclass
class ArraySubscript(CUDAExpressionNode):
    base: CUDAExpressionNode
    index: CUDAExpressionNode

    def children(self):
        return [self.base, self.index]


@dataclass
class MemberAccess(CUDAExpressionNode):
    base: CUDAExpressionNode
    member: str
    arrow: bool = False

    def children(self):
        return [self.base]


@dataclass
class Paren(CUDAExpressionNode):
    inner: CUDAExpressionNode

    def children(self):
        return [self.inner]


@dataclass
class Cast(CUDAExpressionNode):
    target: CUDAType
    operand: CUDAExpressionNode

    def children(self):
        return [self.operand]


@dataclass
class Conditional(CUDAExpressionNode):
    condition: CUDAExpressionNode
    if_true: CUDAExpressionNode
    if_false: CUDAExpressionNode

    def children(self):
        return [self.condition, self.if_true, self.if_false]


@dataclass
class InitList(CUDAExpressionNode):
    items: List[CUDAExpressionNode] = field(default_factory=list)

    def children(self):
        return list(self.items)


@dataclass
class SizeOf(CUDAExpressionNode):
    """``sizeof(type)`` or ``sizeof expr``; ``target`` is set for the type form."""

    target: Optional[CUDAType] = None
    operand: Optional[CUDAExpressionNode] = None

    def children(self):
        return [self.operand] if self.operand else []


# --------------------------------------------------------------------------
# Declarations
# --------------------------------------------------------------------------

@dataclass
class VariableDecl(CUDANode):
    name: str
    var_type: CUDAType
    init: Optional[CUDAExpressionNode] = None
    qualifiers: List[CUDAQualifier] = field(default_factory=list)

    @property
    def is_shared(self) -> bool:
        return CUDAQualifier.SHARED in self.qualifiers

    @property
    def is_constant(self) -> bool:
        return CUDAQualifier.CONSTANT in self.qualifiers

    def children(self):
        return [self.init] if self.init else []


@dataclass
class CUDASharedMemory(VariableDecl):
    """A ``__shared__`` variable. ``extern __shared__ T x[]`` is dynamic."""

    @property
    def is_dynamic(self) -> bool:
        return CUDAQualifier.EXTERN in self.qualifiers or (
            self.var_type.is_array and self.var_type.array_sizes[0] is None
        )


@dataclass
class CUDAParameter(CUDANode):
    name: str
    param_type: CUDAType

    @property
    def is_pointer(self) -> bool:
        return self.param_type.is_pointer


@dataclass
class FieldDecl(CUDANode):
    name: str
    field_type: CUDAType


@dataclass
class StructDecl(CUDANode):
    name: str
    fields: List[FieldDecl] = field(default_factory=list)


# --------------------------------------------------------------------------
# Statements
# --------------------------------------------------------------------------

@dataclass
class CUDAStatement(CUDANode):
    pass


@dataclass
class CompoundStmt(CUDAStatement):
    statements: List[CUDAStatement] = field(default_factory=list)

    def children(self):
        return list(self.statements)


@dataclass
class DeclStmt(CUDAStatement):
    declarations: List[VariableDecl] = field(default_factory=list)

    def children(self):
        return list(self.declarations)


@dataclass
class ExprStmt(CUDAStatement):
    expr: CUDAExpressionNode

    def children(self):
        return [self.expr]


@dataclass
class IfStmt(CUDAStatement):
    condition: CUDAExpressionNode
    then_branch: CUDAStatement
    else_branch: Optional[CUDAStatement] = None

    def children(self):
        return [self.condition, self.then_branch, self.else_branch]


@dataclass
class ForStmt(CUDAStatement):
    init: Optional[CUDAStatement]
    condition: Optional[CUDAExpressionNode]
    increment: Optional[CUDAExpressionNode]
    body: CUDAStatement

    def children(self):
        return [self.init, self.condition, self.increment, self.body]


@dataclass
class WhileStmt(CUDAStatement):
    condition: CUDAExpressionNode
    body: CUDAStatement

    def children(self):
        return [self.condition, self.body]


@dataclass
class DoWhileStmt(CUDAStatement):
    body: CUDAStatement
    condition: CUDAExpressionNode

    def children(self):
        return [self.body, self.condition]


@dataclass
class SwitchStmt(CUDAStatement):
    condition: CUDAExpressionNode
    body: CUDAStatement

    def children(self):
        return [self.condition, self.body]


@dataclass
class CaseStmt(CUDAStatement):
    """``case value: body``; ``value`` is ``None`` for ``default:``."""

    value: Optional[CUDAExpressionNode]
    body: CUDAStatement

    def children(self):
        return [self.value, self.body]


@dataclass
class ReturnStmt(CUDAStatement):
    value: Optional[CUDAExpressionNode] = None

    def children(self):
        return [self.value] if self.value else []


@dataclass
class BreakStmt(CUDAStatement):
    pass


@dataclass
class ContinueStmt(CUDAStatement):
    pass


@dataclass
class NullStmt(CUDAStatement):
    pass


# --------------------------------------------------------------------------
# Functions and translation unit
# --------------------------------------------------------------------------

@dataclass
class FunctionNode(CUDANode):
    name: str
    return_type: CUDAType
    parameters: List[CUDAParameter] = field(default_factory=list)
    body: Optional[CompoundStmt] = None
    qualifiers: List[CUDAQualifier] = field(default_factory=list)

    @property
    def is_kernel(self) -> bool:
        return CUDAQualifier.GLOBAL in self.qualifiers

    @property
    def is_device(self) -> bool:
        return CUDAQualifier.DEVICE in self.qualifiers

    def children(self):
        return list(self.parameters) + ([self.body] if self.body else [])


@dataclass
class CUDAKernel(FunctionNode):
    """A ``__global__`` function."""


@dataclass
class TranslationUnit(CUDANode):
    filename: str = ""
    declarations: List[CUDANode] = field(default_factory=list)
    unsupported: List[str] = field(default_factory=list)

    def children(self):
        return list(self.declarations)

    @property
    def kernels(self) -> List[CUDAKernel]:
        return [d for d in self.declarations if isinstance(d, CUDAKernel)]

    def find_kernel(self, name: str) -> Optional[CUDAKernel]:
        return next((k for k in self.kernels if k.name == name), None)
