"""
CUDAM AST → Metal Shading Language.

Design rules:

* Never emit something that silently means something else. When a CUDA
  construct has no faithful Metal equivalent, raise
  :class:`CudaNotSupportedError` with the source line instead of guessing.
* CUDA built-in variables become kernel parameters with the same names
  (``uint3 threadIdx [[thread_position_in_threadgroup]]`` ...), so index
  arithmetic is emitted unchanged.
* ``using namespace metal`` brings in hundreds of names (``bias``, ``dot``,
  ``clamp``, ``ray``...). File-scope names of the CUDA source are therefore
  referenced as ``::name``, and library functions as ``metal::name`` when the
  source declares the same name.
* The translation also returns a description of every kernel's bindings,
  which the Swift generator uses to write the launch code.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple

from .. import __version__
from ..parser.ast_nodes import (
    ArraySubscript, BinaryOp, BreakStmt, Call, CaseStmt, Cast, CompoundStmt,
    Conditional, ContinueStmt, CUDAExpressionNode, CUDAKernel, CUDANode,
    CUDASharedMemory, CUDAStatement, CUDAType, DeclRef, DeclStmt, DoWhileStmt,
    ExprStmt, ForStmt, FunctionNode, IfStmt, InitList, Literal, MemberAccess,
    NullStmt, Paren, ReturnStmt, SizeOf, StructDecl, SwitchStmt,
    TranslationUnit, UnaryOp, VariableDecl, WhileStmt,
)
from ..utils.cuda_to_metal_type_mapping import (
    DIFFERENT_LAYOUT_TYPES, LOSSY_TYPES, is_vector_type, map_cuda_type_to_metal,
)
from ..utils.error_handler import CudaNotSupportedError, CudaTranslationError
from ..utils.logger import get_logger

logger = get_logger(__name__)

INDENT = "    "

# CUDA built-in variable → Metal kernel attribute.
BUILTIN_VARIABLES: Dict[str, Tuple[str, str]] = {
    "threadIdx": ("uint3", "thread_position_in_threadgroup"),
    "blockIdx": ("uint3", "threadgroup_position_in_grid"),
    "blockDim": ("uint3", "threads_per_threadgroup"),
    "gridDim": ("uint3", "threadgroups_per_grid"),
    "warpSize": ("uint", "threads_per_simdgroup"),
    # Not a CUDA name: position in the warp, needed by __shfl_up / __shfl_down.
    "cudam_lane": ("uint", "thread_index_in_simdgroup"),
}

# Identifiers that are keywords or type names in MSL but legal in CUDA.
METAL_RESERVED = {
    "kernel", "vertex", "fragment", "device", "constant", "threadgroup",
    "thread", "half", "uchar", "ushort", "uint", "ulong", "sampler", "texture",
    "access", "patch", "visible", "metal", "mesh", "object",
}

# Same name in Metal, possibly after stripping CUDA's "f" suffix.
MATH_FUNCTIONS = {
    "sqrt", "rsqrt", "exp", "exp2", "exp10", "log", "log2", "log10", "sin",
    "cos", "tan", "asin", "acos", "atan", "sinh", "cosh", "tanh", "asinh",
    "acosh", "atanh", "fabs", "floor", "ceil", "trunc", "round", "rint", "pow",
    "fmin", "fmax", "fmod", "atan2", "copysign", "fdim", "fma",
}
# Exist in CUDA, not in the Metal standard library.
MATH_WITHOUT_METAL_EQUIVALENT = {
    "cbrt", "expm1", "log1p", "erf", "erfc", "tgamma", "lgamma", "hypot",
}
FAST_MATH = {
    "__sinf": "fast::sin", "__cosf": "fast::cos", "__tanf": "fast::tan",
    "__expf": "fast::exp", "__exp10f": "fast::exp10", "__logf": "fast::log",
    "__log2f": "fast::log2", "__log10f": "fast::log10", "__powf": "fast::pow",
    "__fdividef": "fast::divide", "__saturatef": "saturate",
}
SIMPLE_RENAMES = {
    "min": "min", "max": "max", "abs": "abs", "isnan": "isnan",
    "isinf": "isinf", "isfinite": "isfinite", "__brev": "reverse_bits",
    "__clz": "clz",
}
ATOMIC_RMW = {
    "atomicAdd": "atomic_fetch_add_explicit",
    "atomicSub": "atomic_fetch_sub_explicit",
    "atomicExch": "atomic_exchange_explicit",
    "atomicMin": "atomic_fetch_min_explicit",
    "atomicMax": "atomic_fetch_max_explicit",
    "atomicAnd": "atomic_fetch_and_explicit",
    "atomicOr": "atomic_fetch_or_explicit",
    "atomicXor": "atomic_fetch_xor_explicit",
}
ATOMIC_FUNCTIONS = set(ATOMIC_RMW) | {"atomicCAS", "atomicInc", "atomicDec"}
ATOMIC_TYPES = {"int": "atomic_int", "unsigned int": "atomic_uint", "float": "atomic_float"}
COMPOUND_TO_ATOMIC = {
    "+=": "atomic_fetch_add_explicit", "-=": "atomic_fetch_sub_explicit",
    "&=": "atomic_fetch_and_explicit", "|=": "atomic_fetch_or_explicit",
    "^=": "atomic_fetch_xor_explicit",
}
SHUFFLES = {"__shfl", "__shfl_up", "__shfl_down", "__shfl_xor"}
SHUFFLES |= {f"{name}_sync" for name in SHUFFLES}
# CUDA gives a thread its own value back when the source lane is outside the
# warp; simd_shuffle_up/down leave that case undefined.
DIRECTIONAL_SHUFFLES = {
    "__shfl_up": ("up", "lane >= delta ? lane - delta : lane"),
    "__shfl_down": ("down", "lane + delta < width ? lane + delta : lane"),
}
RELAXED = "memory_order_relaxed"


# ----------------------------------------------------------------------------
# Results
# ----------------------------------------------------------------------------

@dataclass
class Binding:
    """One ``[[buffer(i)]]`` argument of a translated kernel.

    ``kind`` is ``"buffer"`` (CUDA pointer parameter), ``"value"`` (CUDA
    by-value parameter, set with ``setBytes``) or ``"symbol"`` (a
    ``__constant__`` variable, which CUDA fills with ``cudaMemcpyToSymbol``).
    """

    index: int
    name: str
    kind: str
    cuda_type: CUDAType
    metal_type: str


@dataclass
class ThreadgroupBinding:
    """``extern __shared__`` array → ``[[threadgroup(i)]]``; its size is set by the host."""

    index: int
    name: str
    metal_type: str


@dataclass
class KernelInfo:
    name: str
    bindings: List[Binding] = field(default_factory=list)
    threadgroup_bindings: List[ThreadgroupBinding] = field(default_factory=list)
    metal_source: str = ""


@dataclass
class TranslationResult:
    metal_source: str
    kernels: List[KernelInfo]
    warnings: List[str]


# ----------------------------------------------------------------------------
# Per-function state
# ----------------------------------------------------------------------------

@dataclass
class _FunctionContext:
    function: FunctionNode
    is_kernel: bool
    # variable name -> Metal address space of what it points to / lives in
    spaces: Dict[str, str] = field(default_factory=dict)
    # variable name -> Metal atomic type (atomic_int ...)
    atomics: Dict[str, str] = field(default_factory=dict)
    # atomic variables that are scalars (``__shared__ int count``), not arrays
    atomic_scalars: Set[str] = field(default_factory=set)
    builtins: Set[str] = field(default_factory=set)
    symbols: List[VariableDecl] = field(default_factory=list)
    # parameters and local variables
    locals: Set[str] = field(default_factory=set)


class KernelTranslator:
    """Translate a parsed CUDA :class:`TranslationUnit` to one Metal source file."""

    def __init__(self, metal_version: str = "3.0"):
        try:
            major, minor = (int(p) for p in metal_version.split(".")[:2])
        except ValueError as exc:
            raise ValueError(f"Invalid Metal version {metal_version!r}") from exc
        self.metal_version = (major, minor)
        self._reset()

    def _reset(self):
        self.warnings: List[str] = []
        self._helpers: Dict[str, str] = {}
        self._tu: Optional[TranslationUnit] = None
        self._device_functions: Dict[str, FunctionNode] = {}
        self._constants: Dict[str, VariableDecl] = {}
        self._structs: Set[str] = set()
        self._user_names: Set[str] = set()
        # device function name -> {param index: address space}
        self._param_spaces: Dict[str, Dict[int, str]] = {}
        # function name -> built-in variables and __constant__ symbols it
        # reads, directly or through the device functions it calls
        self._implicit: Dict[str, List[str]] = {}
        self._ctx: Optional[_FunctionContext] = None

    # ------------------------------------------------------------------ API

    def translate(self, tu: TranslationUnit) -> TranslationResult:
        self._reset()
        self._tu = tu
        for item in tu.unsupported:
            self._warn(f"skipped: {item}")

        functions = [d for d in tu.declarations if isinstance(d, FunctionNode)]
        self._device_functions = {f.name: f for f in functions if not f.is_kernel}
        self._constants = {
            d.name: d for d in tu.declarations
            if isinstance(d, VariableDecl) and d.is_constant
        }
        self._structs = {d.name for d in tu.declarations if isinstance(d, StructDecl)}
        self._user_names = _declared_names(tu)
        seen: Set[str] = set()
        for function in functions:
            if function.name in seen:
                self._unsupported(function, f"overloaded function '{function.name}'")
            seen.add(function.name)
        self._implicit = self._implicit_inputs(functions)

        # Kernels first: their call sites tell us the address space of the
        # pointer parameters of the device functions they call. Device
        # functions are then done callers-first (reverse source order).
        kernels = [self._translate_kernel(k) for k in functions if k.is_kernel]
        device_code: Dict[str, str] = {}
        for function in reversed([f for f in functions if not f.is_kernel]):
            device_code[function.name] = self._translate_device_function(function)

        parts = [
            f"// Generated by CUDAM {__version__} from "
            f"{_basename(tu.filename) or 'CUDA source'}.",
            "// Regenerate it instead of editing it by hand.",
            "#include <metal_stdlib>",
            "using namespace metal;",
        ]
        if self._helpers:
            parts += ["", "// ---- CUDA compatibility helpers ----"]
            parts += list(self._helpers.values())
        structs = self._used_structs(tu)
        if structs:
            parts += [""] + [self._translate_struct(s) for s in structs]
        initialized = [c for c in self._constants.values() if c.init is not None]
        if initialized:
            parts.append("")
            for constant in initialized:
                parts.append(f"constant {self._declarator(constant.var_type, constant.name)}"
                             f" = {self._expr(constant.init)};")
        for function in functions:
            parts.append("")
            if function.is_kernel:
                parts.append(next(k.metal_source for k in kernels if k.name == function.name))
            else:
                parts.append(device_code[function.name])

        if not kernels:
            self._warn("no __global__ kernel found")
        return TranslationResult("\n".join(parts) + "\n", kernels, list(self.warnings))

    def translate_kernel(self, kernel: CUDAKernel) -> str:
        """Translate one kernel on its own (no device functions or constants)."""
        result = self.translate(TranslationUnit(declarations=[kernel]))
        return result.kernels[0].metal_source

    # ------------------------------------------------------------ functions

    def _translate_kernel(self, kernel: CUDAKernel) -> KernelInfo:
        ctx = self._begin(kernel, is_kernel=True)
        info = KernelInfo(name=kernel.name)
        params: List[str] = []

        for index, param in enumerate(kernel.parameters):
            ptype = param.param_type
            name = _ident(param.name)
            if ptype.pointer_depth > 1:
                self._unsupported(param, f"pointer-to-pointer parameter '{param.name}'")
            self._check_type(ptype, param)
            if ptype.is_pointer:
                base = ctx.atomics.get(param.name) or self._metal_type(ptype.name)
                const = "const " if ptype.is_const and param.name not in ctx.atomics else ""
                params.append(f"device {const}{base}* {name} [[buffer({index})]]")
                ctx.spaces[param.name] = "device"
                info.bindings.append(Binding(index, name, "buffer", ptype, base.removeprefix("::")))
            else:
                metal = self._metal_type(ptype.name)
                params.append(f"constant {metal}& {name} [[buffer({index})]]")
                info.bindings.append(Binding(index, name, "value", ptype, metal.removeprefix("::")))

        next_index = len(kernel.parameters)
        for symbol in ctx.symbols:
            metal = self._metal_type(symbol.var_type.name)
            name = _ident(symbol.name)
            if symbol.var_type.is_array:
                params.append(f"constant {metal}* {name} [[buffer({next_index})]]")
            else:
                params.append(f"constant {metal}& {name} [[buffer({next_index})]]")
            ctx.spaces[symbol.name] = "constant"
            info.bindings.append(
                Binding(next_index, name, "symbol", symbol.var_type, metal.removeprefix("::")))
            next_index += 1

        shared = [n for n in kernel.traverse() if isinstance(n, CUDASharedMemory)]
        dynamic = [s for s in shared if s.is_dynamic]
        if len(dynamic) > 1:
            self._warn(
                f"{kernel.name}: several extern __shared__ arrays alias the same "
                f"memory in CUDA but get separate threadgroup buffers in Metal"
            )
        for index, decl in enumerate(dynamic):
            metal = ctx.atomics.get(decl.name) or self._metal_type(decl.var_type.name)
            name = _ident(decl.name)
            params.append(f"threadgroup {metal}* {name} [[threadgroup({index})]]")
            ctx.spaces[decl.name] = "threadgroup"
            info.threadgroup_bindings.append(ThreadgroupBinding(index, name, metal))

        for builtin in BUILTIN_VARIABLES:
            if builtin in ctx.builtins:
                metal_type, attribute = BUILTIN_VARIABLES[builtin]
                params.append(f"{metal_type} {builtin} [[{attribute}]]")

        body: List[str] = []
        for decl in shared:
            if decl.is_dynamic:
                continue
            ctx.spaces[decl.name] = "threadgroup"
            base = ctx.atomics.get(decl.name) or self._metal_type(decl.var_type.name)
            body.append(INDENT + "threadgroup " + self._declarator(decl.var_type, decl.name, base) + ";")
        if body:
            body.insert(0, INDENT + "// CUDA __shared__ memory")
            body.append("")
        body += self._block_lines(kernel.body, 1)

        signature = f"kernel void {kernel.name}(\n" + ",\n".join(INDENT + p for p in params) + ")"
        info.metal_source = signature + "\n{\n" + "\n".join(body) + "\n}"
        self._ctx = None
        return info

    def _translate_device_function(self, function: FunctionNode) -> str:
        ctx = self._begin(function, is_kernel=False)
        if any(isinstance(n, CUDASharedMemory) for n in function.traverse()):
            self._unsupported(function, "__shared__ declared in a device function")
        if ctx.atomics:
            self._unsupported(function, "atomics in a device function")

        spaces = self._param_spaces.get(function.name, {})
        params = []
        for index, param in enumerate(function.parameters):
            ptype = param.param_type
            self._check_type(ptype, param)
            if ptype.pointer_depth > 1:
                self._unsupported(param, f"pointer-to-pointer parameter '{param.name}'")
            if ptype.is_pointer:
                space = spaces.get(index, "device")
                ctx.spaces[param.name] = space
                const = "const " if ptype.is_const else ""
                params.append(f"{space} {const}{self._metal_type(ptype.name)}* {_ident(param.name)}")
            else:
                params.append(self._declarator(ptype, param.name))
        # Built-ins and __constant__ symbols are kernel arguments in Metal, so
        # device functions that read them receive them as extra parameters.
        for builtin in BUILTIN_VARIABLES:
            if builtin in ctx.builtins:
                params.append(f"{BUILTIN_VARIABLES[builtin][0]} {builtin}")
        for symbol in ctx.symbols:
            metal = self._metal_type(symbol.var_type.name)
            pointer = "*" if symbol.var_type.is_array else "&"
            params.append(f"constant {metal}{pointer} {_ident(symbol.name)}")
            ctx.spaces[symbol.name] = "constant"
        ret = self._declarator(function.return_type, "").strip()
        if function.return_type.is_pointer:
            self._unsupported(function, "device function returning a pointer")
        lines = self._block_lines(function.body, 1)
        self._ctx = None
        return f"inline {ret} {_ident(function.name)}({', '.join(params)})\n{{\n" + "\n".join(lines) + "\n}"

    def _begin(self, function: FunctionNode, is_kernel: bool) -> _FunctionContext:
        ctx = _FunctionContext(function=function, is_kernel=is_kernel)
        self._ctx = ctx
        ctx.locals = _local_names(function)
        implicit = self._implicit.get(function.name, [])
        ctx.builtins = {name for name in implicit if name in BUILTIN_VARIABLES}
        ctx.symbols = [self._constants[name] for name in implicit if name in self._constants]
        for node in function.traverse():
            if isinstance(node, Call) and node.callee in ATOMIC_FUNCTIONS and node.args:
                self._register_atomic(node, function)
        return ctx

    def _implicit_inputs(self, functions: List[FunctionNode]) -> Dict[str, List[str]]:
        """Built-ins and uninitialized ``__constant__`` symbols each function needs."""
        uses: Dict[str, Set[str]] = {}
        calls: Dict[str, Set[str]] = {}
        for function in functions:
            local_names = _local_names(function)
            direct = set()
            callees = set()
            for node in function.traverse():
                if isinstance(node, DeclRef) and node.name not in local_names:
                    constant = self._constants.get(node.name)
                    if node.name in BUILTIN_VARIABLES or (constant is not None and constant.init is None):
                        direct.add(node.name)
                elif isinstance(node, Call) and node.callee in self._device_functions:
                    callees.add(node.callee)
                elif isinstance(node, Call) and node.callee.removesuffix("_sync") in DIRECTIONAL_SHUFFLES:
                    direct |= {"cudam_lane", "warpSize"}
            uses[function.name] = direct
            calls[function.name] = callees
        changed = True
        while changed:  # propagate through the call graph until stable
            changed = False
            for name, callees in calls.items():
                for callee in callees:
                    missing = uses.get(callee, set()) - uses[name]
                    if missing:
                        uses[name] |= missing
                        changed = True
        order = list(BUILTIN_VARIABLES) + list(self._constants)
        return {name: [n for n in order if n in needed] for name, needed in uses.items()}

    def _register_atomic(self, call: Call, function: FunctionNode):
        if call.callee in ("atomicInc", "atomicDec"):
            self._unsupported(call, f"{call.callee} (wrap-around atomics have no Metal equivalent)")
        target = _root_name(call.args[0])
        decls = {p.name: p.param_type for p in function.parameters}
        for node in function.traverse():
            if isinstance(node, VariableDecl):
                decls[node.name] = node.var_type
        value_type = decls.get(target)
        if target is None or value_type is None:
            self._unsupported(call, f"{call.callee} on an address that is not a parameter or __shared__ array")
        is_param = target in {p.name for p in function.parameters}
        is_shared = any(isinstance(n, CUDASharedMemory) and n.name == target
                        for n in function.traverse())
        if not (is_param or is_shared):
            self._unsupported(call, f"{call.callee} on local variable '{target}'")
        atomic = ATOMIC_TYPES.get(value_type.name)
        if atomic is None:
            self._unsupported(call, f"{call.callee} on '{value_type.name}' (Metal atomics: int, uint, float)")
        if atomic == "atomic_float":
            if self.metal_version < (3, 0):
                self._unsupported(call, "float atomics need Metal 3.0 or newer")
            if is_shared:
                self._unsupported(call, "float atomics on threadgroup memory")
            if call.callee not in ("atomicAdd", "atomicExch"):
                self._unsupported(call, f"{call.callee} on float")
        self._ctx.atomics[target] = atomic
        if not value_type.is_pointer and not value_type.is_array:
            self._ctx.atomic_scalars.add(target)

    # ---------------------------------------------------------- statements

    def _block_lines(self, stmt: Optional[CUDAStatement], depth: int) -> List[str]:
        if stmt is None:
            return []
        if isinstance(stmt, CompoundStmt):
            lines: List[str] = []
            for child in stmt.statements:
                lines += self._statement(child, depth)
            return lines
        return self._statement(stmt, depth)

    def _statement(self, stmt: CUDAStatement, depth: int) -> List[str]:
        pad = INDENT * depth
        if isinstance(stmt, CompoundStmt):
            return [pad + "{"] + self._block_lines(stmt, depth + 1) + [pad + "}"]
        if isinstance(stmt, DeclStmt):
            return [pad + line for line in self._declarations(stmt)]
        if isinstance(stmt, ExprStmt):
            return [pad + self._expr(stmt.expr) + ";"]
        if isinstance(stmt, IfStmt):
            lines = [pad + f"if ({self._expr(stmt.condition)}) {{"]
            lines += self._block_lines(stmt.then_branch, depth + 1)
            else_branch = stmt.else_branch
            while isinstance(else_branch, IfStmt):  # keep "else if" chains flat
                lines.append(pad + f"}} else if ({self._expr(else_branch.condition)}) {{")
                lines += self._block_lines(else_branch.then_branch, depth + 1)
                else_branch = else_branch.else_branch
            if else_branch is not None:
                lines.append(pad + "} else {")
                lines += self._block_lines(else_branch, depth + 1)
            return lines + [pad + "}"]
        if isinstance(stmt, ForStmt):
            init = ""
            if isinstance(stmt.init, DeclStmt):
                # "int i = 0, j = n": the type is written once.
                decls = stmt.init.declarations
                init = self._declarations(DeclStmt(decls[:1]))[0].rstrip(";")
                for decl in decls[1:]:
                    init += ", " + _ident(decl.name)
                    if decl.init is not None:
                        init += " = " + self._expr(decl.init)
            elif isinstance(stmt.init, ExprStmt):
                init = self._expr(stmt.init.expr)
            cond = self._expr(stmt.condition) if stmt.condition else ""
            inc = self._expr(stmt.increment) if stmt.increment else ""
            lines = [pad + f"for ({init}; {cond}; {inc}) {{"]
            return lines + self._block_lines(stmt.body, depth + 1) + [pad + "}"]
        if isinstance(stmt, WhileStmt):
            lines = [pad + f"while ({self._expr(stmt.condition)}) {{"]
            return lines + self._block_lines(stmt.body, depth + 1) + [pad + "}"]
        if isinstance(stmt, DoWhileStmt):
            lines = [pad + "do {"] + self._block_lines(stmt.body, depth + 1)
            return lines + [pad + f"}} while ({self._expr(stmt.condition)});"]
        if isinstance(stmt, SwitchStmt):
            lines = [pad + f"switch ({self._expr(stmt.condition)}) {{"]
            return lines + self._block_lines(stmt.body, depth + 1) + [pad + "}"]
        if isinstance(stmt, CaseStmt):
            label = "default:" if stmt.value is None else f"case {self._expr(stmt.value)}:"
            return [INDENT * (depth - 1) + label] + self._statement(stmt.body, depth)
        if isinstance(stmt, ReturnStmt):
            return [pad + (f"return {self._expr(stmt.value)};" if stmt.value else "return;")]
        if isinstance(stmt, BreakStmt):
            return [pad + "break;"]
        if isinstance(stmt, ContinueStmt):
            return [pad + "continue;"]
        if isinstance(stmt, NullStmt):
            return [pad + ";"]
        self._unsupported(stmt, f"statement {type(stmt).__name__}")

    def _declarations(self, stmt: DeclStmt) -> List[str]:
        ctx = self._ctx
        out = []
        for decl in stmt.declarations:
            if isinstance(decl, CUDASharedMemory):
                continue  # hoisted to the top of the kernel
            if decl.is_constant:
                self._unsupported(decl, "__constant__ declared inside a function")
            self._check_type(decl.var_type, decl)
            space = None
            if decl.var_type.is_pointer:
                space = self._address_space(decl.init) if decl.init is not None else None
                if space is None:
                    space = "device"
                    self._warn(f"line {decl.location.line}: assuming pointer '{decl.name}' "
                               f"points to device memory")
                ctx.spaces[decl.name] = space
            elif decl.var_type.is_array:
                ctx.spaces[decl.name] = "thread"
            text = self._declarator(decl.var_type, decl.name, space=space)
            if decl.var_type.is_const and not decl.var_type.is_pointer:
                text = "const " + text
            if decl.init is not None:
                text += " = " + self._expr(decl.init)
            out.append(text + ";")
        return out

    # --------------------------------------------------------- expressions

    def _expr(self, expr: Optional[CUDAExpressionNode]) -> str:
        if expr is None:
            return ""
        if isinstance(expr, Literal):
            if expr.text.startswith('"'):
                self._unsupported(expr, "string literal")
            return expr.text
        if isinstance(expr, DeclRef):
            if self._is_atomic_lvalue(expr):
                return f"atomic_load_explicit(&{_ident(expr.name)}, {RELAXED})"
            return self._reference(expr.name)
        if isinstance(expr, Paren):
            return f"({self._expr(expr.inner)})"
        if isinstance(expr, BinaryOp):
            return self._binary(expr)
        if isinstance(expr, UnaryOp):
            return self._unary(expr)
        if isinstance(expr, ArraySubscript):
            text = f"{self._expr(expr.base)}[{self._expr(expr.index)}]"
            if self._is_atomic_lvalue(expr):
                return f"atomic_load_explicit(&{text}, {RELAXED})"
            return text
        if isinstance(expr, MemberAccess):
            return f"{self._expr(expr.base)}{'->' if expr.arrow else '.'}{expr.member}"
        if isinstance(expr, Call):
            return self._call(expr)
        if isinstance(expr, Cast):
            target = expr.target
            if target.is_pointer:
                space = self._address_space(expr.operand) or "device"
                const = "const " if target.is_const else ""
                type_text = f"{space} {const}{self._metal_type(target.name)}{'*' * target.pointer_depth}"
            else:
                type_text = self._metal_type(target.name)
            return f"({type_text})({self._expr(expr.operand)})"
        if isinstance(expr, Conditional):
            return (f"{self._expr(expr.condition)} ? {self._expr(expr.if_true)}"
                    f" : {self._expr(expr.if_false)}")
        if isinstance(expr, InitList):
            return "{" + ", ".join(self._expr(i) for i in expr.items) + "}"
        if isinstance(expr, SizeOf):
            if expr.target is not None:
                if expr.target.name in DIFFERENT_LAYOUT_TYPES:
                    self._warn(f"line {expr.location.line}: sizeof({expr.target.name}) differs "
                               f"between CUDA and Metal (Metal pads 3-component vectors)")
                return f"sizeof({self._metal_type(expr.target.name)}{'*' * expr.target.pointer_depth})"
            return f"sizeof({self._expr(expr.operand)})"
        self._unsupported(expr, f"expression {type(expr).__name__}")

    def _binary(self, expr: BinaryOp) -> str:
        if self._is_atomic_lvalue(expr.lhs):
            target = self._address_of(expr.lhs)
            value = self._expr(expr.rhs)
            if expr.op == "=":
                return f"atomic_store_explicit({target}, {value}, {RELAXED})"
            if expr.op in COMPOUND_TO_ATOMIC:
                return f"{COMPOUND_TO_ATOMIC[expr.op]}({target}, {value}, {RELAXED})"
            self._unsupported(expr, f"'{expr.op}' on an atomic variable")
        return f"{self._expr(expr.lhs)} {expr.op} {self._expr(expr.rhs)}"

    def _unary(self, expr: UnaryOp) -> str:
        if expr.op in ("++", "--") and self._is_atomic_lvalue(expr.operand):
            func = "atomic_fetch_add_explicit" if expr.op == "++" else "atomic_fetch_sub_explicit"
            return f"{func}({self._address_of(expr.operand)}, 1, {RELAXED})"
        if expr.op == "&":
            return self._address_of(expr.operand)
        if expr.op == "*" and self._is_atomic_lvalue(expr):
            return f"atomic_load_explicit({self._expr(expr.operand)}, {RELAXED})"
        operand = self._expr(expr.operand)
        if expr.postfix:
            return operand + expr.op
        if operand.startswith(expr.op[-1]):
            return f"{expr.op} {operand}"  # avoid "- -x" becoming "--x"
        return expr.op + operand

    def _address_of(self, expr: CUDAExpressionNode) -> str:
        """``&expr`` without turning an atomic element into a load."""
        if isinstance(expr, ArraySubscript):
            return f"&{self._expr(expr.base)}[{self._expr(expr.index)}]"
        if isinstance(expr, DeclRef):
            return f"&{self._reference(expr.name)}"
        if isinstance(expr, UnaryOp) and expr.op == "*":
            return self._expr(expr.operand)
        text = self._expr(expr)
        return f"&{text}" if text.isidentifier() else f"&({text})"

    def _is_atomic_lvalue(self, expr: CUDAExpressionNode) -> bool:
        if self._ctx is None or not self._ctx.atomics:
            return False
        if isinstance(expr, DeclRef):
            return expr.name in self._ctx.atomic_scalars
        if isinstance(expr, ArraySubscript) or (isinstance(expr, UnaryOp) and expr.op == "*"):
            return _root_name(expr) in self._ctx.atomics
        return False

    # ---------------------------------------------------------------- calls

    def _call(self, call: Call) -> str:
        name = call.callee
        args = call.args

        def a(i: int) -> str:
            return self._expr(args[i])

        if name in self._device_functions:
            self._record_param_spaces(call)
            values = [self._expr(x) for x in args]
            values += [_ident(n) for n in self._implicit.get(name, [])]
            return f"::{_ident(name)}({', '.join(values)})"
        if name in ATOMIC_RMW:
            return f"{ATOMIC_RMW[name]}({self._address_operand(args[0])}, {a(1)}, {RELAXED})"
        if name == "atomicCAS":
            space = self._address_space(args[0]) or "device"
            atomic = self._ctx.atomics[_root_name(args[0])]
            value = {"atomic_int": "int", "atomic_uint": "uint"}[atomic]
            self._add_cas_helper(space, atomic, value)
            return f"cudam_atomicCAS({self._address_operand(args[0])}, {a(1)}, {a(2)})"
        if name == "__syncthreads":
            # CUDA orders both shared and global memory accesses of the block.
            return "threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup)"
        if name == "__syncwarp":
            return "simdgroup_barrier(mem_flags::mem_threadgroup)"
        if name in ("__threadfence", "__threadfence_block"):
            if self.metal_version < (3, 2):
                self._unsupported(call, f"{name} needs Metal 3.2 (atomic_thread_fence); "
                                        f"use --metal-version 3.2")
            if name == "__threadfence":
                return ("atomic_thread_fence(mem_flags::mem_device, "
                        "memory_order_seq_cst, thread_scope_device)")
            return ("atomic_thread_fence(mem_flags::mem_threadgroup, "
                    "memory_order_seq_cst, thread_scope_threadgroup)")
        if name in SHUFFLES:
            values = args[1:] if name.endswith("_sync") else args
            if len(values) > 2 and not _is_literal(values[2], "32"):
                self._unsupported(call, f"{name} with a width other than 32")
            base = name.removesuffix("_sync")
            value, index = self._expr(values[0]), self._expr(values[1])
            if base in DIRECTIONAL_SHUFFLES:
                direction, source = DIRECTIONAL_SHUFFLES[base]
                self._helpers[f"shfl_{direction}"] = (
                    "template <typename T>\n"
                    f"inline T cudam_shfl_{direction}(T value, uint delta, uint lane, uint width)\n{{\n"
                    "    // Like CUDA, a thread whose source is outside the warp keeps its own value.\n"
                    f"    return simd_shuffle(value, ushort({source}));\n}}"
                )
                return f"cudam_shfl_{direction}({value}, uint({index}), cudam_lane, warpSize)"
            if base == "__shfl_xor":
                return f"simd_shuffle_xor({value}, ushort({index}))"
            return f"simd_shuffle({value}, ushort(({index}) & 31))"  # CUDA wraps the lane
        if name in ("__ballot_sync", "__ballot"):
            pred = self._expr(args[-1])
            return f"uint(static_cast<simd_vote::vote_t>(simd_ballot(bool({pred}))))"
        if name in ("__all_sync", "__all"):
            return f"int(simd_all(bool({self._expr(args[-1])})))"
        if name in ("__any_sync", "__any"):
            return f"int(simd_any(bool({self._expr(args[-1])})))"
        if name == "__activemask":
            return "uint(static_cast<simd_vote::vote_t>(simd_active_threads_mask()))"
        if name in FAST_MATH:
            return f"{self._library(FAST_MATH[name])}({', '.join(self._expr(x) for x in args)})"
        if name in SIMPLE_RENAMES:
            return f"{self._library(SIMPLE_RENAMES[name])}({', '.join(self._expr(x) for x in args)})"
        if name in ("__popc", "__popcll"):
            return f"int({self._library('popcount')}({a(0)}))"
        if name == "__ffs":
            self._helpers["ffs"] = (
                "inline int cudam_ffs(int x)\n{\n"
                "    // CUDA __ffs: 1-based index of the lowest set bit, 0 if none.\n"
                "    return x == 0 ? 0 : int(metal::ctz(x)) + 1;\n}"
            )
            return f"cudam_ffs({a(0)})"
        if name in ("__mul24", "__umul24"):
            return f"({a(0)} * {a(1)})"
        if name == "__float2int_rn":
            return f"int({self._library('rint')}({a(0)}))"
        if name == "__float2int_rz":
            return f"int({a(0)})"
        if name == "__int2float_rn":
            return f"float({a(0)})"
        if name == "__ldg":
            return f"*({a(0)})"
        if name == "sincosf":
            if not all(isinstance(x, UnaryOp) and x.op == "&" for x in args[1:]):
                self._unsupported(call, "sincosf with pointer arguments that are not &variable")
            return f"({self._expr(args[1].operand)} = {self._library('sincos')}({a(0)}, {self._expr(args[2].operand)}))"
        if name == "printf":
            self._warn(f"line {call.location.line}: printf removed (not available in Metal shaders)")
            return "(void)0 /* printf removed */"
        if name.startswith("make_"):
            vector = name[len("make_"):]
            if is_vector_type(vector):
                return f"{map_cuda_type_to_metal(vector)}({', '.join(self._expr(x) for x in args)})"
        base = name[:-1] if name.endswith("f") and name[:-1] in MATH_FUNCTIONS else name
        if base in MATH_FUNCTIONS:
            return f"{self._library(base)}({', '.join(self._expr(x) for x in args)})"
        stripped = name[:-1] if name.endswith("f") else name
        if stripped in MATH_WITHOUT_METAL_EQUIVALENT or name in MATH_WITHOUT_METAL_EQUIVALENT:
            self._unsupported(call, f"{name}: no equivalent in the Metal standard library")
        if any(isinstance(d, StructDecl) and d.name == name for d in self._tu.declarations):
            return f"::{name}{{{', '.join(self._expr(x) for x in args)}}}"
        self._unsupported(call, f"call to '{name}', which has no Metal translation")

    def _address_operand(self, expr: CUDAExpressionNode) -> str:
        if isinstance(expr, UnaryOp) and expr.op == "&":
            return self._address_of(expr.operand)
        return self._expr(expr)

    def _add_cas_helper(self, space: str, atomic: str, value: str):
        key = f"cas_{space}_{atomic}"
        self._helpers[key] = (
            f"inline {value} cudam_atomicCAS({space} {atomic}* address, {value} compare, {value} value)\n"
            "{\n"
            "    // CUDA atomicCAS is a strong compare-and-swap that returns the old value.\n"
            "    // The weak Metal version may fail spuriously, so retry until the value\n"
            "    // really differs from `compare`.\n"
            f"    {value} expected = compare;\n"
            "    while (!atomic_compare_exchange_weak_explicit(address, &expected, value,\n"
            f"                                                   {RELAXED}, {RELAXED})) {{\n"
            "        if (expected != compare) {\n"
            "            break;\n"
            "        }\n"
            "    }\n"
            "    return expected;\n"
            "}"
        )

    def _record_param_spaces(self, call: Call):
        callee = self._device_functions[call.callee]
        spaces = self._param_spaces.setdefault(call.callee, {})
        for index, (param, arg) in enumerate(zip(callee.parameters, call.args)):
            if not param.param_type.is_pointer:
                continue
            space = self._address_space(arg) or "device"
            previous = spaces.get(index)
            if previous and previous != space:
                self._unsupported(
                    call, f"'{call.callee}' is called with {previous} and {space} pointers "
                          f"for parameter '{param.name}'; Metal needs one address space"
                )
            spaces[index] = space

    # -------------------------------------------------------------- helpers

    def _address_space(self, expr: Optional[CUDAExpressionNode]) -> Optional[str]:
        """Address space of the memory a pointer-valued expression points to."""
        if expr is None:
            return None
        if isinstance(expr, DeclRef):
            return self._ctx.spaces.get(expr.name, "thread") if self._ctx else None
        if isinstance(expr, (Paren,)):
            return self._address_space(expr.inner)
        if isinstance(expr, Cast):
            return self._address_space(expr.operand)
        if isinstance(expr, UnaryOp) and expr.op == "&":
            root = _root_name(expr.operand)
            return self._ctx.spaces.get(root, "thread") if (self._ctx and root) else "thread"
        if isinstance(expr, BinaryOp) and expr.op in ("+", "-"):
            return self._address_space(expr.lhs) or self._address_space(expr.rhs)
        if isinstance(expr, Conditional):
            return self._address_space(expr.if_true)
        if isinstance(expr, ArraySubscript):
            return self._address_space(expr.base)
        if isinstance(expr, MemberAccess):
            return "device"
        return None

    def _declarator(self, ctype: CUDAType, name: str, base: Optional[str] = None,
                    space: Optional[str] = None) -> str:
        base = base or self._metal_type(ctype.name)
        text = base
        if ctype.is_pointer:
            const = "const " if ctype.is_const else ""
            text = f"{space + ' ' if space else ''}{const}{base}{'*' * ctype.pointer_depth}"
        if name:
            text += " " + _ident(name)
        for size in ctype.array_sizes:
            text += f"[{'' if size is None else size}]"
        return text

    def _metal_type(self, name: str) -> str:
        return f"::{name}" if name in self._structs else map_cuda_type_to_metal(name)

    def _reference(self, name: str) -> str:
        """A variable, qualified when it lives at file scope."""
        constant = self._constants.get(name)
        is_local = self._ctx is not None and name in self._ctx.locals
        if constant is not None and constant.init is not None and not is_local:
            return f"::{_ident(name)}"
        return _ident(name)

    def _library(self, name: str) -> str:
        """A Metal library function, qualified if the CUDA source reuses its name."""
        return f"metal::{name}" if name.split("::")[0] in self._user_names else name

    def _check_type(self, ctype: CUDAType, node: CUDANode):
        if ctype.name in LOSSY_TYPES:
            self._warn(f"line {node.location.line}: {ctype.name} becomes float "
                       f"(Metal has no double precision); host buffers must hold floats")
        if ctype.is_pointer and ctype.name in DIFFERENT_LAYOUT_TYPES:
            self._warn(f"line {node.location.line}: {ctype.name} buffers are 16-byte aligned "
                       f"per element in Metal; repack the host data")

    def _used_structs(self, tu: TranslationUnit) -> List[StructDecl]:
        structs = {d.name: d for d in tu.declarations if isinstance(d, StructDecl)}
        used: Set[str] = set()

        def visit(type_name: str):
            if type_name in structs and type_name not in used:
                used.add(type_name)
                for f in structs[type_name].fields:
                    visit(f.field_type.name)

        for decl in tu.declarations:
            if isinstance(decl, (FunctionNode, VariableDecl)):
                for node in decl.traverse():
                    for ctype in _types_of(node):
                        visit(ctype.name)
        return [s for s in structs.values() if s.name in used]

    def _translate_struct(self, struct: StructDecl) -> str:
        lines = [f"struct {struct.name}", "{"]
        for f in struct.fields:
            if f.field_type.is_pointer:
                self._warn(f"line {f.location.line}: pointer field '{struct.name}.{f.name}' "
                           f"assumed to point to device memory")
            lines.append(INDENT + self._declarator(f.field_type, f.name, space="device") + ";")
        return "\n".join(lines + ["};"])

    def _warn(self, message: str):
        if message not in self.warnings:
            self.warnings.append(message)
            logger.warning(message)

    def _unsupported(self, node: CUDANode, what: str):
        line = getattr(getattr(node, "location", None), "line", 0)
        where = f"line {line}: " if line else ""
        raise CudaNotSupportedError(f"{where}{what}", cuda_feature=what)


# ----------------------------------------------------------------------------

def _local_names(function: FunctionNode) -> Set[str]:
    names = {p.name for p in function.parameters}
    return names | {n.name for n in function.traverse() if isinstance(n, VariableDecl)}


def _declared_names(tu: TranslationUnit) -> Set[str]:
    names: Set[str] = set()
    for decl in tu.declarations:
        names.add(decl.name)
        if isinstance(decl, FunctionNode):
            names |= _local_names(decl)
    return names


def _ident(name: str) -> str:
    return f"{name}_" if name in METAL_RESERVED else name


def _basename(path: str) -> str:
    return path.replace("\\", "/").rsplit("/", 1)[-1]


def _root_name(expr: CUDAExpressionNode) -> Optional[str]:
    """Variable at the root of an lvalue / pointer expression (``&a[i+1]`` → ``a``)."""
    while True:
        if isinstance(expr, DeclRef):
            return expr.name
        if isinstance(expr, (ArraySubscript,)):
            expr = expr.base
        elif isinstance(expr, UnaryOp) and expr.op in ("&", "*"):
            expr = expr.operand
        elif isinstance(expr, Paren):
            expr = expr.inner
        elif isinstance(expr, Cast):
            expr = expr.operand
        elif isinstance(expr, BinaryOp) and expr.op in ("+", "-"):
            expr = expr.lhs
        else:
            return None


def _is_literal(expr: CUDAExpressionNode, text: str) -> bool:
    return isinstance(expr, Literal) and expr.text == text


def _types_of(node: CUDANode) -> List[CUDAType]:
    if isinstance(node, VariableDecl):
        return [node.var_type]
    if isinstance(node, FunctionNode):
        return [node.return_type] + [p.param_type for p in node.parameters]
    if isinstance(node, Cast):
        return [node.target]
    if isinstance(node, SizeOf) and node.target is not None:
        return [node.target]
    return []


__all__ = [
    "Binding", "KernelInfo", "KernelTranslator", "ThreadgroupBinding",
    "TranslationResult", "CudaTranslationError", "CudaNotSupportedError",
]
