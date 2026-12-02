"""
CUDA source → CUDAM AST, using libclang.

The source is parsed in CUDA device-only mode, without a CUDA toolkit:
``#include <...>`` lines are blanked out and ``cuda_prelude.py`` supplies the
declarations the device code needs. Only ``__global__`` and ``__device__``
functions, ``__constant__`` variables and plain structs are converted; host
code is skipped, and so are its parse errors.
"""

from __future__ import annotations

import ctypes
import os
import re
from typing import Dict, List, Optional, Tuple

from ..utils.error_handler import CudaParseError
from ..utils.logger import get_logger
from .ast_nodes import (
    ArraySubscript, BinaryOp, BreakStmt, Call, CaseStmt, Cast, CompoundStmt,
    Conditional, ContinueStmt, CUDAExpressionNode, CUDAKernel, CUDAParameter,
    CUDAQualifier, CUDASharedMemory, CUDAStatement, CUDAType, DeclRef,
    DeclStmt, DoWhileStmt, ExprStmt, FieldDecl, ForStmt, FunctionNode, IfStmt,
    InitList, Literal, MemberAccess, NullStmt, Paren, ReturnStmt, SizeOf,
    SourceLocation, StructDecl, SwitchStmt, TranslationUnit, UnaryOp,
    VariableDecl, WhileStmt,
)
from .cuda_prelude import CUDA_PRELUDE, PRELUDE_FILENAME

logger = get_logger(__name__)

try:
    from clang import cindex as ci
except ImportError:  # pragma: no cover - reported when a parser is created
    ci = None

_SYSTEM_INCLUDE = re.compile(r"^\s*#\s*include\s*<[^>]*>.*$", re.MULTILINE)
_LITERAL_TOKEN = re.compile(r"^([0-9.]|'|\"|u8|L'|true$|false$)")

_UNARY_OPS = {
    1: ("++", True), 2: ("--", True), 3: ("++", False), 4: ("--", False),
    5: ("&", False), 6: ("*", False), 7: ("+", False), 8: ("-", False),
    9: ("~", False), 10: ("!", False),
}


class _Libclang:
    """libclang entry points that the Python bindings (v18) do not wrap."""

    def __init__(self):
        lib = ci.conf.lib
        lib.clang_getCursorBinaryOperatorKind.argtypes = [ci.Cursor]
        lib.clang_getCursorBinaryOperatorKind.restype = ctypes.c_int
        lib.clang_getBinaryOperatorKindSpelling.argtypes = [ctypes.c_int]
        lib.clang_getBinaryOperatorKindSpelling.restype = ci._CXString
        lib.clang_getCursorUnaryOperatorKind.argtypes = [ci.Cursor]
        lib.clang_getCursorUnaryOperatorKind.restype = ctypes.c_int
        lib.clang_Cursor_Evaluate.argtypes = [ci.Cursor]
        lib.clang_Cursor_Evaluate.restype = ctypes.c_void_p
        lib.clang_EvalResult_getKind.argtypes = [ctypes.c_void_p]
        lib.clang_EvalResult_getKind.restype = ctypes.c_int
        lib.clang_EvalResult_isUnsignedInt.argtypes = [ctypes.c_void_p]
        lib.clang_EvalResult_isUnsignedInt.restype = ctypes.c_uint
        lib.clang_EvalResult_getAsUnsigned.argtypes = [ctypes.c_void_p]
        lib.clang_EvalResult_getAsUnsigned.restype = ctypes.c_ulonglong
        lib.clang_EvalResult_getAsLongLong.argtypes = [ctypes.c_void_p]
        lib.clang_EvalResult_getAsLongLong.restype = ctypes.c_longlong
        lib.clang_EvalResult_getAsDouble.argtypes = [ctypes.c_void_p]
        lib.clang_EvalResult_getAsDouble.restype = ctypes.c_double
        lib.clang_EvalResult_dispose.argtypes = [ctypes.c_void_p]
        lib.clang_EvalResult_dispose.restype = None
        self.lib = lib

    def binary_operator(self, cursor) -> str:
        kind = self.lib.clang_getCursorBinaryOperatorKind(cursor)
        return ci._CXString.from_result(self.lib.clang_getBinaryOperatorKindSpelling(kind))

    def unary_operator(self, cursor) -> Tuple[str, bool]:
        kind = self.lib.clang_getCursorUnaryOperatorKind(cursor)
        if kind not in _UNARY_OPS:
            raise CudaParseError(
                f"Unsupported unary operator (kind {kind})",
                cursor.location.line, cursor.location.column,
            )
        return _UNARY_OPS[kind]

    def evaluate(self, cursor) -> Optional[str]:
        """Constant-fold a literal coming from a macro expansion."""
        result = self.lib.clang_Cursor_Evaluate(cursor)
        if not result:
            return None
        try:
            kind = self.lib.clang_EvalResult_getKind(result)
            if kind == 1:  # CXEval_Int
                if self.lib.clang_EvalResult_isUnsignedInt(result):
                    return f"{self.lib.clang_EvalResult_getAsUnsigned(result)}u"
                return str(self.lib.clang_EvalResult_getAsLongLong(result))
            if kind == 2:  # CXEval_Float
                return f"{self.lib.clang_EvalResult_getAsDouble(result)!r}f"
            return None
        finally:
            self.lib.clang_EvalResult_dispose(result)


class CudaParser:
    """Parse CUDA source files into a :class:`TranslationUnit`."""

    def __init__(self, include_dirs: Optional[List[str]] = None,
                 extra_args: Optional[List[str]] = None,
                 gpu_arch: str = "sm_70"):
        if ci is None:
            raise ImportError(
                "CUDAM needs libclang to parse CUDA: pip install libclang"
            )
        self.include_dirs = list(include_dirs or [])
        self.extra_args = list(extra_args or [])
        self.gpu_arch = gpu_arch
        self._index = ci.Index.create()
        self._clang = _Libclang()

    # ------------------------------------------------------------------ API

    def parse_file(self, path: str) -> TranslationUnit:
        if not os.path.isfile(path):
            raise FileNotFoundError(f"CUDA source file not found: {path}")
        with open(path, encoding="utf-8", errors="replace") as handle:
            source = handle.read()
        return self.parse_source(source, path)

    def parse_source(self, source: str, filename: str = "input.cu") -> TranslationUnit:
        path = os.path.abspath(filename)
        prelude_path = os.path.join(os.path.dirname(path), PRELUDE_FILENAME)
        # Blank system includes but keep line numbers stable.
        cleaned = _SYSTEM_INCLUDE.sub("", source)

        args = [
            "-x", "cuda", "--cuda-device-only", "-nocudainc", "-nocudalib",
            f"--cuda-gpu-arch={self.gpu_arch}", "-std=c++17",
            "-include", prelude_path,
            "-I", os.path.dirname(path),
        ]
        for include in self.include_dirs:
            args += ["-I", include]
        args += self.extra_args

        tu = self._index.parse(
            path, args=args,
            unsaved_files=[(path, cleaned), (prelude_path, CUDA_PRELUDE)],
            options=ci.TranslationUnit.PARSE_DETAILED_PROCESSING_RECORD,
        )
        return _Converter(self._clang, tu, path, prelude_path).convert()


class _Converter:
    def __init__(self, clang: _Libclang, tu, path: str, prelude_path: str):
        self.clang = clang
        self.tu = tu
        self.path = path
        self.prelude_path = prelude_path
        self.result = TranslationUnit(filename=path)

    # ---------------------------------------------------------- top level

    def convert(self) -> TranslationUnit:
        errors = self._errors()
        prelude_errors = [e for e in errors if e[0] == self.prelude_path]
        if prelude_errors:
            raise CudaParseError(
                "Internal error in the CUDA prelude: " + prelude_errors[0][3]
            )
        fatal = [e for e in errors if e[4]]
        if fatal:
            _, line, col, message, _ = fatal[0]
            raise CudaParseError(f"Fatal parse error: {message}", line, col, self.path)

        self._convert_children(self.tu.cursor)

        # Only errors inside the code we translate matter; host code is
        # parsed in device mode and is expected to produce errors.
        for decl in self.result.declarations:
            if not isinstance(decl, FunctionNode):
                continue
            start, end = decl.location.line, getattr(decl, "_end_line", decl.location.line)
            for file, line, col, message, _ in errors:
                if file == self.path and start <= line <= end:
                    raise CudaParseError(
                        f"Error in {decl.name}: {message}", line, col, self.path
                    )
        return self.result

    def _errors(self):
        found = []
        for diag in self.tu.diagnostics:
            if diag.severity < ci.Diagnostic.Error:
                continue
            loc = diag.location
            file = os.path.abspath(loc.file.name) if loc.file else ""
            found.append((file, loc.line, loc.column, diag.spelling,
                          diag.severity == ci.Diagnostic.Fatal))
        return found

    def _in_main_file(self, cursor) -> bool:
        loc = cursor.location
        return bool(loc.file) and os.path.abspath(loc.file.name) == self.path

    def _convert_children(self, parent):
        K = ci.CursorKind
        for cursor in parent.get_children():
            if not self._in_main_file(cursor):
                continue
            kind = cursor.kind
            if kind in (K.NAMESPACE, K.LINKAGE_SPEC):
                self._convert_children(cursor)
            elif kind == K.FUNCTION_DECL and cursor.is_definition():
                function = self._function(cursor)
                if function is not None:
                    self.result.declarations.append(function)
            elif kind == K.FUNCTION_TEMPLATE:
                if self._attrs(cursor) & {CUDAQualifier.GLOBAL, CUDAQualifier.DEVICE}:
                    self.result.unsupported.append(
                        f"line {cursor.location.line}: template function "
                        f"'{cursor.spelling}' (templates are not translated yet)"
                    )
            elif kind == K.VAR_DECL:
                self._global_variable(cursor)
            elif kind == K.STRUCT_DECL and cursor.is_definition() and cursor.spelling:
                self.result.declarations.append(self._struct(cursor))

    def _attrs(self, cursor) -> set:
        K = ci.CursorKind
        mapping = {
            K.CUDAGLOBAL_ATTR: CUDAQualifier.GLOBAL,
            K.CUDADEVICE_ATTR: CUDAQualifier.DEVICE,
            K.CUDAHOST_ATTR: CUDAQualifier.HOST,
            K.CUDASHARED_ATTR: CUDAQualifier.SHARED,
            K.CUDACONSTANT_ATTR: CUDAQualifier.CONSTANT,
        }
        return {mapping[c.kind] for c in cursor.get_children() if c.kind in mapping}

    def _location(self, cursor) -> SourceLocation:
        return SourceLocation(cursor.location.line, cursor.location.column, self.path)

    def _function(self, cursor) -> Optional[FunctionNode]:
        quals = self._attrs(cursor)
        if not quals & {CUDAQualifier.GLOBAL, CUDAQualifier.DEVICE}:
            return None  # host code
        params = [
            CUDAParameter(name=arg.spelling, param_type=self._type(arg.type),
                          location=self._location(arg))
            for arg in cursor.get_arguments()
        ]
        body_cursor = next(
            (c for c in cursor.get_children() if c.kind == ci.CursorKind.COMPOUND_STMT), None
        )
        cls = CUDAKernel if CUDAQualifier.GLOBAL in quals else FunctionNode
        node = cls(
            name=cursor.spelling,
            return_type=self._type(cursor.result_type),
            parameters=params,
            body=self._statement(body_cursor) if body_cursor else None,
            qualifiers=sorted(quals, key=lambda q: q.value),
            location=self._location(cursor),
        )
        node._end_line = cursor.extent.end.line
        return node

    def _global_variable(self, cursor):
        quals = self._attrs(cursor)
        line = cursor.location.line
        if CUDAQualifier.CONSTANT in quals:
            self.result.declarations.append(self._variable(cursor))
        elif CUDAQualifier.SHARED in quals:
            self.result.unsupported.append(
                f"line {line}: __shared__ variable '{cursor.spelling}' at file "
                f"scope (declare it inside the kernel)"
            )
        elif CUDAQualifier.DEVICE in quals:
            self.result.unsupported.append(
                f"line {line}: __device__ global variable '{cursor.spelling}' "
                f"(Metal has no mutable program-scope variables; pass a buffer)"
            )

    def _struct(self, cursor) -> StructDecl:
        fields = [
            FieldDecl(name=c.spelling, field_type=self._type(c.type), location=self._location(c))
            for c in cursor.get_children() if c.kind == ci.CursorKind.FIELD_DECL
        ]
        return StructDecl(name=cursor.spelling, fields=fields, location=self._location(cursor))

    # --------------------------------------------------------------- types

    def _type(self, clang_type) -> CUDAType:
        TK = ci.TypeKind
        t = clang_type.get_canonical()
        sizes: List[Optional[int]] = []
        while t.kind in (TK.CONSTANTARRAY, TK.INCOMPLETEARRAY):
            sizes.append(t.element_count if t.kind == TK.CONSTANTARRAY else None)
            t = t.element_type.get_canonical()
        depth = 0
        while t.kind == TK.POINTER:
            depth += 1
            t = t.get_pointee().get_canonical()
        name = t.spelling
        for prefix in ("const ", "volatile ", "struct ", "__restrict "):
            name = name.replace(prefix, "")
        return CUDAType(name=name.strip(), pointer_depth=depth,
                        is_const=t.is_const_qualified(), array_sizes=sizes)

    # ---------------------------------------------------------- statements

    def _statement(self, cursor) -> CUDAStatement:
        K = ci.CursorKind
        kind = cursor.kind
        loc = self._location(cursor)
        kids = list(cursor.get_children())

        if kind == K.COMPOUND_STMT:
            return CompoundStmt([self._statement(c) for c in kids], location=loc)
        if kind == K.DECL_STMT:
            decls = [self._variable(c) for c in kids if c.kind == K.VAR_DECL]
            return DeclStmt(decls, location=loc)
        if kind == K.IF_STMT:
            if len(kids) not in (2, 3):
                self._unsupported(cursor, "if statement with an init or condition variable")
            return IfStmt(
                self._expr(kids[0]), self._statement(kids[1]),
                self._statement(kids[2]) if len(kids) == 3 else None, location=loc,
            )
        if kind == K.FOR_STMT:
            return self._for(cursor, kids, loc)
        if kind == K.WHILE_STMT:
            if kids[0].kind == K.VAR_DECL:
                self._unsupported(cursor, "while statement with a condition variable")
            return WhileStmt(self._expr(kids[0]), self._statement(kids[1]), location=loc)
        if kind == K.DO_STMT:
            return DoWhileStmt(self._statement(kids[0]), self._expr(kids[1]), location=loc)
        if kind == K.SWITCH_STMT:
            return SwitchStmt(self._expr(kids[0]), self._statement(kids[-1]), location=loc)
        if kind == K.CASE_STMT:
            return CaseStmt(self._expr(kids[0]), self._statement(kids[-1]), location=loc)
        if kind == K.DEFAULT_STMT:
            return CaseStmt(None, self._statement(kids[-1]), location=loc)
        if kind == K.RETURN_STMT:
            return ReturnStmt(self._expr(kids[0]) if kids else None, location=loc)
        if kind == K.BREAK_STMT:
            return BreakStmt(location=loc)
        if kind == K.CONTINUE_STMT:
            return ContinueStmt(location=loc)
        if kind == K.NULL_STMT:
            return NullStmt(location=loc)
        if kind == K.UNEXPOSED_STMT and len(kids) == 1 and not kids[0].kind.is_expression():
            # Statement with an attribute, e.g. "#pragma unroll" before a loop:
            # keep the statement, drop the optimisation hint.
            return self._statement(kids[0])
        if kind.is_expression():
            return ExprStmt(self._expr(cursor), location=loc)
        self._unsupported(cursor, f"statement {kind.name}")

    def _for(self, cursor, kids, loc) -> ForStmt:
        """libclang omits empty for-header parts, so place children by offset."""
        tokens = list(cursor.get_tokens())
        depth, semis, close = 0, [], None
        for tok in tokens:
            if tok.spelling == "(":
                depth += 1
            elif tok.spelling == ")":
                depth -= 1
                if depth == 0:
                    close = tok.extent.start.offset
                    break
            elif tok.spelling == ";" and depth == 1:
                semis.append(tok.extent.start.offset)
        if len(semis) != 2 or close is None:
            self._unsupported(cursor, "for statement header")

        init = cond = inc = body = None
        for child in kids:
            offset = child.extent.start.offset
            if offset < semis[0]:
                init = child
            elif offset < semis[1]:
                cond = child
            elif offset < close:
                inc = child
            else:
                body = child
        init_stmt = None
        if init is not None:
            init_stmt = (self._statement(init) if init.kind == ci.CursorKind.DECL_STMT
                         else ExprStmt(self._expr(init), location=self._location(init)))
        return ForStmt(
            init_stmt,
            self._expr(cond) if cond is not None else None,
            self._expr(inc) if inc is not None else None,
            self._statement(body) if body is not None else NullStmt(location=loc),
            location=loc,
        )

    def _variable(self, cursor) -> VariableDecl:
        K = ci.CursorKind
        quals = self._attrs(cursor)
        if cursor.storage_class == ci.StorageClass.EXTERN:
            quals.add(CUDAQualifier.EXTERN)
        var_type = self._type(cursor.type)

        ignored = {K.TYPE_REF, K.TEMPLATE_REF, K.NAMESPACE_REF, K.CUDASHARED_ATTR,
                   K.CUDACONSTANT_ATTR, K.CUDADEVICE_ATTR, K.CUDAHOST_ATTR}
        exprs = [c for c in cursor.get_children()
                 if c.kind not in ignored and c.kind.is_expression()]
        init_cursor = None
        if exprs:
            if var_type.is_array:
                # The first child is the array size unless the size was
                # inferred from an initializer list.
                if exprs[-1].kind == K.INIT_LIST_EXPR or len(exprs) > 1:
                    init_cursor = exprs[-1]
            else:
                init_cursor = exprs[-1]
        init = self._expr(init_cursor) if init_cursor is not None else None
        if isinstance(init, Call) and init.callee == "" and not init.args:
            init = None  # implicit default construction

        cls = CUDASharedMemory if CUDAQualifier.SHARED in quals else VariableDecl
        return cls(name=cursor.spelling, var_type=var_type, init=init,
                   qualifiers=sorted(quals, key=lambda q: q.value),
                   location=self._location(cursor))

    # --------------------------------------------------------- expressions

    def _expr(self, cursor) -> CUDAExpressionNode:
        K = ci.CursorKind
        kind = cursor.kind
        kids = list(cursor.get_children())
        common = {"location": self._location(cursor), "type": cursor.type.spelling}

        if kind == K.UNEXPOSED_EXPR:
            if len(kids) == 1:
                return self._expr(kids[0])  # implicit conversion
            self._unsupported(cursor, "expression")
        if kind in (K.INTEGER_LITERAL, K.FLOATING_LITERAL, K.CHARACTER_LITERAL,
                    K.CXX_BOOL_LITERAL_EXPR, K.STRING_LITERAL):
            return Literal(self._literal_text(cursor), **common)
        if kind == K.CXX_NULL_PTR_LITERAL_EXPR:
            return Literal("nullptr", **common)
        if kind == K.DECL_REF_EXPR:
            return DeclRef(cursor.spelling, **common)
        if kind == K.PAREN_EXPR:
            return Paren(self._expr(kids[0]), **common)
        if kind in (K.BINARY_OPERATOR, K.COMPOUND_ASSIGNMENT_OPERATOR):
            return BinaryOp(self.clang.binary_operator(cursor),
                            self._expr(kids[0]), self._expr(kids[1]), **common)
        if kind == K.UNARY_OPERATOR:
            op, postfix = self.clang.unary_operator(cursor)
            return UnaryOp(op, self._expr(kids[0]), postfix, **common)
        if kind == K.CXX_UNARY_EXPR:
            return self._sizeof(cursor, kids, common)
        if kind == K.ARRAY_SUBSCRIPT_EXPR:
            return ArraySubscript(self._expr(kids[0]), self._expr(kids[1]), **common)
        if kind == K.MEMBER_REF_EXPR:
            if not kids:
                self._unsupported(cursor, "implicit member access (this->)")
            base = kids[0]
            arrow = base.type.get_canonical().kind == ci.TypeKind.POINTER
            return MemberAccess(self._expr(base), cursor.spelling, arrow, **common)
        if kind == K.CALL_EXPR:
            return self._call(cursor, kids, common)
        if kind in (K.CSTYLE_CAST_EXPR, K.CXX_FUNCTIONAL_CAST_EXPR,
                    K.CXX_STATIC_CAST_EXPR):
            operand = [c for c in kids if c.kind.is_expression()][-1]
            return Cast(self._type(cursor.type), self._expr(operand), **common)
        if kind == K.CONDITIONAL_OPERATOR:
            return Conditional(*(self._expr(c) for c in kids), **common)
        if kind == K.INIT_LIST_EXPR:
            return InitList([self._expr(c) for c in kids], **common)
        self._unsupported(cursor, f"expression {kind.name}")

    def _call(self, cursor, kids, common) -> CUDAExpressionNode:
        referenced = cursor.referenced
        # Default arguments (CXXDefaultArgExpr) show up as empty unexposed
        # expressions: the Metal call simply leaves them out too.
        args = [a for a in cursor.get_arguments()
                if not (a.kind == ci.CursorKind.UNEXPOSED_EXPR
                        and not list(a.get_children()) and not list(a.get_tokens()))]
        if referenced is not None and referenced.kind == ci.CursorKind.CONSTRUCTOR:
            if not args:
                return Call("", [], **common)
            if len(args) == 1 and args[0].type.get_canonical().spelling.replace(
                    "const ", "") == cursor.type.get_canonical().spelling:
                return self._expr(args[0])  # copy / move construction
            return Call(self._type(cursor.type).name,
                        [self._expr(a) for a in args], **common)
        name = cursor.spelling
        if name.startswith("operator"):
            # Overloaded operator on a struct (e.g. "p = make_float4(...)" is
            # a call to float4::operator=): turn it back into an operator.
            op = name[len("operator"):].strip()
            if op == "[]" and len(args) == 2:
                return ArraySubscript(self._expr(args[0]), self._expr(args[1]), **common)
            if len(args) == 2:
                return BinaryOp(op, self._expr(args[0]), self._expr(args[1]), **common)
            if len(args) == 1 and op in ("-", "+", "!", "~", "*", "&"):
                return UnaryOp(op, self._expr(args[0]), **common)
            self._unsupported(cursor, f"overloaded {name}")
        if not name:
            self._unsupported(cursor, "call through a function pointer")
        return Call(name, [self._expr(a) for a in args], **common)

    def _sizeof(self, cursor, kids, common) -> SizeOf:
        tokens = [t.spelling for t in cursor.get_tokens()]
        if not tokens or tokens[0] != "sizeof":
            self._unsupported(cursor, f"'{tokens[0] if tokens else '?'}' expression")
        exprs = [c for c in kids if c.kind.is_expression()]
        if exprs:
            return SizeOf(operand=self._expr(exprs[0]), **common)
        type_text = " ".join(tokens[2:-1]) if len(tokens) > 3 else tokens[-1]
        stars = type_text.count("*")
        name = type_text.replace("*", "").replace("const ", "").strip()
        return SizeOf(target=CUDAType(name=name, pointer_depth=stars), **common)

    def _literal_text(self, cursor) -> str:
        tokens = [t.spelling for t in cursor.get_tokens()]
        if len(tokens) == 1 and _LITERAL_TOKEN.match(tokens[0]):
            return tokens[0]
        value = self.clang.evaluate(cursor)
        if value is None:
            self._unsupported(cursor, "literal")
        return value

    def _unsupported(self, cursor, what: str):
        text = " ".join(t.spelling for t in cursor.get_tokens())[:80]
        raise CudaParseError(
            f"Unsupported CUDA construct: {what} ({text!r})",
            cursor.location.line, cursor.location.column, self.path,
        )
