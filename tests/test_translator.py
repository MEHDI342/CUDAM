"""Kernel translator tests on hand-built ASTs (no libclang needed)."""

import pytest

from cudam.parser.ast_nodes import (
    ArraySubscript, BinaryOp, Call, CompoundStmt, CUDAKernel, CUDAParameter,
    CUDAQualifier, CUDAType, DeclRef, ExprStmt, FunctionNode, Literal,
    MemberAccess, ReturnStmt, TranslationUnit, UnaryOp,
)
from cudam.translator import KernelTranslator
from cudam.utils.error_handler import CudaNotSupportedError

FLOAT_PTR = CUDAType("float", pointer_depth=1)
INT = CUDAType("int")


def kernel(*statements, params=None, name="k"):
    return CUDAKernel(
        name=name,
        return_type=CUDAType("void"),
        parameters=params if params is not None else [CUDAParameter("out", FLOAT_PTR)],
        body=CompoundStmt(list(statements)),
        qualifiers=[CUDAQualifier.GLOBAL],
    )


def call_stmt(name, *args):
    return ExprStmt(Call(name, list(args)))


def assign(target, value):
    return ExprStmt(BinaryOp("=", target, value))


def out_at(index):
    return ArraySubscript(DeclRef("out"), index)


def builtin(var, member):
    return MemberAccess(DeclRef(var), member)


def translate(*statements, version="3.0", **kwargs):
    return KernelTranslator(version).translate(TranslationUnit(declarations=[kernel(*statements, **kwargs)]))


def test_syncthreads_is_a_single_well_formed_barrier():
    source = translate(call_stmt("__syncthreads")).metal_source
    assert "threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);" in source
    assert ")()" not in source


def test_builtin_variables_become_kernel_attributes():
    source = translate(assign(out_at(Literal("0")), BinaryOp(
        "*", builtin("gridDim", "x"), builtin("blockDim", "x")))).metal_source
    assert "uint3 gridDim [[threadgroups_per_grid]]" in source
    assert "uint3 blockDim [[threads_per_threadgroup]]" in source
    # Only the built-ins the kernel uses are declared.
    assert "threadIdx" not in source


def test_fast_intrinsics_map_to_fast_math_and_precise_names_do_not():
    source = translate(
        assign(out_at(Literal("0")), Call("__sinf", [Literal("1.0f")])),
        assign(out_at(Literal("1")), Call("sinf", [Literal("1.0f")])),
        assign(out_at(Literal("2")), Call("sqrtf", [Literal("2.0f")])),
    ).metal_source
    assert "out[0] = fast::sin(1.0f);" in source
    assert "out[1] = sin(1.0f);" in source
    assert "out[2] = sqrt(2.0f);" in source


def test_ffs_is_one_based():
    source = translate(assign(out_at(Literal("0")), Call("__ffs", [Literal("8")]))).metal_source
    assert "cudam_ffs(8)" in source
    assert "return x == 0 ? 0 : int(metal::ctz(x)) + 1;" in source


def test_atomic_add_makes_the_buffer_atomic():
    params = [CUDAParameter("counter", CUDAType("int", pointer_depth=1))]
    stmt = call_stmt("atomicAdd", DeclRef("counter"), Literal("1"))
    result = translate(stmt, params=params)
    assert "device atomic_int* counter [[buffer(0)]]" in result.metal_source
    assert "atomic_fetch_add_explicit(counter, 1, memory_order_relaxed);" in result.metal_source
    assert result.kernels[0].bindings[0].metal_type == "atomic_int"


def test_atomic_cas_retries_spurious_failures():
    params = [CUDAParameter("slots", CUDAType("int", pointer_depth=1))]
    stmt = call_stmt("atomicCAS", DeclRef("slots"), Literal("0"), Literal("1"))
    source = translate(stmt, params=params).metal_source
    assert "cudam_atomicCAS(slots, 0, 1);" in source
    assert "while (!atomic_compare_exchange_weak_explicit" in source
    assert "if (expected != compare)" in source


def test_threadfence_needs_metal_3_2():
    with pytest.raises(CudaNotSupportedError, match="Metal 3.2"):
        translate(call_stmt("__threadfence"))
    source = translate(call_stmt("__threadfence"), version="3.2").metal_source
    assert "atomic_thread_fence(mem_flags::mem_device" in source


@pytest.mark.parametrize("name", ["cbrtf", "erff", "atomicInc", "someLibraryCall"])
def test_functions_without_metal_equivalent_are_rejected(name):
    params = [CUDAParameter("out", CUDAType("unsigned int", pointer_depth=1))]
    with pytest.raises(CudaNotSupportedError):
        translate(call_stmt(name, DeclRef("out"), Literal("1")), params=params)


def test_printf_is_removed_with_a_warning():
    result = translate(call_stmt("printf", Literal("1")))
    assert "printf removed" in result.metal_source
    assert any("printf" in w for w in result.warnings)


def test_const_pointer_stays_in_device_memory():
    params = [CUDAParameter("a", CUDAType("float", pointer_depth=1, is_const=True)),
              CUDAParameter("out", FLOAT_PTR)]
    source = translate(assign(out_at(Literal("0")), ArraySubscript(DeclRef("a"), Literal("0"))),
                       params=params).metal_source
    assert "device const float* a [[buffer(0)]]" in source
    assert "constant float* a" not in source


def test_scalar_parameters_are_constant_references():
    params = [CUDAParameter("out", FLOAT_PTR), CUDAParameter("n", INT)]
    result = translate(assign(out_at(Literal("0")), DeclRef("n")), params=params)
    assert "constant int& n [[buffer(1)]]" in result.metal_source
    assert result.kernels[0].bindings[1].kind == "value"


def test_double_becomes_float_with_a_warning():
    params = [CUDAParameter("out", CUDAType("double", pointer_depth=1))]
    result = translate(assign(out_at(Literal("0")), Literal("1.0")), params=params)
    assert "device float* out" in result.metal_source
    assert any("double" in w for w in result.warnings)


def test_metal_keywords_are_renamed():
    params = [CUDAParameter("out", FLOAT_PTR), CUDAParameter("half", CUDAType("float"))]
    source = translate(assign(out_at(Literal("0")), DeclRef("half")), params=params).metal_source
    assert "constant float& half_ [[buffer(1)]]" in source
    assert "out[0] = half_;" in source


def test_unary_operators_keep_their_position():
    source = translate(
        ExprStmt(UnaryOp("++", DeclRef("i"), postfix=True)),
        ExprStmt(UnaryOp("-", UnaryOp("-", DeclRef("i")))),
    ).metal_source
    assert "i++;" in source
    assert "- -i;" in source


def test_device_function_receives_builtins_it_reads():
    helper = FunctionNode(
        name="lane", return_type=INT, parameters=[],
        body=CompoundStmt([ReturnStmt(builtin("threadIdx", "x"))]),
        qualifiers=[CUDAQualifier.DEVICE],
    )
    k = kernel(assign(out_at(Literal("0")), Call("lane")))
    source = KernelTranslator().translate(TranslationUnit(declarations=[helper, k])).metal_source
    assert "inline int lane(uint3 threadIdx)" in source
    assert "out[0] = ::lane(threadIdx);" in source
    assert "uint3 threadIdx [[thread_position_in_threadgroup]]" in source
