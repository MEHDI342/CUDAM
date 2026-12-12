import pytest

from conftest import requires_libclang

pytestmark = requires_libclang


@pytest.fixture(scope="module")
def parser():
    from cudam.parser import CudaParser

    return CudaParser()


def test_finds_kernels_and_skips_host_code(parser, kernel_path):
    from cudam.parser.ast_nodes import CUDAKernel

    unit = parser.parse_file(kernel_path("vector_add.cu"))
    assert [d.name for d in unit.declarations] == ["vectorAdd"]
    k = unit.declarations[0]
    assert isinstance(k, CUDAKernel)
    assert [p.name for p in k.parameters] == ["a", "b", "c", "n"]
    assert k.parameters[0].param_type.is_const and k.parameters[0].param_type.is_pointer
    assert not k.parameters[2].param_type.is_const


def test_keeps_initializers_and_operators(parser):
    from cudam.parser.ast_nodes import BinaryOp, DeclStmt

    unit = parser.parse_source(
        "__global__ void k(int* o) { int i = (threadIdx.x + 1) * 2; o[i] -= i << 1; }"
    )
    body = unit.kernels[0].body.statements
    decl = body[0]
    assert isinstance(decl, DeclStmt)
    assert decl.declarations[0].init is not None
    assert isinstance(body[1].expr, BinaryOp) and body[1].expr.op == "-="


def test_macros_are_expanded(parser):
    from cudam import KernelTranslator

    unit = parser.parse_source(
        "#define N 128\n#define SCALE 0.5f\n"
        "__global__ void k(float* o) { __shared__ float s[N]; s[0] = SCALE; o[0] = s[0] * N; }"
    )
    source = KernelTranslator().translate(unit).metal_source
    assert "threadgroup float s[128];" in source
    assert "s[0] = 0.5f;" in source
    assert "o[0] = s[0] * 128;" in source


def test_empty_for_header_parts(parser):
    from cudam.parser.ast_nodes import ForStmt

    unit = parser.parse_source("__global__ void k(int* o) { int i = 0; for (;; ++i) { if (i > 3) break; } }")
    loop = unit.kernels[0].body.statements[1]
    assert isinstance(loop, ForStmt)
    assert loop.init is None and loop.condition is None and loop.increment is not None


def test_error_inside_kernel_is_reported_with_its_line(parser):
    from cudam.utils.error_handler import CudaParseError

    with pytest.raises(CudaParseError) as info:
        parser.parse_source("__global__ void k(float* o)\n{\n    o[0] = undefined_thing;\n}\n")
    assert info.value.details["line"] == 3


def test_template_kernels_are_reported_not_translated(parser):
    unit = parser.parse_source("template <typename T> __global__ void k(T* o) { o[0] = 0; }")
    assert unit.kernels == []
    assert "template" in unit.unsupported[0]
