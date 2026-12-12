from cudam.generator.swift_generator import class_name, generate_swift, swift_type
from cudam.parser.ast_nodes import CUDAType
from cudam.translator import Binding, KernelInfo, ThreadgroupBinding, TranslationResult

from conftest import KERNELS, requires_libclang


def test_swift_types_match_metal_layouts():
    assert swift_type("int") == "Int32"
    assert swift_type("uint") == "UInt32"
    assert swift_type("float4") == "SIMD4<Float>"
    assert swift_type("Params") == ""


def test_class_names():
    assert class_name("vectorAdd") == "VectorAddKernel"
    assert class_name("matmul_tiled") == "MatmulTiledKernel"


def test_swift_launcher_binds_every_argument():
    info = KernelInfo(
        name="reduce",
        bindings=[
            Binding(0, "in", "buffer", CUDAType("float", 1), "float"),
            Binding(1, "n", "value", CUDAType("int"), "int"),
            Binding(2, "params", "value", CUDAType("Params"), "Params"),
            Binding(3, "table", "symbol", CUDAType("float", array_sizes=[8]), "float"),
        ],
        threadgroup_bindings=[ThreadgroupBinding(0, "sdata", "float")],
    )
    swift = generate_swift(TranslationResult("", [info], []), "reduce.cu")
    assert "public final class ReduceKernel" in swift
    assert "public func encode<T0>(" in swift
    assert "`in`: MTLBuffer" in swift  # Swift keyword escaped
    assert "encoder.setBuffer(`in`, offset: 0, index: 0)" in swift
    assert "encoder.setBytes(&nValue, length: MemoryLayout<Int32>.stride, index: 1)" in swift
    assert "encoder.setBuffer(table, offset: 0, index: 3)" in swift
    assert "setThreadgroupMemoryLength((sharedMemoryBytes + 15) / 16 * 16, index: 0)" in swift
    assert "reduce<<<grid, block, sharedMemoryBytes>>>(in, n, params)" in swift
    assert "encoder.dispatchThreadgroups(grid, threadsPerThreadgroup: block)" in swift


@requires_libclang
def test_cli_writes_metal_and_swift(tmp_path, capsys):
    from cudam.cli import main

    status = main(["translate", str(KERNELS / "vector_add.cu"), "-o", str(tmp_path)])
    assert status == 0
    assert "kernel void vectorAdd(" in (tmp_path / "vector_add.metal").read_text()
    assert "VectorAddKernel" in (tmp_path / "vector_add.swift").read_text()


@requires_libclang
def test_cli_reports_unsupported_code(tmp_path, capsys):
    from cudam.cli import main

    source = tmp_path / "bad.cu"
    source.write_text("__global__ void k(float* o) { o[0] = cbrtf(2.0f); }\n")
    status = main(["translate", str(source), "-o", str(tmp_path / "out")])
    assert status == 1
    assert "cbrtf" in capsys.readouterr().err
