"""
Syntax and API check of generated Metal code, without a Mac.

The Metal compiler is only available on macOS, so the tests compile the
generated MSL as C++ with libclang instead, against a stub that declares the
subset of the Metal standard library CUDAM emits (with the real parameter
types, so passing a ``float*`` where Metal wants ``atomic_int*`` fails).

This catches malformed code, undeclared identifiers and wrong call shapes.
It does not prove the code compiles with Apple's compiler or runs correctly:
run the generated kernels on Apple silicon for that.
"""

import re
from typing import List

from clang import cindex as ci

_VECTOR_ELEMENTS = ["char", "uchar", "short", "ushort", "int", "uint", "long", "ulong", "float"]
_FIELDS = ["x", "y", "z", "w"]


def _vectors() -> str:
    out = []
    for element in _VECTOR_ELEMENTS:
        for n in (2, 3, 4):
            name = f"{element}{n}"
            params = ", ".join(f"{element} {f}" for f in _FIELDS[:n])
            out.append(
                f"struct {name} {{ {element} {', '.join(_FIELDS[:n])}; "
                f"{name}(); {name}({params}); explicit {name}({element}); }};"
            )
    return "\n".join(out)


_UNARY_MATH = ["sqrt", "rsqrt", "exp", "exp2", "exp10", "log", "log2", "log10", "sin", "cos",
               "tan", "asin", "acos", "atan", "sinh", "cosh", "tanh", "asinh", "acosh", "atanh",
               "fabs", "floor", "ceil", "trunc", "round", "rint", "saturate"]
_BINARY_MATH = ["pow", "fmin", "fmax", "fmod", "atan2", "copysign", "fdim", "divide"]


def _math() -> str:
    out = [f"float {f}(float);" for f in _UNARY_MATH]
    out += [f"float {f}(float, float);" for f in _BINARY_MATH]
    out += ["float fma(float, float, float);", "float sincos(float, float&);",
            "bool isnan(float);", "bool isinf(float);", "bool isfinite(float);"]
    for t in ("int", "uint", "float"):
        out += [f"{t} min({t}, {t});", f"{t} max({t}, {t});", f"{t} abs({t});"]
    for t in ("int", "uint"):
        out += [f"{t} popcount({t});", f"{t} clz({t});", f"{t} ctz({t});", f"{t} reverse_bits({t});"]
    fast = [f"float {f}(float);" for f in ("sin", "cos", "tan", "exp", "exp10", "log", "log2", "log10")]
    fast += ["float pow(float, float);", "float divide(float, float);"]
    out.append("namespace fast { " + " ".join(fast) + " }")
    return "\n".join(out)


def _atomics() -> str:
    out = []
    for atomic, value in (("atomic_int", "int"), ("atomic_uint", "uint"), ("atomic_float", "float")):
        out.append(f"struct {atomic} {{}};")
        ops = ["add", "sub", "min", "max"] + ([] if value == "float" else ["and", "or", "xor"])
        for op in ops:
            out.append(f"{value} atomic_fetch_{op}_explicit({atomic}*, {value}, memory_order);")
        out.append(f"{value} atomic_exchange_explicit({atomic}*, {value}, memory_order);")
        out.append(f"{value} atomic_load_explicit({atomic}*, memory_order);")
        out.append(f"void atomic_store_explicit({atomic}*, {value}, memory_order);")
        out.append(f"bool atomic_compare_exchange_weak_explicit({atomic}*, {value}*, {value}, "
                   f"memory_order, memory_order);")
    return "\n".join(out)


METAL_STUB = f"""
#define kernel
#define device
#define constant
#define threadgroup
#define thread
namespace metal {{
typedef unsigned char uchar;
typedef unsigned short ushort;
typedef unsigned int uint;
typedef unsigned long ulong;
{_vectors()}
template <class V> V operator+(V, V);
template <class V> V operator-(V, V);
template <class V> V operator*(V, V);
template <class V> V operator/(V, V);
template <class V> V operator*(V, float);
enum class mem_flags {{ mem_none = 0, mem_device = 1, mem_threadgroup = 2, mem_texture = 4 }};
mem_flags operator|(mem_flags, mem_flags);
enum memory_order {{ memory_order_relaxed, memory_order_seq_cst }};
enum thread_scope {{ thread_scope_thread, thread_scope_simdgroup, thread_scope_threadgroup,
                     thread_scope_device }};
void threadgroup_barrier(mem_flags);
void simdgroup_barrier(mem_flags);
void atomic_thread_fence(mem_flags, memory_order, thread_scope);
{_atomics()}
struct simd_vote {{ typedef unsigned long vote_t; explicit operator vote_t() const; }};
simd_vote simd_ballot(bool);
simd_vote simd_active_threads_mask();
bool simd_all(bool);
bool simd_any(bool);
template <class T> T simd_shuffle(T, ushort);
template <class T> T simd_shuffle_up(T, ushort);
template <class T> T simd_shuffle_down(T, ushort);
template <class T> T simd_shuffle_xor(T, ushort);
{_math()}
// Names CUDA code often uses itself; "using namespace metal" makes them clash.
struct bias {{ explicit bias(float); }};
struct level {{ explicit level(float); }};
float dot(float3, float3);
float length(float3);
float clamp(float, float, float);
float mix(float, float, float);
}}
"""


def check_msl(source: str) -> List[str]:
    """Return the compile errors of generated MSL (empty list if it is clean)."""
    assert "#include <metal_stdlib>" in source
    code = source.replace("#include <metal_stdlib>", METAL_STUB)
    code = re.sub(r"\[\[[^\]]*\]\]", "", code)  # Metal attributes
    unit = ci.Index.create().parse(
        "generated.cpp", args=["-x", "c++", "-std=c++17"],
        unsaved_files=[("generated.cpp", code)],
    )
    lines = code.splitlines()
    errors = []
    for diag in unit.diagnostics:
        if diag.severity >= ci.Diagnostic.Error:
            line = diag.location.line
            text = lines[line - 1].strip() if 0 < line <= len(lines) else ""
            errors.append(f"{diag.spelling} | {text}")
    return errors
