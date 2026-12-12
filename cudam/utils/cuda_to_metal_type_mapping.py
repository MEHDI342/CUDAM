"""
CUDA → Metal type names.

Keys are the *canonical* clang spellings produced by the parser (typedefs
such as ``size_t`` or ``uint32_t`` are already resolved, and the parser runs
in nvptx64 mode, where ``long`` is 64 bits like Metal's ``long``).
"""

from typing import Dict, Optional, Tuple

SCALAR_TYPES: Dict[str, str] = {
    "void": "void",
    "bool": "bool",
    "char": "char",
    "signed char": "char",
    "unsigned char": "uchar",
    "short": "short",
    "unsigned short": "ushort",
    "int": "int",
    "unsigned int": "uint",
    "long": "long",
    "unsigned long": "ulong",
    "long long": "long",
    "unsigned long long": "ulong",
    "float": "float",
    "double": "float",  # Metal has no double precision: see LOSSY_TYPES
    "__half": "half",
    "half": "half",
}

# CUDA vector-type prefixes and their Metal element names.
VECTOR_PREFIXES: Dict[str, str] = {
    "char": "char", "uchar": "uchar", "short": "short", "ushort": "ushort",
    "int": "int", "uint": "uint", "long": "long", "ulong": "ulong",
    "longlong": "long", "ulonglong": "ulong", "float": "float", "double": "float",
}

OTHER_TYPES: Dict[str, str] = {
    "dim3": "uint3",
}

LOSSY_TYPES = {"double"} | {f"double{n}" for n in (1, 2, 3, 4)}

# Metal's 3-component vectors are padded to the size of 4 components;
# CUDA's are not, so buffers of them have a different layout.
DIFFERENT_LAYOUT_TYPES = {f"{p}3" for p in VECTOR_PREFIXES}


def split_vector_type(name: str) -> Optional[Tuple[str, int]]:
    """``"float4"`` → ``("float", 4)``; ``None`` for non-vector types."""
    if name and name[-1] in "1234":
        prefix = name[:-1]
        if prefix in VECTOR_PREFIXES:
            return prefix, int(name[-1])
    return None


def is_vector_type(name: str) -> bool:
    return split_vector_type(name) is not None


def map_cuda_type_to_metal(cuda_type: str) -> str:
    """Map a canonical CUDA type name to Metal. Unknown names (structs) pass through."""
    name = cuda_type.strip()
    if name in SCALAR_TYPES:
        return SCALAR_TYPES[name]
    if name in OTHER_TYPES:
        return OTHER_TYPES[name]
    vector = split_vector_type(name)
    if vector:
        prefix, size = vector
        element = VECTOR_PREFIXES[prefix]
        return element if size == 1 else f"{element}{size}"
    return name


def get_vector_component_type(vector_type: str) -> str:
    vector = split_vector_type(vector_type)
    return VECTOR_PREFIXES[vector[0]] if vector else map_cuda_type_to_metal(vector_type)


def get_vector_size(vector_type: str) -> int:
    vector = split_vector_type(vector_type)
    return vector[1] if vector else 0
