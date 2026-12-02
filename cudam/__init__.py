"""CUDAM: translate CUDA kernels to Metal Shading Language for Apple GPUs."""

__version__ = "0.5.0"

from .translator.kernel_translator import KernelTranslator, TranslationResult  # noqa: E402
from .utils.error_handler import (  # noqa: E402
    CudaError, CudaNotSupportedError, CudaParseError, CudaTranslationError,
)


def translate_source(source: str, filename: str = "input.cu",
                     metal_version: str = "3.0") -> TranslationResult:
    """Parse CUDA source text and translate its kernels to Metal."""
    from .parser.clang_parser import CudaParser

    unit = CudaParser().parse_source(source, filename)
    return KernelTranslator(metal_version).translate(unit)


def translate_file(path: str, metal_version: str = "3.0") -> TranslationResult:
    """Parse a ``.cu`` file and translate its kernels to Metal."""
    from .parser.clang_parser import CudaParser

    unit = CudaParser().parse_file(path)
    return KernelTranslator(metal_version).translate(unit)


__all__ = [
    "__version__", "translate_source", "translate_file", "KernelTranslator",
    "TranslationResult", "CudaError", "CudaParseError", "CudaTranslationError",
    "CudaNotSupportedError",
]
