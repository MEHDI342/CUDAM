# legacy/

Modules from before the `cudam/` package was introduced. They are **not wired
into the working pipeline** and most of them cannot be imported as they are
(they reference classes and modules that were never written).

They are kept here, with their git history, so their ideas can be ported into
`cudam/` one piece at a time: cuDNN → MPS mapping, Objective-C host generation,
optimisation passes, config parsing, the Objective-C++ interop in native/,
the Swift/ObjC/Metal templates, etc. When a module is ported, delete it
from here.
