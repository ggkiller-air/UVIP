"""Load native model files without importing RLinf's unused Ray job scheduler.

The original package initializers register distributed model factories and import
Ray workers. This single-GPU adapter uses the concrete Pi0 class directly. Only
those two registration-only package initializers are bypassed; every model,
dataset, transform, checkpoint validator and numerical operation remains native.
"""

import ast
import importlib.machinery
import logging
from pathlib import Path
import sys
import types


def initialize():
    import torch._dynamo
    # Native compiled RoPE sees multiple batch/sequence/gradient signatures.
    # The default eight-entry limit caused mixed compiled/eager BF16 execution
    # halfway through preflight, changing future loss. Keep all signatures.
    torch._dynamo.config.recompile_limit = 64
    torch._dynamo.config.accumulated_recompile_limit = 512
    import rlinf
    root = Path(rlinf.__file__).resolve().parent
    for name, directory in (
        ("rlinf.models", root/"models"),
        ("rlinf.models.embodiment.openpi_pytorch", root/"models/embodiment/openpi_pytorch"),
    ):
        if name in sys.modules:
            continue
        module = types.ModuleType(name)
        module.__path__ = [str(directory)]
        module.__package__ = name
        module.__spec__ = importlib.machinery.ModuleSpec(name, loader=None, is_package=True)
        module.__spec__.submodule_search_locations = module.__path__
        sys.modules[name] = module
    import rlinf.utils.logging as native_logging
    # The native logging helper normally resolves Worker.logger; there is no
    # Ray Worker in this process. Standard logging preserves the logger API.
    native_logging.get_logger = lambda: logging.getLogger("simpletouch.uvip")
    # serve_policy imports the release config resolver from the package root.
    # Execute that exact function without importing the unrelated Ray factory.
    package = sys.modules["rlinf.models.embodiment.openpi_pytorch"]
    if not hasattr(package, "resolve_pi0_config"):
        source = root/"models/embodiment/openpi_pytorch/__init__.py"
        tree = ast.parse(source.read_text(), filename=str(source))
        functions = [node for node in tree.body
                     if isinstance(node, ast.FunctionDef) and node.name == "resolve_pi0_config"]
        if len(functions) != 1:
            raise RuntimeError("Expected one native resolve_pi0_config function")
        from typing import Any
        package.Any = Any
        exec(compile(ast.Module(body=functions, type_ignores=[]), str(source), "exec"), package.__dict__)
