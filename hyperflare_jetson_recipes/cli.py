# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Command-line entrypoint for Hyperflare Jetson recipes."""

import importlib.util
import os
from pathlib import Path

# Keep cuBLAS/cuBLASLt from reserving 20-40 MiB of workspace slabs on Jetson's 8 GB unified memory.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":0:0")
os.environ.setdefault("CUBLASLT_WORKSPACE_SIZE", "0")


def _install_prebuilt_extension_fastpath() -> None:
    """Load prebuilt cached CUDA extension .so files directly when newer than their sources.

    Avoids requiring ninja/nvcc/g++ on worker nodes that receive precompiled SM87 .so caches,
    while still falling back to torch.utils.cpp_extension.load whenever a source file is edited.
    """
    import torch.utils.cpp_extension as ce

    orig_load = ce.load

    def _fast_load(name, sources, *args, **kwargs):
        src_list = [sources] if isinstance(sources, (str, os.PathLike)) else list(sources)
        try:
            newest_src = max(Path(s).stat().st_mtime for s in src_list)
        except OSError:
            newest_src = float("inf")
        cache_root = Path(os.environ.get("TORCH_EXTENSIONS_DIR", str(Path.home() / ".cache" / "torch_extensions")))
        if cache_root.is_dir():
            cands = list(cache_root.glob(f"{name}/{name}.so")) + list(cache_root.glob(f"*/{name}/{name}.so"))
            for so in sorted(cands, key=lambda p: p.stat().st_mtime, reverse=True):
                if so.stat().st_mtime >= newest_src:
                    spec = importlib.util.spec_from_file_location(name, str(so))
                    if spec is not None and spec.loader is not None:
                        mod = importlib.util.module_from_spec(spec)
                        spec.loader.exec_module(mod)
                        return mod
        return orig_load(name, sources, *args, **kwargs)

    ce.load = _fast_load


_install_prebuilt_extension_fastpath()

from ignition.cli import main as ignition_main

from .recipes import recipes


def main(argv=None) -> int:
    package_root = Path(__file__).resolve().parent
    return ignition_main(
        argv,
        recipes=recipes(),
        prog="ignition-jetson",
        source_roots=(("hyperflare_jetson_recipes", package_root),),
    )


if __name__ == "__main__":
    raise SystemExit(main())
