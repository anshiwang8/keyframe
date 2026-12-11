"""Find Windows ML execution-provider libraries (e.g. VitisAI for the AMD NPU).

Run as a script in its own process: importing winrt next to onnxruntime can break
registration of other EPs, so the parent only gets back {ep_name: library_path}.
"""

import json


def _get_ep_paths() -> dict:
    # Bootstrap import first, as in Microsoft's Windows ML samples; keep this order.
    from winui3.microsoft.windows.applicationmodel.dynamicdependency.bootstrap import (  # noqa: I001
        InitializeOptions,
        initialize,
    )
    import winui3.microsoft.windows.ai.machinelearning as winml

    eps = {}
    with initialize(options=InitializeOptions.ON_NO_MATCH_SHOW_UI):
        catalog = winml.ExecutionProviderCatalog.get_default()
        for p in catalog.find_all_providers():
            p.ensure_ready_async().get()
            eps[p.name] = p.library_path
    return eps


def register_winml_eps() -> dict:
    """Download (first time) and register Windows ML EPs into this process's ORT."""
    import subprocess
    import sys

    import onnxruntime as ort

    out = subprocess.check_output([sys.executable, "-m", "keyframe_lab.winml_eps"], text=True)
    paths = json.loads(out.strip().splitlines()[-1])
    for name, lib in paths.items():
        ort.register_execution_provider_library(name, lib)
    return paths


if __name__ == "__main__":
    print(json.dumps(_get_ep_paths()))
