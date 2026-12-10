"""Make the init methods visible to Qiskit's plugin manager even when the package is run from a source tree
(PYTHONPATH=src) and not installed with its entry points: a throw-away dist-info directory is put on sys.path."""
import os
import sys
import tempfile

INIT = {
    "parline": "ParlineInitPassManager",
    "parline_relphase": "ParlineRelPhaseInitPassManager",
    "parline_full": "ParlineFullInitPassManager",
    "parline_max": "ParlineMaxInitPassManager",
    "parline_c2pp": "ParlineC2PPInitPassManager",
    "parline_guard": "ParlineGuardInitPassManager",
    "parline_pauli": "ParlinePauliInitPassManager",
}


def _registered():
    from qiskit.transpiler.preset_passmanagers.plugin import list_stage_plugins
    return set(list_stage_plugins("init"))


def pytest_configure(config):
    have = _registered()
    if set(INIT) <= have:
        return
    d = tempfile.mkdtemp(prefix="parline_ep_")
    info = os.path.join(d, "parline_qiskit_test_entrypoints-0.0.dist-info")
    os.makedirs(info)
    with open(os.path.join(info, "METADATA"), "w") as f:
        f.write("Metadata-Version: 2.1\nName: parline-qiskit-test-entrypoints\nVersion: 0.0\n")
    with open(os.path.join(info, "entry_points.txt"), "w") as f:
        f.write("[qiskit.transpiler.init]\n" + "".join(f"{k} = parline_qiskit.rewrite:{v}\n" for k, v in INIT.items() if k not in have))
    sys.path.append(d)
    import importlib
    importlib.invalidate_caches()
    from stevedore.extension import ExtensionManager
    getattr(ExtensionManager, "ENTRY_POINT_CACHE", {}).clear()      # stevedore caches the entry points per namespace
    missing = set(INIT) - _registered()
    if missing:     # pragma: no cover
        raise RuntimeError(f"init methods not registrable in this environment: {sorted(missing)}")
