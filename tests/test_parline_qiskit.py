import hashlib
import json
import pathlib
import sys
import types

import numpy as np
import pytest
from qiskit import QuantumCircuit, transpile
from qiskit.circuit.library import MCXGate, ModularAdderGate
from qiskit.quantum_info import Operator
from qiskit.transpiler.passes.synthesis.high_level_synthesis import HLSConfig
from qiskit.transpiler.passes.synthesis.plugin import (
    HighLevelSynthesisPluginManager,
    high_level_synthesis_plugin_names,
)

import parline_qiskit
from parline_qiskit.circuits import build_circuit, gates_sha256, load_snapshot, snapshot_circuit
from parline_qiskit.plugins import ParlineMCX, ParlineModularAdder

BASIS = ["rz", "sx", "x", "cz"]
SNAP = load_snapshot()
CIRCUITS = SNAP["circuits"]
IDS = [c["id"] for c in CIRCUITS]


def reference(eid):
    fam, num = eid.split("-")
    return MCXGate(int(num)) if fam == "mcx" else ModularAdderGate(int(num))


def max_dev(a, b):
    return float(np.abs(a - b).max())


def cz_count(qc):
    return qc.count_ops().get("cz", 0)


def unitary(tc):
    return Operator.from_circuit(tc)


# ---------------------------------------------------------------- snapshot content
def test_snapshot_has_exactly_the_usable_circuits():
    assert IDS == ["mcx-4", "mcx-5", "adder-1", "adder-2", "adder-3", "adder-4"]
    for c in CIRCUITS:
        assert c["form"] == "logical" and c["helpers"] == 0 and c["qubits"] == c["n_data"]
        assert c["source_url"] == f"https://parline.kmgn.ai/dictionary/{c['id']}/logical/best-0"
    assert SNAP["snapshot_date"]
    assert [c["id"] for c in CIRCUITS if c.get("approximate")] == ["adder-3"]


@pytest.mark.parametrize("c", CIRCUITS, ids=IDS)
def test_snapshot_circuit_equals_qiskit_gate(c):
    qc = build_circuit(c)
    ref = reference(c["id"])
    tol = 1e-6 if c.get("approximate") else 1e-9
    assert max_dev(Operator(qc).data, Operator(ref).data) < tol
    assert max_dev(Operator(qc.to_gate().control(1)).data, Operator(ref.control(1)).data) < tol
    if c.get("approximate"):
        assert 0 < c["deviation"] < 1e-6
    else:
        assert "deviation" not in c


@pytest.mark.parametrize("c", CIRCUITS, ids=IDS)
def test_gate_list_hash_matches_recomputation(c):
    assert gates_sha256(c["gates"]) == c["gates_sha256"]
    assert sum(g[0] == "cz" for g in c["gates"]) == c["cz"]


def _site_qasm_hashes():
    """Recompute the site hashes with the repo's Dictionary class; skipped when the repo is not around."""
    root = pathlib.Path(__file__).resolve().parents[2]
    if not (root / "dictionary" / "index.json").exists():
        pytest.skip("Parline repo not available")
    sys.path.insert(0, str(root / "server"))
    svc = types.ModuleType("parline_server.service")
    svc.ServiceError = type("ServiceError", (Exception,), {"__init__": lambda self, s, c, m: Exception.__init__(self, m)})
    sys.modules.setdefault("parline_server.service", svc)
    from parline_server.dictionary import Dictionary
    return Dictionary(str(root / "dictionary"))


@pytest.mark.parametrize("c", CIRCUITS, ids=IDS)
def test_qasm_hash_matches_site_text(c):
    d = _site_qasm_hashes()
    text = d.qasm(c["id"], c["form"], c["helpers"])
    assert hashlib.sha256(text.encode()).hexdigest() == c["qasm_sha256"]
    entry = d.entry(c["id"])["forms"]["logical"]["best"]
    best = next(b for b in entry if b["helpers"] == c["helpers"])
    assert best["gates"] == c["gates"]


# ---------------------------------------------------------------- discovery
def test_plugins_discoverable():
    assert "parline" in high_level_synthesis_plugin_names("mcx")
    assert "parline" in high_level_synthesis_plugin_names("ModularAdder")
    mgr = HighLevelSynthesisPluginManager()
    assert isinstance(mgr.method("mcx", "parline"), ParlineMCX)
    assert isinstance(mgr.method("ModularAdder", "parline"), ParlineModularAdder)


def test_version():
    import re
    assert parline_qiskit.__version__ == "0.2.0"
    toml = pathlib.Path(__file__).resolve().parents[1] / "pyproject.toml"
    if toml.exists():       # absent when the tests run against an installed wheel
        assert re.search(r'^version = "0\.2\.0"$', toml.read_text(), re.M)


# ---------------------------------------------------------------- transpile equals default
def mcx_circuit(k, spare=0):
    qc = QuantumCircuit(k + 1 + spare)
    qc.mcx(list(range(k)), k)
    return qc


def adder_circuit(n):
    qc = QuantumCircuit(2 * n)
    qc.append(ModularAdderGate(n), range(2 * n))
    return qc


MCX_CFG = HLSConfig(mcx=["parline", "default"])
ADD_CFG = HLSConfig(ModularAdder=["parline", "default"])


@pytest.mark.parametrize("level", [1, 3])
@pytest.mark.parametrize("k", [4, 5])
def test_mcx_transpile_equals_default(k, level):
    qc = mcx_circuit(k)
    stock = transpile(qc, basis_gates=BASIS, optimization_level=level, seed_transpiler=1)
    plug = transpile(qc, basis_gates=BASIS, optimization_level=level, seed_transpiler=1, hls_config=MCX_CFG)
    assert unitary(plug).equiv(unitary(stock))
    assert unitary(plug).equiv(Operator(MCXGate(k)))
    assert cz_count(plug) < cz_count(stock)


@pytest.mark.parametrize("level", [1, 3])
@pytest.mark.parametrize("n", [1, 2, 4])
def test_adder_transpile_equals_default(n, level):
    qc = adder_circuit(n)
    stock = transpile(qc, basis_gates=BASIS, optimization_level=level, seed_transpiler=1)
    plug = transpile(qc, basis_gates=BASIS, optimization_level=level, seed_transpiler=1, hls_config=ADD_CFG)
    assert unitary(plug).equiv(unitary(stock))
    assert unitary(plug).equiv(Operator(ModularAdderGate(n)))
    assert cz_count(plug) <= cz_count(stock)


def test_adder3_option_and_default():
    qc = adder_circuit(3)
    stock = transpile(qc, basis_gates=BASIS, optimization_level=3, seed_transpiler=1)
    off = transpile(qc, basis_gates=BASIS, optimization_level=3, seed_transpiler=1, hls_config=ADD_CFG)
    assert off == stock
    cfg = HLSConfig(ModularAdder=[("parline", {"allow_approximate": True}), "default"])
    on = transpile(qc, basis_gates=BASIS, optimization_level=3, seed_transpiler=1, hls_config=cfg)
    assert cz_count(on) == 15 < cz_count(stock)
    assert max_dev(unitary(on).data, unitary(stock).data) < 1e-6 or unitary(on).equiv(unitary(stock), atol=1e-6)


def test_mcx4_with_spare_qubit_same_as_stock():
    qc = mcx_circuit(4, spare=1)
    stock = transpile(qc, basis_gates=BASIS, optimization_level=3, seed_transpiler=1)
    plug = transpile(qc, basis_gates=BASIS, optimization_level=3, seed_transpiler=1, hls_config=MCX_CFG)
    assert cz_count(plug) == cz_count(stock) == 18


def test_mcx4_with_dirty_qubit_same_as_stock():
    qc = QuantumCircuit(6)
    qc.h(5)  # makes the spare qubit dirty
    qc.mcx(list(range(4)), 4)
    stock = transpile(qc, basis_gates=BASIS, optimization_level=3, seed_transpiler=1)
    plug = transpile(qc, basis_gates=BASIS, optimization_level=3, seed_transpiler=1, hls_config=MCX_CFG)
    assert cz_count(plug) == cz_count(stock)


# ---------------------------------------------------------------- the plugins decline
CLEAN0 = {"num_clean_ancillas": 0, "num_dirty_ancillas": 0}


@pytest.mark.parametrize("k", [1, 2, 3, 6, 7])
def test_mcx_declines_outside_4_and_5(k):
    assert ParlineMCX().run(MCXGate(k), **CLEAN0) is None


@pytest.mark.parametrize("opts", [
    {"num_clean_ancillas": 1, "num_dirty_ancillas": 0},
    {"num_clean_ancillas": 0, "num_dirty_ancillas": 1},
    {"num_clean_ancillas": 2, "num_dirty_ancillas": 3},
    {},
])
@pytest.mark.parametrize("k", [4, 5])
def test_mcx_declines_with_ancillas(k, opts):
    assert ParlineMCX().run(MCXGate(k), **opts) is None


def test_mcx_declines_other_ctrl_state():
    assert ParlineMCX().run(MCXGate(4, ctrl_state=0b0111), **CLEAN0) is None


@pytest.mark.parametrize("k", [4, 5])
def test_mcx_substitutes_without_ancillas_and_is_not_wider(k):
    out = ParlineMCX().run(MCXGate(k), **CLEAN0)
    assert out is not None and out.num_qubits == k + 1
    assert max_dev(Operator(out).data, Operator(MCXGate(k)).data) < 1e-9


def test_adder_declines():
    p = ParlineModularAdder()
    assert p.run(ModularAdderGate(3), **CLEAN0) is None
    assert p.run(ModularAdderGate(3), allow_approximate=False) is None
    for n in (5, 6, 8):
        assert p.run(ModularAdderGate(n), allow_approximate=True) is None
    for n in (1, 2, 4):
        out = p.run(ModularAdderGate(n))
        assert out.num_qubits == 2 * n
        assert max_dev(Operator(out).data, Operator(ModularAdderGate(n)).data) < 1e-9
    out3 = p.run(ModularAdderGate(3), allow_approximate=True)
    assert max_dev(Operator(out3).data, Operator(ModularAdderGate(3)).data) < 1e-6


def test_plugins_ignore_other_gates():
    assert ParlineMCX().run(QuantumCircuit(2).to_gate()) is None
    assert ParlineModularAdder().run(MCXGate(4)) is None


def test_no_network_modules_imported():
    for name in ("socket", "urllib.request", "http.client", "requests"):
        src = pathlib.Path(parline_qiskit.__file__).parent
        for f in src.glob("*.py"):
            assert f"import {name}" not in f.read_text()
