"""Every init method through the two real entry paths (``transpile`` and ``generate_preset_pass_manager(...).run``), on
all-to-all, on a coupling map and on a Target/backend, levels 1 to 3, seeded and unseeded.  The first version of the guard
raised a TypeError in every real ``transpile`` call because the tests built the stage by hand."""
import inspect

import pytest
from qiskit import QuantumCircuit, transpile
from qiskit.circuit.library import QFTGate
from qiskit.providers.fake_provider import GenericBackendV2
from qiskit.quantum_info import Operator
from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager

import parline_qiskit.rewrite as R

METHODS = ["parline", "parline_relphase", "parline_full", "parline_c2pp", "parline_max", "parline_guard"]
BASIS = ["cz", "rz", "sx", "x"]
LINE = [[0, 1], [1, 2], [2, 3], [3, 4]]


def circuit():
    qc = QuantumCircuit(5)
    qc.h(0)
    for _ in range(2):
        qc.ccx(0, 1, 2)
        qc.cx(2, 3)
        qc.ccx(0, 1, 2)          # an inverse pair across a cx: step A / B / C material
        qc.ccx(1, 2, 4)
    qc.t(3)
    qc.ccx(3, 4, 0)
    return qc


def layout_kwargs(kind):
    if kind == "a2a":
        return dict(basis_gates=BASIS)
    if kind == "cmap":
        return dict(basis_gates=BASIS, coupling_map=LINE)
    return dict(backend=GenericBackendV2(5, coupling_map=LINE, basis_gates=["cz", "rz", "sx", "x", "id"], seed=3))


def cz_count(t):
    return sum(v for k, v in t.count_ops().items() if k in ("cz", "cx", "ecr"))


def run_transpile(qc, init, kw, level, seed):
    return transpile(qc, optimization_level=level, seed_transpiler=seed, init_method=init, **kw)


def run_pm(qc, init, kw, level, seed):
    return generate_preset_pass_manager(level, seed_transpiler=seed, init_method=init, **kw).run(qc)


@pytest.mark.parametrize("entry", [run_transpile, run_pm], ids=["transpile", "pm"])
@pytest.mark.parametrize("seed", [11, None], ids=["seed", "noseed"])
@pytest.mark.parametrize("level", [1, 2, 3])
@pytest.mark.parametrize("layout", ["a2a", "cmap", "backend"])
@pytest.mark.parametrize("init", METHODS)
def test_every_init_method_every_entry(init, layout, level, seed, entry):
    qc, kw = circuit(), layout_kwargs(layout)
    t = entry(qc, init, kw, level, seed)
    assert Operator.from_circuit(t).equiv(Operator(qc)) or Operator.from_circuit(t) == Operator(qc)
    if seed is not None and init == "parline_guard":
        stock = entry(qc, None, kw, level, seed)
        assert cz_count(t) <= cz_count(stock)          # the documented guarantee, for this call


@pytest.fixture
def guards(monkeypatch):
    """Record every _GuardedRewrite instance and every call of its _inner()."""
    made, calls = [], []
    init = R._GuardedRewrite.__init__
    inner = R._GuardedRewrite._inner

    def init2(self, *a, **k):
        made.append(self)
        init(self, *a, **k)

    def inner2(self):
        pm = inner(self)
        calls.append((self, pm))
        return pm
    monkeypatch.setattr(R._GuardedRewrite, "__init__", init2)
    monkeypatch.setattr(R._GuardedRewrite, "_inner", inner2)
    return made, calls


@pytest.mark.parametrize("layout", ["a2a", "cmap", "backend"])
@pytest.mark.parametrize("level", [1, 2, 3])
def test_guard_nested_pipeline_matches_outer_call(guards, layout, level):
    made, calls = guards
    qc, kw = circuit(), layout_kwargs(layout)
    t = run_transpile(qc, "parline_guard", kw, level, 5)
    assert len(calls) == 1
    g, pm = calls[0]
    nk = g.nested_kwargs
    assert g.level == level
    allowed = set(inspect.signature(generate_preset_pass_manager).parameters)
    assert set(nk) <= allowed
    assert "instruction_durations" not in nk and "init_method" not in nk and "scheduling_method" not in nk
    assert nk["seed_transpiler"] == 5
    assert nk["qubits_initially_zero"] is True
    # no recursion: the nested init stage holds neither the guard nor the rewrite pass
    names = {type(p).__name__ for stage in ("init",) for p in _passes(getattr(pm, stage))}
    assert not names & {"_GuardedRewrite", "ParlineToffoliRewrite"}
    # fair: the nested compile of the input is the stock compile of the same call, gate for gate
    stock = run_transpile(qc, None, kw, level, 5)
    assert pm.run(qc) == stock
    # the guard result is the nested compile of whichever version it chose
    assert cz_count(t) <= cz_count(stock)


def _passes(pm):
    out = []

    def walk(x):
        if isinstance(x, (list, tuple)):
            for y in x:
                walk(y)
        elif hasattr(x, "passes"):
            walk(x.passes())
        elif isinstance(x, dict) and "passes" in x:
            walk(x["passes"])
        elif hasattr(x, "run"):
            out.append(x)
    walk(pm)
    return out


def test_guard_forwards_each_config_field_the_function_accepts(guards):
    made, calls = guards
    from qiskit.transpiler.passes.synthesis.high_level_synthesis import HLSConfig
    qc = circuit()
    hls = HLSConfig(mcx=["noaux_v24"])
    run_transpile(qc, "parline_guard", dict(basis_gates=BASIS, coupling_map=LINE, initial_layout=[4, 3, 2, 1, 0],
                                            layout_method="trivial", routing_method="basic", translation_method="translator",
                                            approximation_degree=0.99, hls_config=hls, unitary_synthesis_method="default"),
                  2, 3)
    nk = calls[0][0].nested_kwargs
    assert nk["initial_layout"] is not None and nk["layout_method"] == "trivial" and nk["routing_method"] == "basic"
    assert nk["translation_method"] == "translator" and nk["approximation_degree"] == 0.99 and nk["hls_config"] is hls
    assert nk["unitary_synthesis_method"] == "default" and "target" in nk and "coupling_map" not in nk


def test_guard_with_scheduling_method_and_durations_does_not_raise():
    t = transpile(circuit(), backend=GenericBackendV2(5, coupling_map=LINE, seed=3), optimization_level=2, seed_transpiler=1,
                  scheduling_method="alap", init_method="parline_guard")
    assert t.num_qubits >= 5


def test_guard_unseeded_uses_one_seed_for_both_nested_compilations(guards):
    made, calls = guards
    qc = circuit()
    run_transpile(qc, "parline_guard", layout_kwargs("cmap"), 3, None)
    assert len(calls) == 1                                  # one pipeline object, used for both versions
    g = calls[0][0]
    assert isinstance(g.nested_seed, int) and g.nested_kwargs["seed_transpiler"] == g.nested_seed
    # a second circuit through the same pass instance draws its own seed
    run_transpile(qc, "parline_guard", layout_kwargs("cmap"), 3, None)
    assert len(calls) == 2 and calls[0][0] is not calls[1][0]


def test_guard_signature_filter_drops_unknown_fields(monkeypatch):
    """If the installed Qiskit's function lacks a field (here: seed_transpiler), it is dropped instead of raising."""
    monkeypatch.setattr(R, "_accepted_by_generate_preset", lambda: {"optimization_level", "target", "basis_gates", "coupling_map"})
    cfg = type("C", (), dict(target=None, basis_gates=BASIS, coupling_map=None, seed_transpiler=3))()
    g = R._GuardedRewrite(cfg, 1, **R.ParlineGuardInitPassManager._kwargs)
    g._inner()
    assert set(g.nested_kwargs) == {"basis_gates", "coupling_map"}


def test_qft_gate_circuit_still_works_through_guard():
    qc = QuantumCircuit(4)
    qc.append(QFTGate(3), [0, 1, 2])
    qc.ccx(0, 1, 3)
    t = transpile(qc, basis_gates=BASIS, optimization_level=3, seed_transpiler=2, init_method="parline_guard")
    assert Operator.from_circuit(t).equiv(Operator(qc))
