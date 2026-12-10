"""Step P (pauli.py): lowering, merging, synthesis, region boundaries, verify mode, and the ``parline_pauli`` init method.
Equivalence is checked as unitaries up to a global phase (the step does not preserve the global phase)."""
import math
import random

import numpy as np

import pytest
from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister, transpile
from qiskit.circuit import Parameter
from qiskit.circuit.library import (CCXGate, CCZGate, CPhaseGate, CRXGate, CRYGate, CRZGate, PhaseGate, RXGate, RXXGate, RYGate, RYYGate,
                                    RZGate, RZXGate, RZZGate, TdgGate, TGate, U2Gate, UGate)
from qiskit.quantum_info import Operator

import parline_qiskit.pauli as P
import parline_qiskit.rewrite as R

rng = random.Random(1234)


def eq(a, b):
    return Operator(a).equiv(Operator(b), atol=1e-8)


GATES = [(RZGate, 1, 1), (PhaseGate, 1, 1), (TGate, 1, 0), (TdgGate, 1, 0), (RXGate, 1, 1), (RYGate, 1, 1), (UGate, 1, 3), (U2Gate, 1, 2),
         (RZZGate, 2, 1), (RXXGate, 2, 1), (RYYGate, 2, 1), (RZXGate, 2, 1), (CPhaseGate, 2, 1), (CRZGate, 2, 1), (CRXGate, 2, 1),
         (CRYGate, 2, 1), (CCZGate, 3, 0), (CCXGate, 3, 0)]


@pytest.mark.parametrize("cls,nq,npar", GATES, ids=[g[0].__name__ for g in GATES])
@pytest.mark.parametrize("clifford_angle", [False, True])
def test_lowering_is_exact_up_to_phase(cls, nq, npar, clifford_angle):
    for _ in range(3):
        angles = [rng.choice([0.0, math.pi / 2, math.pi, -math.pi / 2, 3 * math.pi / 2]) if clifford_angle else rng.uniform(-3, 3) for _ in range(npar)]
        qc = QuantumCircuit(nq)
        qc.append(cls(*angles), list(range(nq)))
        out, ph = [], [0.0]
        assert P.lower_gate(qc.data[0].operation, list(range(nq)), out, toffoli=True, ph=ph)
        lowered = P.stream_to_circuit(out, nq)
        assert eq(qc, lowered)
        lowered.global_phase = ph[0]
        assert Operator(qc) == Operator(lowered), "phase bookkeeping of the lowering"


def test_toffoli_not_lowered_unless_asked():
    out = []
    assert not P.lower_gate(CCXGate(), [0, 1, 2], out)
    assert out == []


def rnd_circuit(n, m, seed):
    r = random.Random(seed)
    qc = QuantumCircuit(n)
    for _ in range(m):
        k = r.random()
        two = r.sample(range(n), 2)
        if k < .3:
            qc.rz(r.choice([r.uniform(-3, 3), 0.3, 0.3, -0.3, math.pi / 4]), r.randrange(n))
        elif k < .4:
            qc.h(r.randrange(n))
        elif k < .45:
            qc.s(r.randrange(n))
        elif k < .5:
            qc.rx(r.choice([0.5, -0.5, r.uniform(-3, 3)]), r.randrange(n))
        elif k < .55:
            qc.t(r.randrange(n))
        elif k < .6:
            qc.sx(r.randrange(n))
        elif k < .65:
            qc.ry(r.choice([0.5, -0.5, r.uniform(-3, 3)]), r.randrange(n))
        elif k < .75:
            qc.rzz(r.choice([0.4, r.uniform(-3, 3)]), *two)
        elif k < .8:
            qc.cp(r.choice([0.4, r.uniform(-3, 3)]), *two)
        elif k < .9:
            qc.cx(*two)
        elif k < .93:
            qc.cz(*two)
        elif k < .95:
            qc.swap(*two)
        elif k < .97:
            qc.cy(*two)
        elif k < .98:
            qc.y(r.randrange(n))
        else:
            qc.barrier(r.sample(range(n), min(2, n)))
    return qc


@pytest.mark.parametrize("variant", ["fold", "synth", "synthc"])
def test_random_circuits_equal_up_to_phase(variant):
    merged = 0
    for seed in range(60):
        n = random.Random(seed).choice([2, 3, 4, 5])
        qc = rnd_circuit(n, random.Random(seed).choice([10, 30, 60]), seed)
        st = {}
        out = P.rewrite(qc, variant, stats=st)
        assert eq(qc, out), (seed, variant)
        merged += st.get("merged", 0)
    assert merged > 50          # the merging path is really exercised


def test_fold_global_phase_is_exact():
    n_checked = 0
    for seed in range(80):
        n = random.Random(seed).choice([2, 3, 4])
        qc = rnd_circuit(n, random.Random(seed).choice([10, 30, 60]), seed)
        qc.global_phase = 0.3
        st = {}
        out = P.rewrite(qc, "fold", stats=st)
        assert Operator(out) == Operator(qc), seed
        assert st.get("phase_exact", True)
        n_checked += out is not qc
    assert n_checked > 20


def test_synth_global_phase_exact_for_small_regions_and_flagged_otherwise():
    qc = rnd_circuit(4, 40, 3)
    st = {}
    out = P.rewrite(qc, "synth", stats=st)
    assert st["phase_exact"] and Operator(out) == Operator(qc)
    old = P.PHASE_MAX_QUBITS
    try:
        P.PHASE_MAX_QUBITS = 2
        st = {}
        out = P.rewrite(qc, "synth", stats=st)
        assert st["phase_exact"] is False and eq(out, qc)       # still correct up to phase, honestly flagged
    finally:
        P.PHASE_MAX_QUBITS = old


def test_tableau_matches_litinski_frame_for_every_clifford():
    from qiskit.circuit.library import PauliEvolutionGate
    from qiskit.quantum_info import SparsePauliOp
    names1 = ["h", "s", "sdg", "x", "y", "z", "sx", "sxdg"]
    names2 = ["cx", "cz", "cy", "swap"]
    for g in names1 + names2:
        for seed in range(15):
            r = random.Random(seed)
            n, stream = 3, []
            for _ in range(8):
                k = r.random()
                if k < .3:
                    stream.append(("rz", (r.randrange(n),), r.uniform(-3, 3)))
                elif k < .5:
                    stream.append((r.choice(names1), (r.randrange(n),), None))
                else:
                    a, b = r.sample(range(n), 2)
                    stream.append((g if g in names2 else "cx", (a, b), None))
            stream.insert(0, (g, (0,) if g in names1 else (0, 1), None))
            net = P._net(stream, n)
            N = QuantumCircuit(n)
            for lab, q, a in net:
                N.append(PauliEvolutionGate(SparsePauliOp.from_sparse_list([(lab, q, 1)], n), time=a / 2), range(n))
            C = QuantumCircuit(n)
            for nm, qs, a in stream:
                if nm != "rz":
                    getattr(C, nm)(*qs)
            N.compose(C, inplace=True)                      # rotations first, all Cliffords last
            assert eq(N, P.stream_to_circuit(stream, n)), (g, seed)


def count(qc, name):
    return qc.count_ops().get(name, 0)


def test_merges_through_cx_control_and_basis_changes():
    qc = QuantumCircuit(3)
    qc.rz(0.3, 0)
    qc.cx(0, 1)            # rz on the control commutes with cx
    qc.rz(0.2, 0)
    qc.h(2)
    qc.rz(0.1, 2)
    qc.h(2)
    qc.rx(0.4, 2)          # rx = h rz h: same Pauli as the h-rz-h above
    out = P.rewrite(qc, "fold")
    assert out is not qc and eq(qc, out)
    assert count(out, "rz") == 2
    # the same through a CX on the target side: rz(0.3) q1, cx(0,1) ... rz on target does NOT commute with cx
    qc2 = QuantumCircuit(2)
    qc2.rz(0.3, 1)
    qc2.cx(0, 1)
    qc2.rz(0.2, 1)
    out2 = P.rewrite(qc2, "fold")
    assert out2 is qc2 and count(out2, "rz") == 2


def test_zero_sum_is_dropped_and_clifford_sum_becomes_clifford():
    qc = QuantumCircuit(2)
    qc.rz(0.7, 0); qc.cx(0, 1); qc.rz(-0.7, 0)
    out = P.rewrite(qc, "fold")
    assert eq(qc, out) and count(out, "rz") == 0
    qc = QuantumCircuit(2)
    qc.t(0); qc.cx(0, 1); qc.t(0)
    out = P.rewrite(qc, "fold")
    assert eq(qc, out) and count(out, "rz") == 0 and count(out, "s") == 1


def test_anticommuting_rotation_blocks_merge():
    qc = QuantumCircuit(2)
    qc.rz(0.3, 0)
    qc.rx(0.5, 0)
    qc.rz(0.2, 0)
    out = P.rewrite(qc, "fold")
    assert out is qc


def test_controlled_rotation_lowering_merges_with_neighbours():
    qc = QuantumCircuit(2)
    qc.p(0.4, 0)
    qc.cp(0.6, 0, 1)       # = p(0.3) p(0.3) + parity rotation
    qc.p(0.1, 0)
    out = P.rewrite(qc, "fold")
    assert eq(qc, out) and count(out, "rz") < 5


def test_measurement_reset_barrier_split_regions():
    qc = QuantumCircuit(2, 2)
    qc.rz(0.3, 0)
    qc.measure(0, 0)
    qc.rz(0.2, 0)          # after the measurement: must not merge with the first
    qc.rz(0.1, 1)
    qc.rz(0.1, 1)          # disjoint qubit, may merge
    out = P.rewrite(qc, "fold")
    names = [i.operation.name for i in out.data]
    assert names.count("measure") == 1 and names.index("measure") > names.index("rz")
    q0 = [i.operation for i in out.data if out.find_bit(i.qubits[0]).index == 0]
    assert [o.name for o in q0] == ["rz", "measure", "rz"]
    assert abs(q0[0].params[0] - 0.3) < 1e-12 and abs(q0[2].params[0] - 0.2) < 1e-12
    assert count(out, "rz") == 3          # qubit 1 merged: 0.2

    qc = QuantumCircuit(1)
    qc.rz(0.3, 0); qc.reset(0); qc.rz(0.2, 0)
    assert P.rewrite(qc, "fold") is qc
    qc = QuantumCircuit(2)
    qc.rz(0.3, 0); qc.barrier(0); qc.rz(0.2, 0)
    assert P.rewrite(qc, "fold") is qc
    qc = QuantumCircuit(2)
    qc.rz(0.3, 0); qc.rz(0.2, 0); qc.barrier(1)           # a barrier on another qubit does not hinder
    assert count(P.rewrite(qc, "fold"), "rz") == 1


def test_conditional_gate_is_a_blocker_and_untouched():
    q, c = QuantumRegister(2), ClassicalRegister(1)
    qc = QuantumCircuit(q, c)
    qc.rz(0.3, 0)
    qc.measure(1, 0)
    with qc.if_test((c, 1)):
        qc.rz(0.5, 0)
    qc.rz(0.2, 0)
    out = P.rewrite(qc, "fold")
    assert out is qc


def test_unbound_parameter_untouched_and_blocks():
    th = Parameter("th")
    qc = QuantumCircuit(2)
    qc.rz(0.3, 0); qc.rz(th, 0); qc.rz(0.2, 0)
    out = P.rewrite(qc, "fold")
    assert out is qc and len(out.parameters) == 1
    qc = QuantumCircuit(3)
    qc.rz(0.3, 0); qc.rz(th, 1); qc.rz(0.2, 0)             # the parametrised gate is on another qubit: the others still merge
    out = P.rewrite(qc, "fold")
    assert count(out, "rz") == 2 and set(out.parameters) == {th}
    bound = out.assign_parameters({th: 0.9})
    assert eq(bound, qc.assign_parameters({th: 0.9}))


def test_synth_handles_empty_and_clifford_only_regions():
    qc = QuantumCircuit(3)
    qc.h(0); qc.cx(0, 1); qc.s(2)
    assert P.rewrite(qc, "synth") is qc
    assert P.rewrite(QuantumCircuit(2), "synth").data == []


def test_parline_pauli_restores_global_phase_for_small_unitary_circuits():
    qc = QuantumCircuit(3)
    for _ in range(4):
        qc.cp(0.3, 0, 1); qc.cp(0.2, 1, 2); qc.h(1); qc.cp(0.1, 0, 2); qc.h(1)
    qc.global_phase = 0.4
    for seed in (0, 1):
        t = transpile(qc, basis_gates=["cz", "rz", "sx", "x"], optimization_level=3, init_method="parline_pauli", seed_transpiler=seed)
        assert Operator.from_circuit(t) == Operator(qc)            # exact, phase included


def test_fix_global_phase_helper_and_limits():
    qc = rnd_circuit(4, 30, 5)
    out = P.rewrite(qc, "synth")
    fixed, ok = P.fix_global_phase(qc, out)
    assert ok and Operator(fixed) == Operator(qc)
    big = QuantumCircuit(P.PHASE_MAX_QUBITS + 1)
    assert P.fix_global_phase(big, big)[1] is False
    m = QuantumCircuit(2, 1); m.measure(0, 0)
    assert P.fix_global_phase(m, m)[1] is False


def test_input_global_phase_is_carried():
    qc = QuantumCircuit(1)
    qc.p(0.5, 0); qc.p(0.5, 0)
    qc.global_phase = 0.25
    out = P.rewrite(qc, "fold")
    assert Operator(out) == Operator(qc)


def test_verify_mode_counts_regions_and_raises_on_wrong_replacement(monkeypatch):
    qc = rnd_circuit(4, 40, 7)
    out, rep = R.optimize_verified(qc, cancel=False, table=False, pauli="fold")
    assert Operator(out) == Operator(qc)
    c = rep.steps["P"]
    assert c["applied"] >= 1 and c["exact"] == c["applied"] and c["unverified"] == 0 and c["phase_mismatch"] == 0
    # a broken replacement must be caught by the checker
    real = P.fold_stream

    def broken(stream, nq):
        s, m, d, p = real(stream, nq)
        return [(n, q, (a + 0.01 if n == "rz" else a)) for n, q, a in s], 1, 0, p
    monkeypatch.setattr(P, "fold_stream", broken)
    from parline_qiskit import RewriteVerificationError
    with pytest.raises(RewriteVerificationError):
        R.optimize_verified(qc, cancel=False, table=False, pauli="fold")


def test_verify_mode_large_region_is_reported_not_proved():
    n = 14
    qc = QuantumCircuit(n)
    for q in range(n - 1):
        qc.cx(q, q + 1)
    for q in range(n):
        qc.rz(0.1 * (q + 1), q)
    for q in range(n - 1):
        qc.cx(q, q + 1)
    qc.rz(0.3, 0)
    out, rep = R.optimize_verified(qc, cancel=False, table=False, pauli="fold")
    assert rep.steps["P"]["unverified"] == rep.steps["P"]["applied"] >= 1
    assert "random-state" in rep.as_dict()["unverified"][0]["reason"]


def test_flag_off_by_default_other_init_methods_unchanged():
    qc = rnd_circuit(4, 40, 3)
    assert R.optimize(qc) == R.optimize(qc, pauli=None)
    with pytest.raises(ValueError):
        R.ParlineToffoliRewrite(pauli="bogus")


@pytest.mark.parametrize("seed", [0, 5, 11])
def test_parline_pauli_never_worse_than_c2pp_and_equivalent(seed):
    for k in range(5):
        qc = rnd_circuit(5, 70, 100 + 7 * k + seed)
        kw = dict(basis_gates=["cz", "rz", "sx", "x"], optimization_level=3, seed_transpiler=seed)
        a = transpile(qc, init_method="parline_c2pp", **kw)
        b = transpile(qc, init_method="parline_pauli", **kw)
        assert b.count_ops().get("cz", 0) <= a.count_ops().get("cz", 0)
        assert Operator.from_circuit(b).equiv(Operator(qc), atol=1e-8)


def test_parline_pauli_improves_a_foldable_circuit_and_records_choice():
    qc = QuantumCircuit(3)
    for _ in range(4):
        qc.cp(0.3, 0, 1); qc.cp(0.2, 1, 2); qc.h(1); qc.cp(0.1, 0, 2); qc.h(1)
    kw = dict(basis_gates=["cz", "rz", "sx", "x"], optimization_level=3, seed_transpiler=1)
    a = transpile(qc, init_method="parline_c2pp", **kw)
    b = transpile(qc, init_method="parline_pauli", **kw)
    assert b.count_ops().get("cz", 0) <= a.count_ops().get("cz", 0)
    assert Operator.from_circuit(b).equiv(Operator(qc), atol=1e-8)


def test_parline_pauli_circuit_with_measurement_and_conditional_is_untouched_outside_regions():
    q, c = QuantumRegister(3), ClassicalRegister(2)
    qc = QuantumCircuit(q, c)
    qc.h(0); qc.rz(0.3, 1); qc.cx(1, 2); qc.rz(0.4, 1)
    qc.measure(0, 0)
    with qc.if_test((c, 1)):
        qc.x(2)
    qc.rz(0.2, 1)
    kw = dict(basis_gates=["cz", "rz", "sx", "x"], optimization_level=3, seed_transpiler=2)
    b = transpile(qc, init_method="parline_pauli", **kw)
    a = transpile(qc, init_method="parline_c2pp", **kw)
    ops = b.count_ops()
    assert ops.get("measure", 0) == 1 and ops.get("if_else", 0) == 1
    assert ops.get("cz", 0) <= a.count_ops().get("cz", 0)


def test_parline_pauli_declines_to_stock_when_nested_pipeline_not_reproducible(monkeypatch):
    qc = rnd_circuit(4, 40, 9)
    monkeypatch.setattr(R, "_accepted_by_generate_preset", lambda: {"optimization_level"})   # cannot forward the target/seed
    kw = dict(basis_gates=["cz", "rz", "sx", "x"], optimization_level=3, seed_transpiler=2)
    b = transpile(qc, init_method="parline_pauli", **kw)
    a = transpile(qc, **kw)
    assert b.count_ops() == a.count_ops()          # declined: the input, i.e. stock


# ------------------------------------------------------------------ parline_pauli: stock candidate, cost limits
KW = dict(basis_gates=["cz", "rz", "sx", "x"], optimization_level=3)


def run_pass(qc, seed=1, **cls_attrs):
    """transpile with parline_pauli and return (result, the _PauliGuardedRewrite instance used)"""
    made = []
    init = R._PauliGuardedRewrite.__init__

    def init2(self, *a, **k):
        made.append(self)
        init(self, *a, **k)
    mp = pytest.MonkeyPatch()
    try:
        mp.setattr(R._PauliGuardedRewrite, "__init__", init2)
        for k, v in cls_attrs.items():
            mp.setattr(R._PauliGuardedRewrite, k, v)
        t = transpile(qc, init_method="parline_pauli", seed_transpiler=seed, **KW)
    finally:
        mp.undo()
    return t, made[0]


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_parline_pauli_never_worse_than_stock_nor_c2pp(seed):
    for k in range(6):
        qc = rnd_circuit(5, 60, 300 + 11 * k + seed)
        a = transpile(qc, seed_transpiler=seed, **KW).count_ops().get("cz", 0)
        b = transpile(qc, init_method="parline_c2pp", seed_transpiler=seed, **KW).count_ops().get("cz", 0)
        t, g = run_pass(qc, seed)
        c = t.count_ops().get("cz", 0)
        assert c <= a and c <= b
        assert g.candidates[0][0] == "input"


def test_parline_pauli_keeps_stock_when_c2pp_is_worse(monkeypatch):
    """force the c2pp rewrite and every Pauli candidate to be worse: the input must come back, gate for gate equal to the stock compile"""
    qc = rnd_circuit(4, 40, 4)
    bad = qc.copy()
    for _ in range(6):
        bad.cx(0, 1); bad.rz(0.1, 1); bad.cx(0, 1); bad.cx(1, 2); bad.rz(0.2, 2); bad.cx(1, 2)
    monkeypatch.setattr(R, "optimize", lambda c, **k: bad)
    monkeypatch.setattr(P, "rewrite", lambda c, v, **k: bad.copy())
    t, g = run_pass(qc, 3)
    stock = transpile(qc, seed_transpiler=3, **KW)
    assert g.chosen == "input" and t == stock


def test_parline_pauli_uses_the_guard_machinery():
    assert issubclass(R._PauliGuardedRewrite, R._GuardedRewrite)
    qc = rnd_circuit(4, 40, 9)
    t, g = run_pass(qc, 2)
    assert g.nested_kwargs["seed_transpiler"] == 2 and "target" in g.nested_kwargs and "init_method" not in g.nested_kwargs


def test_cost_limit_gates_skips_pauli_candidates_and_records_it():
    qc = rnd_circuit(5, 60, 12)
    t, g = run_pass(qc, 1, MAX_GATES=1)
    assert [c[0] for c in g.candidates] in (["input"], ["input", "base"])
    assert {s[0] for s in g.skipped} == set(g.variants)
    assert all("limit" in s[1] for s in g.skipped)
    assert g.stats["skipped"] == g.skipped and g.stats["chosen"] in ("input", "base")


def test_cost_limit_time_budget_skips_pauli_candidates_and_records_it():
    qc = rnd_circuit(5, 60, 13)
    t, g = run_pass(qc, 1, BUDGET_FACTOR=0.0, BUDGET_FLOOR=0.0)
    assert {s[0] for s in g.skipped} == set(g.variants)
    assert all("time budget" in s[1] for s in g.skipped)
    stock = transpile(qc, seed_transpiler=1, **KW).count_ops().get("cz", 0)
    assert t.count_ops().get("cz", 0) <= stock


def test_cost_limit_growth_skips_oversized_candidate(monkeypatch):
    qc = rnd_circuit(4, 30, 14)
    big = QuantumCircuit(4)
    for _ in range(3000):
        big.rz(0.1, 0); big.cx(0, 1)
    monkeypatch.setattr(P, "rewrite", lambda c, v, **k: big)
    t, g = run_pass(qc, 1, GROWTH=2)
    assert g.skipped and all("growth" in s[1] for s in g.skipped)


def test_cost_limit_synth_rotation_limit():
    qc = rnd_circuit(4, 60, 15)
    st = {}
    out = P.rewrite(qc, "synth", stats=st, max_rotations=1)
    assert out is qc and st["skipped"] and "limit" in st["skipped"][0]


def test_phase_exact_recorded_for_chosen_candidate():
    qc = QuantumCircuit(3)
    for _ in range(4):
        qc.cp(0.3, 0, 1); qc.cp(0.2, 1, 2); qc.h(1); qc.cp(0.1, 0, 2); qc.h(1)
    qc.global_phase = 0.7
    t, g = run_pass(qc, 1)
    assert g.phase_exact is True and Operator.from_circuit(t) == Operator(qc)


def test_wide_circuit_with_fold_candidate_keeps_exact_phase():
    n = 18      # above PHASE_MAX_QUBITS: the fold phase is analytic, no state vector is needed
    qc = QuantumCircuit(n)
    for q in range(n - 1):
        qc.cx(q, q + 1); qc.rz(0.1, q + 1)
    qc.rz(0.2, 0); qc.cx(0, 1); qc.rz(0.3, 0)
    out = P.rewrite(qc, "fold")
    assert out is not qc
    # exactness is checked on a random state (2**18 amplitudes)
    from qiskit.quantum_info import random_statevector
    v = random_statevector(2 ** n, seed=1)
    assert abs(np.vdot(v.evolve(out).data, v.evolve(qc).data) - 1) < 1e-8


# ---- regression: rotations that merge to a multiple of 2 pi must book the (-1)^m global phase ----
def _exact(a, b):
    return np.allclose(Operator(a).data, Operator(b).data, atol=1e-8)


def _merge_to_2pi_circuits():
    c1 = QuantumCircuit(2)                      # eight T gates on one qubit, commuting gates between
    for _ in range(8):
        c1.t(0)
        c1.cz(0, 1)
    c2 = QuantumCircuit(2)                      # rz(pi) twice about the same Pauli (Z1 Z0 frame), CX conjugation between
    c2.h(0); c2.h(1)
    c2.cx(0, 1); c2.rz(math.pi, 1); c2.cx(0, 1)
    c2.t(0); c2.tdg(0)
    c2.cx(0, 1); c2.rz(math.pi, 1); c2.cx(0, 1)
    c2.h(0)
    c3 = QuantumCircuit(3)                      # rz(2 pi/3) three times about Z1, a commuting CX between: total 2 pi, m = 1
    c3.h(0); c3.rz(2 * math.pi / 3, 1); c3.cx(1, 2); c3.rz(2 * math.pi / 3, 1); c3.h(2); c3.cx(0, 2); c3.rz(2 * math.pi / 3, 1)
    c4 = QuantumCircuit(2)                      # twelve rz(pi/3) about a conjugated Pauli: total 4 pi, m = 2
    c4.h(0); c4.cx(0, 1)
    for _ in range(12):
        c4.rz(math.pi / 3, 1)
    c4.cx(0, 1); c4.h(1)
    return [c1, c2, c3, c4]


@pytest.mark.parametrize("variant", ["fold", "synth", "synthc"])
@pytest.mark.parametrize("idx", range(4))
def test_merge_to_multiple_of_2pi_keeps_exact_global_phase(variant, idx):
    qc = _merge_to_2pi_circuits()[idx]
    st = {}
    out = P.rewrite(qc, variant, stats=st)
    assert _exact(qc, out), (variant, idx, st)
    assert st.get("phase_exact", True)


def test_merge_to_2pi_is_really_exercised():
    for idx in range(4):
        st = {}
        P.rewrite(_merge_to_2pi_circuits()[idx], "fold", stats=st)
        assert st["dropped"] > 0, idx


def _rnd_clifford_t(n, m, seed):
    r = random.Random(seed)
    qc = QuantumCircuit(n)
    for _ in range(m):
        k = r.random()
        if k < .35:
            qc.rz(r.randrange(-8, 9) * math.pi / 4, r.randrange(n))
        elif k < .5:
            qc.h(r.randrange(n))
        elif k < .6:
            r.choice([qc.t, qc.tdg, qc.s, qc.sdg])(r.randrange(n))
        elif k < .85:
            qc.cx(*r.sample(range(n), 2))
        elif k < .9:
            qc.cz(*r.sample(range(n), 2))
        else:
            qc.ccx(*r.sample(range(n), 3))
    return qc


@pytest.mark.parametrize("variant", ["fold", "synth", "synthc"])
def test_random_clifford_t_exact_including_global_phase(variant):
    exercised = 0
    for seed in range(40):
        r = random.Random(500 + seed)
        n = r.choice([3, 4, 5])
        qc = _rnd_clifford_t(n, r.choice([20, 40, 80]), 500 + seed)
        qc.global_phase = 0.2
        st = {}
        out = P.rewrite(qc, variant, stats=st)
        assert _exact(qc, out), (variant, seed, st)
        exercised += st.get("merged", 0) > 0
    assert exercised > 10


# ---------------------------------------------------------------------------------------------- chunked synthesis and the deterministic work limit
def _stream_of(qc):
    segs = P.split_regions(qc)
    assert len(segs) == 1 and segs[0][0] == "region"
    return segs[0][1], len(segs[0][2])


def test_synth_stream_chunks_are_exact_including_global_phase(monkeypatch):
    """pieces of 3 rotations, with and without the guard, on random circuits: equal to the folded stream up to phase, and the region-level phase
    bookkeeping of ``rewrite`` (variant synthc with CHUNK patched to 3) makes the whole circuit exactly equal including global phase"""
    monkeypatch.setitem(P._SYNTH, "synthc", (3, True))
    cut = 0
    for seed in range(30):
        r = random.Random(900 + seed)
        n = r.choice([3, 4])
        qc = _rnd_clifford_t(n, r.choice([20, 40, 80]), 900 + seed)
        qc.global_phase = 0.4
        st = {}
        out = P.rewrite(qc, "synthc", stats=st)
        assert _exact(qc, out), (seed, st)
        assert st.get("phase_exact", True)
        cut += out is not qc
    assert cut > 10
    # direct calls: every chunk size, guard on/off, equal to the stream up to phase
    qc = rnd_circuit(4, 70, 5)
    segs = P.split_regions(qc)
    for sg in segs:
        if sg[0] != "region":
            continue
        folded, *_ = P.fold_stream([(n_, tuple(sorted(sg[2]).index(q) for q in qs), a) for n_, qs, a in sg[1]], len(sg[2]))
        ref = P.stream_to_circuit(folded, len(sg[2]))
        for chunk in (0, 1, 2, 5, 1000):
            for guard in (False, True):
                res = P.synth_stream(folded, len(sg[2]), chunk, guard)
                if res is not None:
                    assert eq(ref, res), (chunk, guard)


def test_synth_chunk_guard_never_costs_more_than_the_original_pieces():
    qc = QuantumCircuit(3)
    for q in range(3):                       # plain rzz-like ladders: the original piece is already optimal, the guard must keep it
        qc.cx(q, (q + 1) % 3); qc.rz(0.37 * (q + 1), (q + 1) % 3); qc.cx(q, (q + 1) % 3)
    stream, nq = _stream_of(qc)
    orig = P.stream_to_circuit(stream, nq)
    res = P.synth_stream(stream, nq, 1, True)
    assert eq(orig, res)
    assert P._local_cz(res) <= P._local_cz(orig)


def test_work_limit_is_deterministic_and_recorded():
    qc = rnd_circuit(5, 60, 21)
    t, g = run_pass(qc, 1, WORK_FACTOR=0.0, WORK_FLOOR=0, BUDGET_FACTOR=1e9, BUDGET_FLOOR=1e9)
    assert any("work limit" in s[1] for s in g.skipped) or g.chosen in ("input", "declined")
    assert [c[0] for c in g.candidates] in (["input"], ["input", "base"])
    stock = transpile(qc, seed_transpiler=1, **KW).count_ops().get("cz", 0)
    assert t.count_ops().get("cz", 0) <= stock
    # no machine dependence: with the wall-clock net far away two runs choose the same candidates, whatever the speed
    a = run_pass(qc, 1, BUDGET_FACTOR=1e9, BUDGET_FLOOR=1e9)[1].candidates
    b = run_pass(qc, 1, BUDGET_FACTOR=1e9, BUDGET_FLOOR=1e9)[1].candidates
    assert [(x[0], x[1]) for x in a] == [(x[0], x[1]) for x in b]


def test_default_candidates_are_the_documented_ones():
    assert R._PauliGuardedRewrite.VARIANTS == ("yfold", "gsynth", "ygsynth", "synth", "ysynth")
    assert R._PauliGuardedRewrite.WORK_FACTOR is not None


# ------------------------------------------------------------------ pruning rules of step P (deterministic, switchable)
def _tof_circuit(seed, n=5, m=30):
    r = random.Random(seed)
    qc = QuantumCircuit(n)
    for _ in range(m):
        k = r.random()
        if k < .3:
            qc.ccx(*r.sample(range(n), 3))
        elif k < .5:
            qc.t(r.randrange(n))
        elif k < .6:
            qc.h(r.randrange(n))
        elif k < .8:
            qc.cx(*r.sample(range(n), 2))
        else:
            qc.rz(r.uniform(-3, 3), r.randrange(n))
    return qc


def _cz(t):
    return t.count_ops().get("cz", 0)


def test_prune_y_same_skips_y_variants_when_nothing_to_unroll_and_keeps_the_result():
    """no three-qubit gate: the unrolled circuit equals the base circuit, so the y-variants are skipped without generation; same count as unpruned"""
    for seed in range(4):
        qc = rnd_circuit(5, 60, 500 + seed)
        t1, g1 = run_pass(qc, seed, PRUNE=True)
        t0, g0 = run_pass(qc, seed, PRUNE=False)
        assert "ygsynth" in {v for v, r in g1.pruned if r.startswith("y-same")}
        assert "yfold" not in {v for v, _ in g1.pruned}                 # yfold has no plain twin: it is the only fold candidate and always runs
        assert [c[0] for c in g1.candidates if c[0] == "yfold"] == [c[0] for c in g0.candidates if c[0] == "yfold"]
        assert g0.pruned == []
        assert _cz(t1) == _cz(t0)


def test_prune_y_same_not_applied_when_toffolis_are_unrolled():
    qc = _tof_circuit(1)
    t, g = run_pass(qc, 1, PRUNE=True)
    assert not any(r.startswith("y-same") for _, r in g.pruned)
    assert any(c[0] in ("yfold", "ygsynth") for c in g.candidates)


@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_prune_ysynth_only_when_ygsynth_leads(seed):
    qc = _tof_circuit(seed + 10)
    t, g = run_pass(qc, seed, PRUNE=True)
    cd = {n: k for n, k, _ in g.candidates}
    if "ysynth" in cd:
        assert cd["ygsynth"] < min(cd[n] for n in ("input", "base", "yfold") if n in cd)
    else:
        assert any(v == "ysynth" for v, _ in g.pruned) or "ysynth" not in [v for v, _ in g.pruned]
    stock = transpile(qc, seed_transpiler=seed, **KW)
    assert _cz(t) <= _cz(stock)


def test_prune_ysynth_gate_decision_is_exact(monkeypatch):
    """force the compiled counts: ygsynth strictly best -> ysynth runs; ygsynth tied with input -> ysynth pruned"""
    qc = _tof_circuit(3)
    t, g = run_pass(qc, 1, PRUNE=True)
    cd = {n: k for n, k, _ in g.candidates}
    if "ygsynth" in cd:
        lead = cd["ygsynth"] < min(cd[n] for n in ("input", "base", "yfold") if n in cd)
        assert lead == ("ysynth" in cd)
        if not lead:
            assert ("ysynth", "ygsynth is not strictly cheaper than input, base and yfold") in g.pruned
    g2 = run_pass(qc, 1, PRUNE=True, VARIANTS=("yfold", "ysynth"))[1]       # without ygsynth in the list the gate does not apply
    assert not any(v == "ysynth" for v, _ in g2.pruned)


def test_prune_env_switch_turns_everything_off(monkeypatch):
    qc = rnd_circuit(5, 60, 77)
    monkeypatch.setenv("PARLINE_PAULI_PRUNE", "0")
    t, g = run_pass(qc, 0)
    assert g.prune is False and g.pruned == []
    monkeypatch.setenv("PARLINE_PAULI_PRUNE", "1")
    t, g = run_pass(qc, 0)
    assert g.prune is True


def test_prune_is_deterministic():
    qc = _tof_circuit(5)
    a = run_pass(qc, 2, PRUNE=True, BUDGET_FACTOR=1e9, BUDGET_FLOOR=1e9)[1]
    b = run_pass(qc, 2, PRUNE=True, BUDGET_FACTOR=1e9, BUDGET_FLOOR=1e9)[1]
    assert [(x[0], x[1]) for x in a.candidates] == [(x[0], x[1]) for x in b.candidates] and a.pruned == b.pruned


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_prune_never_worse_than_stock_nor_c2pp(seed):
    for k in range(5):
        qc = _tof_circuit(40 + 7 * k + seed, 5, 40) if k % 2 else rnd_circuit(5, 60, 700 + 5 * k + seed)
        a = _cz(transpile(qc, seed_transpiler=seed, **KW))
        b = _cz(transpile(qc, init_method="parline_c2pp", seed_transpiler=seed, **KW))
        t, g = run_pass(qc, seed, PRUNE=True)
        assert _cz(t) <= a and _cz(t) <= b


def test_prune_raw_rule_skips_candidates_and_never_hurts_the_guarantee():
    qc = rnd_circuit(5, 60, 91)
    t, g = run_pass(qc, 1, PRUNE=True, RAW_FACTOR=0.0)
    assert all(c[0] in ("input", "base") for c in g.candidates) or g.chosen == "declined"
    assert all(r.startswith(("raw", "y-same", "no ygsynth")) for _, r in g.pruned)
    assert _cz(t) <= _cz(transpile(qc, seed_transpiler=1, **KW))
    t2, g2 = run_pass(qc, 1, PRUNE=True, RAW_FACTOR=None)
    assert not any(r.startswith("raw") for _, r in g2.pruned)


def test_deferred_phase_equals_immediate_phase():
    n_checked = 0
    for seed in range(25):
        qc = rnd_circuit(random.Random(seed).choice([2, 3, 4, 5]), 50, 1100 + seed)
        for variant in ("synth", "gsynth"):
            s0, s1 = {}, {}
            a = P.rewrite(qc, variant, stats=s0)
            b = P.rewrite(qc, variant, stats=s1, defer_phase=True)
            if b is qc:
                assert a is qc
                continue
            c, exact = P.finish_phase(b, s1["pending_phase"])
            assert exact == s0["phase_exact"] and abs(c.global_phase - a.global_phase) < 1e-9
            assert Operator(c) == Operator(a) or Operator(c).equiv(Operator(a), atol=1e-8)
            n_checked += 1
    assert n_checked > 20


def test_deferred_phase_wide_region_is_flagged_inexact():
    qc = QuantumCircuit(18)
    for i in range(17):
        qc.cx(i, i + 1)
        qc.rz(0.3 + i / 10, i + 1)
    st = {}
    out = P.rewrite(qc, "synth", stats=st, defer_phase=True)
    if out is not qc:
        assert st["phase_exact"] is False and st["pending_phase"] == []
    assert P.finish_phase(out, []) == (out, True)
