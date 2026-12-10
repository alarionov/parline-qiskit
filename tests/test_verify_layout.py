"""Tests of verify mode (exact local window checks) and of the layout-aware behaviour (routed targets, whole-circuit guard)."""
import random

import numpy as np
import pytest
from qiskit import QuantumCircuit, transpile
from qiskit.circuit.library import CCXGate, RCCXGate, CXGate, CZGate
from qiskit.quantum_info import Operator
from qiskit.transpiler import CouplingMap, PassManagerConfig

from parline_qiskit import rewrite as rw
from parline_qiskit.rewrite import ParlineToffoliRewrite, optimize, optimize_verified
from parline_qiskit.verify import RewriteVerificationError, Verifier, _Model, verify_window

BASIS = ["cz", "rz", "sx", "x"]
FULL = dict(cancel=True, table=True, relative_phase=True, resynth=True, relphase_chain=True, phase_poly=True, pp_expand=True)


def rand_circuit(rng, n, depth):
    qc = QuantumCircuit(n)
    for _ in range(depth):
        r = rng.random()
        if r < 0.45:
            a, b, c = rng.sample(range(n), 3)
            qc.ccx(a, b, c)
        elif r < 0.65:
            qc.cx(*rng.sample(range(n), 2))
        elif r < 0.8:
            getattr(qc, rng.choice(["t", "tdg", "s", "z", "x", "h"]))(rng.randrange(n))
        elif r < 0.9:
            qc.cp(rng.choice([0.3, np.pi / 4, -1.1]), *rng.sample(range(n), 2))
        else:
            qc.ccz(*rng.sample(range(n), 3))
    return qc


def ladder(n):
    """Barenco-style V ladder of Toffolis on n qubits (C2 finds relative-phase chains in it)."""
    qc = QuantumCircuit(n)
    for k in range(n - 2):
        qc.ccx(k, k + 1, k + 2)
    for k in range(n - 4, -1, -1):
        qc.ccx(k, k + 1, k + 2)
    for k in range(n - 2):
        qc.ccx(k, k + 1, k + 2)
    return qc


# ------------------------------------------------------------------------------------------ verify_window
def test_verify_window_equal_and_unequal():
    a = [(CXGate(), (0, 1)), (CXGate(), (1, 2)), (CXGate(), (0, 1))]
    b = [(CXGate(), (1, 2)), (CXGate(), (0, 2))]
    assert verify_window(a, b)["ok"] is True                    # cx(0,1) cx(1,2) cx(0,1) == cx(1,2) cx(0,2)
    c = [(CXGate(), (1, 2))]
    assert verify_window(a, c)["ok"] is False
    # equal up to a global phase, the booked phase decides phase_exact only
    s1 = [(CZGate(), (0, 1))]
    r = verify_window(s1, s1, delta=0.5)
    assert r["ok"] and not r["phase_exact"]
    assert verify_window(s1, s1, delta=0.0)["phase_exact"]


def test_verify_window_truth_table_over_12_qubits():
    n = 16
    chain = [(CXGate(), (i, i + 1)) for i in range(n - 1)]
    rev = [(CXGate(), (i, i + 1)) for i in range(n - 2, -1, -1)]
    r = verify_window(chain + rev, [])                       # identity, 16 qubits: truth table, not dense
    assert r["ok"] and r["method"] == "truth_table" and r["n"] == n
    r = verify_window(chain, rev)
    assert r["ok"] is False and r["method"] == "truth_table"
    from qiskit.circuit.library import HGate
    r = verify_window(chain + [(HGate(), (0,))], chain)       # 16 qubits and not monomial: reported, not guessed
    assert r["ok"] is None and "not monomial" in r["reason"]
    # phases are part of the truth table: ccz window equal to itself, different from the identity
    from qiskit.circuit.library import CCZGate
    big = chain + [(CCZGate(), (0, 7, 15))] + rev
    assert verify_window(big, big)["ok"]
    assert verify_window(big, chain + rev)["ok"] is False


def test_verifier_raises_on_wrong_rewrite():
    qc = QuantumCircuit(3)
    qc.ccx(0, 1, 2)
    qc.cx(0, 1)
    V = Verifier()
    model = _Model(qc)
    with pytest.raises(RewriteVerificationError):
        V.apply("B", model, (0,), {0: [(CXGate(), (0, 2))]}, 0.0)       # not equal to the ccx it replaces
    V2 = Verifier(strict=False)
    V2.apply("B", _Model(qc), (0,), {0: [(CXGate(), (0, 2))]}, 0.0)
    assert V2.report.totals()["unverified"] == 1 and V2.report.unverified_list[0]["reason"] == "WINDOW NOT EQUAL"


# ------------------------------------------------------------------------------------------ verify mode of the pass
def test_verify_mode_random_all_steps():
    rng = random.Random(5)
    seen = set()
    for _ in range(60):
        qc = rand_circuit(rng, rng.randint(3, 6), rng.randint(4, 18))
        out, rep = optimize_verified(qc, **FULL)
        t = rep.totals()
        assert t["unverified"] == 0 and t["phase_mismatch"] == 0
        assert t["applied"] == t["exact"] + t["truth_table"]
        assert Operator(out).equiv(Operator(qc))
        assert np.allclose(Operator(out).data, Operator(qc).data, atol=1e-8)       # global phase booked exactly
        seen |= {k for k, v in rep.steps.items() if v["applied"]}
    assert {"A", "B", "C", "D", "E", "X"} <= seen or {"A", "B", "D", "X"} <= seen


def test_verify_mode_c2_chain_and_truth_table():
    qc = ladder(15)                                         # 15 qubits: the chain window is checked by the truth table
    out, rep = optimize_verified(qc, cancel=False, table=False, relphase_chain=True)
    assert rep.steps["C2"]["applied"] >= 1 and rep.steps["C2"]["unverified"] == 0 and rep.steps["C2"]["phase_mismatch"] == 0
    assert rep.steps["C2"]["truth_table"] >= 1 and rep.max_qubits > 12
    assert out.count_ops().get("rccx", 0) > 0
    sv = np.random.default_rng(0).normal(size=1 << 15) + 0j
    from qiskit.quantum_info import Statevector
    v = Statevector(sv / np.linalg.norm(sv))
    assert abs(abs(np.vdot(v.evolve(qc).data, v.evolve(out).data)) - 1) < 1e-8


def test_verify_flag_on_pass_and_function():
    qc = QuantumCircuit(4)
    qc.ccx(0, 1, 2); qc.ccx(0, 1, 2); qc.ccx(0, 1, 3)
    p = ParlineToffoliRewrite(verify=True)
    from qiskit.transpiler import PassManager
    out = PassManager([p]).run(qc)
    assert p.report.steps["A"]["applied"] == 1 and p.report.totals()["unverified"] == 0
    assert out.count_ops().get("ccx", 0) == 1
    assert optimize(qc, verify=True).count_ops() == out.count_ops()
    assert ParlineToffoliRewrite().report is None


def test_verify_user_gate_inlining():
    sub = QuantumCircuit(3, name="maj")
    sub.cx(2, 1); sub.cx(2, 0); sub.ccx(0, 1, 2)
    qc = QuantumCircuit(4)
    qc.append(sub.to_gate(), [0, 1, 2])
    qc.append(sub.to_gate(), [1, 2, 3])
    out, rep = optimize_verified(qc, cancel=False, table=False)
    assert rep.steps["U"]["applied"] == 2 and rep.steps["U"]["exact"] == 2
    assert Operator(out).equiv(Operator(qc))


# ------------------------------------------------------------------------------------------ layout awareness
def test_coupling_of():
    assert rw._coupling_of(None, None) is None
    assert rw._coupling_of(CouplingMap.from_full(5), None) is None
    assert rw._coupling_of(CouplingMap.from_line(5), None) is not None
    from qiskit.transpiler import Target
    assert rw._coupling_of(None, Target(num_qubits=5)) is None


def _pp_calls(monkeypatch, **kw):
    calls = []
    orig = rw._step_pp

    def spy(qc, expand=False, V=None, local_map=None, **extra):
        calls.append(local_map)
        return orig(qc, expand=expand, V=V, local_map=local_map, **extra)
    monkeypatch.setattr(rw, "_step_pp", spy)
    qc = QuantumCircuit(5)
    qc.ccx(0, 1, 2)
    optimize(qc, phase_poly=True, **kw)
    return calls


def test_phase_poly_skipped_on_routed_targets(monkeypatch):
    assert len(_pp_calls(monkeypatch)) == 1                                      # no target: runs
    assert len(_pp_calls(monkeypatch, coupling_map=CouplingMap.from_full(5))) == 1
    assert len(_pp_calls(monkeypatch, coupling_map=CouplingMap.from_line(5))) == 1      # default routed_pp="ignore"
    assert _pp_calls(monkeypatch, coupling_map=CouplingMap.from_line(5), routed_pp="skip") == []
    c = _pp_calls(monkeypatch, coupling_map=CouplingMap.from_line(5), routed_pp="local")
    assert len(c) == 1 and c[0] is not None
    with pytest.raises(ValueError):
        ParlineToffoliRewrite(routed_pp="maybe")


def test_pp_submap_is_connected_piece():
    hh = CouplingMap([[0, 1], [1, 2], [1, 4], [2, 3], [3, 5], [4, 7], [5, 8], [6, 7], [7, 10], [8, 9]])
    hh = CouplingMap(list(hh.get_edges()) + [[b, a] for a, b in hh.get_edges()])
    for nq in (3, 5, 8):
        sub = rw._pp_submap(hh, nq)
        assert sub.size() == nq and sub.is_connected()
    assert rw._pp_submap(hh, 50) is None


def test_phase_poly_local_accept_still_exact():
    qc = QuantumCircuit(4)
    for _ in range(3):
        qc.cp(0.7, 0, 1); qc.cp(0.7, 1, 2); qc.cp(0.7, 2, 3); qc.cp(0.7, 0, 3)
    out, rep = optimize_verified(qc, cancel=False, table=False, phase_poly=True, coupling_map=CouplingMap.from_line(4),
                                 routed_pp="local")
    assert rep.totals()["unverified"] == 0
    out0, rep0 = optimize_verified(qc, cancel=False, table=False, phase_poly=True)       # all-to-all: step E acts, region checked
    assert rep0.steps["E"]["applied"] == 1 and rep0.steps["E"]["exact"] == 1 and rep0.totals()["phase_mismatch"] == 0
    assert np.allclose(Operator(out).data, Operator(qc).data, atol=1e-8)


def _two_q(qc):
    return sum(1 for i in qc.data if i.operation.num_qubits == 2)


def test_guard_never_worse_than_stock_for_its_seed_and_target():
    from parline_qiskit.rewrite import ParlineGuardInitPassManager
    from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
    rng = random.Random(9)
    cm = CouplingMap.from_line(6)
    for level in (1, 3):
        for _ in range(6):
            qc = rand_circuit(rng, 6, rng.randint(6, 16))
            cfg = PassManagerConfig(basis_gates=BASIS, coupling_map=cm, seed_transpiler=3)
            guarded = generate_preset_pass_manager(level, basis_gates=BASIS, coupling_map=cm, seed_transpiler=3)
            guarded.init = ParlineGuardInitPassManager().pass_manager(cfg, level)
            stock = generate_preset_pass_manager(level, basis_gates=BASIS, coupling_map=cm, seed_transpiler=3)
            g, s = guarded.run(qc), stock.run(qc)
            assert _two_q(g) <= _two_q(s)


def test_guard_picks_rewrite_when_cheaper_and_keeps_unitary():
    from parline_qiskit.rewrite import _GuardedRewrite
    from qiskit.converters import circuit_to_dag, dag_to_circuit
    qc = QuantumCircuit(5)
    qc.ccx(0, 1, 2); qc.ccx(0, 1, 2); qc.ccx(1, 2, 3); qc.cx(3, 4)
    cfg = PassManagerConfig(basis_gates=BASIS, seed_transpiler=0)
    g = _GuardedRewrite(cfg, 3, **FULL)
    out = dag_to_circuit(g.run(circuit_to_dag(qc)))
    assert g.chosen == "rewrite" and Operator(out).equiv(Operator(qc))
    # nothing to gain: the input is returned untouched
    q2 = QuantumCircuit(3)
    q2.cx(0, 1); q2.cx(1, 2)
    g2 = _GuardedRewrite(cfg, 3, **FULL)
    assert dag_to_circuit(g2.run(circuit_to_dag(q2))).count_ops() == q2.count_ops() and g2.chosen == "input"


def _rewrite_passes(pm):
    return [x for task in pm._tasks for x in (task if isinstance(task, list) else [task]) if isinstance(x, ParlineToffoliRewrite)]


def test_stage_plugins_pass_the_target_to_the_pass():
    from parline_qiskit.rewrite import ParlineC2PPInitPassManager, ParlineMaxInitPassManager
    cm = CouplingMap.from_line(5)
    for cls in (ParlineMaxInitPassManager, ParlineC2PPInitPassManager):
        p, = _rewrite_passes(cls().pass_manager(PassManagerConfig(basis_gates=BASIS, coupling_map=cm), 3))
        assert p._cmap is not None
        p, = _rewrite_passes(cls().pass_manager(PassManagerConfig(basis_gates=BASIS), 3))
        assert p._cmap is None
        p, = _rewrite_passes(cls().pass_manager(PassManagerConfig(basis_gates=BASIS, coupling_map=CouplingMap.from_full(5)), 3))
        assert p._cmap is None


def test_c2pp_class_is_max_without_expand():
    from parline_qiskit.rewrite import ParlineC2PPInitPassManager, ParlineGuardInitPassManager
    kw = ParlineC2PPInitPassManager._kwargs
    assert kw["phase_poly"] and kw["relphase_chain"] and not kw.get("pp_expand")
    assert ParlineGuardInitPassManager._kwargs == kw


def test_verify_moved_window_with_dependent_gate_in_between_is_not_accepted():
    qc = QuantumCircuit(3)
    qc.cx(0, 1)      # window gate
    qc.cx(1, 2)      # not in the window, depends on the first window gate through qubit 1 (descendant only)
    qc.x(0)          # window gate
    V = Verifier(strict=False)
    model = _Model(qc)
    from qiskit.circuit.library import XGate
    # replace both window gates by a copy at the last position: equal as unitaries, but moves cx(0,1) past cx(1,2)
    V.apply("B", model, (0, 2), {2: [(CXGate(), (0, 1)), (XGate(), (0,))]}, 0.0, moved=True)
    t = V.report.totals()
    assert t["unverified"] == 1 and "shares a qubit" in V.report.unverified_list[0]["reason"]


def test_verify_step_a_large_window_uses_pairwise_commutation():
    n = 14
    qc = QuantumCircuit(n)
    qc.ccz(0, 1, 2)
    for i in range(2, n - 1):
        qc.cz(i, i + 1)
        qc.rx(0.3, i + 1)
    qc.cz(n - 1, 2)
    qc.ccz(0, 1, 2)
    out, rep = optimize_verified(qc, table=False)
    a = rep.steps["A"]
    assert a["applied"] == 1 and a["pairwise"] == 1 and a["unverified"] == 0 and rep.max_qubits > 12
    assert out.count_ops().get("ccz", 0) == 0


def test_verify_catches_an_injected_fault_in_a_table_replacement(monkeypatch):
    rng = random.Random(7)
    qc = None
    for _ in range(200):
        c = rand_circuit(rng, 5, 10)
        if optimize_verified(c, cancel=False, resynth=False)[1].steps.get("B", {}).get("applied"):
            qc = c
            break
    assert qc is not None
    orig = rw._repl_ops

    def broken(e, lab, c):
        ops = orig(e, lab, c)
        from qiskit.circuit.library import ZGate
        return ops + [(ZGate(), (ops[0][1][0],))]            # one extra z: a wrong replacement
    monkeypatch.setattr(rw, "_repl_ops", broken)
    with pytest.raises(RewriteVerificationError):
        optimize_verified(qc, cancel=False, resynth=False)


def test_verify_step_c_large_window_uses_algebraic_fallback(monkeypatch):
    from parline_qiskit import verify as vm
    monkeypatch.setattr(vm, "DENSE_MAX", 4)           # force the fallback on a small circuit
    monkeypatch.setattr(vm, "MONO_MAX", 4)
    qc = QuantumCircuit(6)
    qc.ccx(0, 1, 2); qc.cx(2, 3); qc.h(4); qc.cz(3, 4); qc.rx(0.4, 5); qc.cp(0.3, 2, 5); qc.ccx(0, 1, 2)
    out, rep = optimize_verified(qc, cancel=False, table=False, relative_phase=True)
    assert rep.steps["C"]["pairwise"] == 1 and rep.totals()["unverified"] == 0
    assert out.count_ops().get("rccx", 0) == 2             # rccx and its inverse
    bad = QuantumCircuit(6)
    bad.ccx(0, 1, 2); bad.h(4); bad.ccx(0, 1, 2)
    V = Verifier(strict=False)
    model = _Model(bad)
    res = V.relphase_fallback(model, [0, 1, 2], dict(ok=None, n=4, method=None, reason="x"), 0, 2, (0, 1, 2),
                              CCXGate(), CCXGate())      # op1 = op2 = ccx: G = identity, passes trivially (ccx.ccx = I)
    assert res["ok"] is True
    res2 = V.relphase_fallback(model, [0, 1, 2], dict(ok=None, n=4, method=None, reason="x"), 0, 2, (0, 1, 2),
                               CZGate(), CZGate())       # not a valid pair of ccx replacements: rejected
    assert res2["ok"] is None


# ---- step A pairing (held-out defect 2): the nearest inverse is not always Qiskit's partner
def _heldout_pairing_circuit():
    """From held-out qrom_3x3: after x x and h h cancel, t.cx.tdg.t.cx.tdg collapses (tdg.t then cx.cx then the outer t/tdg);
    pairing each t with the NEAREST tdg is wrong (a cx sits between), which used to leave the pair unverified."""
    qc = QuantumCircuit(2)
    qc.t(1); qc.cx(0, 1); qc.x(0); qc.x(0); qc.tdg(1); qc.h(1); qc.h(1); qc.t(1); qc.cx(0, 1); qc.tdg(1)
    return qc


def test_step_a_pairing_is_searched_not_nearest():
    qc = _heldout_pairing_circuit()
    out, rep = optimize_verified(qc, table=False)
    t = rep.totals()
    assert t["applied"] == 5 and t["unverified"] == 0 and t["declined"] == 0 and t["phase_mismatch"] == 0
    assert len(out.data) == 0 and Operator(out).equiv(Operator(qc))


def test_step_a_decline_keeps_gates_and_counts_them(monkeypatch):
    from parline_qiskit.verify import Verifier as Vf
    qc = _heldout_pairing_circuit()
    orig = Vf._pair_proof
    # refuse every pair that includes a cx: those two gates cannot be proved, so they must stay
    monkeypatch.setattr(Vf, "_pair_proof",
                        lambda self, model, g, h: None if model.slots[g][0][0].name == "cx" else orig(self, model, g, h))
    out, rep = optimize_verified(qc, table=False)
    t = rep.totals()
    assert t["unverified"] == 0 and t["declined"] > 0 and rep.declined_gates >= 2 and rep.declined_cost == 2   # two cx, cost 1 each
    assert Operator(out).equiv(Operator(qc))               # still the same unitary, global phase included
    assert out.count_ops().get("cx", 0) == 2 and len(out.data) < len(qc.data)
    assert Operator(out) == Operator(qc)


def test_step_a_decline_on_random_circuits_is_exact_and_never_unverified(monkeypatch):
    from parline_qiskit.verify import Verifier as Vf
    orig = Vf._pair_proof
    flip = random.Random(5)
    monkeypatch.setattr(Vf, "_pair_proof", lambda self, m, g, h: None if flip.random() < 0.4 else orig(self, m, g, h))
    rng = random.Random(21)
    for _ in range(25):
        qc = rand_circuit(rng, 5, 14)
        qc = qc.compose(qc.inverse())
        out, rep = optimize_verified(qc, table=False)
        assert rep.totals()["unverified"] == 0 and rep.totals()["phase_mismatch"] == 0
        assert Operator(out) == Operator(qc)


def test_step_a_identity_rotations_pair_up_without_phase_mismatch():
    """rz(2 pi) and rz(-2 pi) are each -I; Qiskit cancels them as a pair (product I): one rewrite, phase exact."""
    from math import pi
    qc = QuantumCircuit(1)
    qc.h(0)
    qc.rz(2 * pi, 0)
    qc.rz(-2 * pi, 0)
    out, rep = optimize_verified(qc, table=False)
    t = rep.totals()
    assert t["applied"] == 1 and t["phase_mismatch"] == 0 and t["unverified"] == 0
    assert Operator(out) == Operator(qc)
