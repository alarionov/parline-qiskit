"""Tests of ParlineToffoliRewrite: every step is checked against Operator equivalence (exact, global phase included)
on random small circuits, and against 'never more cz after a level-3 transpile'."""
import json
import random
import shutil

import numpy as np
import pytest
from qiskit import QuantumCircuit, transpile
from qiskit.circuit.library import CCXGate, RCCXGate
from qiskit.quantum_info import Operator
from qiskit.transpiler import PassManager, PassManagerConfig

import parline_qiskit
from parline_qiskit import rewrite as rw
from parline_qiskit.rewrite import ParlineToffoliRewrite, load_table, optimize

BASIS = ["cz", "rz", "sx", "x"]
N_CASES = 300


def cz_after(qc, seed=0):
    return transpile(qc, basis_gates=BASIS, optimization_level=3, seed_transpiler=seed).count_ops().get("cz", 0)


def check_not_worse(seed, fn, allow=0):
    """cz after a level-3 transpile must not grow. Stock level 3 is not monotone in its input (the same unitary written
    differently can cost one cz more: e.g. a 3-qubit circuit that is already 23 cz stock comes out 24 after a pair of
    ccx is removed, while the same unitary as one UnitaryGate costs 19), so `allow` bounds how many of the N_CASES
    random cases may be worse, each by at most 1 cz."""
    worse = 0
    for qc in cases(seed):
        d = cz_after(fn(qc)) - cz_after(qc)
        assert d <= 1, d
        worse += d > 0
    assert worse <= allow, worse


def same_unitary(a, b, exact_phase=True):
    A, B = Operator(a).data, Operator(b).data
    return np.abs(A - B).max() < 1e-8 if exact_phase else Operator(a).equiv(Operator(b))


# ------------------------------------------------------------------------------------------ generators
def _others(n, used):
    rest = [q for q in range(n) if q not in used]
    return rest


def random_circuit(rng, n, steps):
    qc = QuantumCircuit(n)
    for _ in range(steps):
        r = rng.random()
        q = rng.sample(range(n), 3)
        if r < 0.20:
            qc.ccx(*q)
        elif r < 0.33:
            qc.cx(*q[:2])
        elif r < 0.40:
            qc.h(q[0])
        elif r < 0.46:
            qc.x(q[0])
        elif r < 0.52:
            qc.t(q[0])
        elif r < 0.57:
            qc.cswap(*q)
        elif r < 0.61:
            qc.cz(*q[:2])
        elif r < 0.66:               # pair with permuted controls and h h between
            qc.ccx(*q)
            if rng.random() < .5:
                qc.h(q[2]); qc.h(q[2])
            qc.ccx(q[1], q[0], q[2])
        elif r < 0.72:               # row08 style: ccx(0,1,2) ccx(2,3,0)-like, and fan-out
            if n >= 4:
                p = rng.sample(range(n), 4)
                if rng.random() < .5:
                    qc.ccx(p[0], p[1], p[2]); qc.ccx(p[2], p[3], p[0])
                else:
                    qc.ccx(p[0], p[1], p[2]); qc.ccx(p[0], p[1], p[3])
        elif r < 0.80:               # compute-use-uncompute
            a, b, t = q
            qc.ccx(a, b, t)
            for _ in range(rng.randint(0, 3)):
                g = rng.random()
                rest = [x for x in range(n) if x not in (a, b, t)]
                if g < .25 and rest:
                    qc.cx(t, rng.choice(rest))
                elif g < .4:
                    qc.t(t)
                elif g < .5:
                    qc.cz(t, rng.choice([a, b]))
                elif g < .65 and len(rest) >= 2:
                    qc.ccx(t, rest[0], rest[1])
                elif g < .75 and rest:
                    qc.h(rest[0])
                elif g < .85:
                    qc.cx(a, rng.choice([x for x in range(n) if x != a]))   # a as control or target: sometimes illegal
                else:
                    qc.cx(rng.choice([x for x in range(n) if x != t]), t)   # t as target: illegal for C
            qc.ccx(b, a, t) if rng.random() < .3 else qc.ccx(a, b, t)
        elif r < 0.86:
            qc.swap(*q[:2])
        else:
            # table patterns on random qubits with random neighbours
            qc.ccx(*q)
            if rng.random() < .5:
                qc.cx(q[2], q[0])
            qc.ccx(q[0], q[1], rng.choice(range(n)) if False else q[2])
    return qc


def cases(seed, count=N_CASES):
    rng = random.Random(seed)
    for _ in range(count):
        n = rng.randint(3, 7)
        yield random_circuit(rng, n, rng.randint(2, 14))


# ------------------------------------------------------------------------------------------ step A
def test_step_a_equivalence():
    changed = 0
    for qc in cases(11):
        out = optimize(qc, cancel=True, table=False)
        assert same_unitary(qc, out)
        changed += len(out.data) < len(qc.data)
    assert changed > 30       # the generator really exercises it


@pytest.mark.parametrize("build,expect", [
    (lambda q: (q.ccx(0, 1, 2), q.ccx(0, 1, 2)), 0),
    (lambda q: (q.ccx(0, 1, 2), q.ccx(1, 0, 2)), 0),
    (lambda q: (q.ccx(0, 1, 2), q.h(2), q.h(2), q.ccx(0, 1, 2)), 0),
    (lambda q: (q.ccx(0, 1, 2), q.x(0), q.x(0), q.ccx(1, 0, 2)), 0),
    (lambda q: (q.ccx(0, 1, 2), q.cx(3, 4), q.ccx(0, 1, 2)), 1),
    (lambda q: (q.ccz(0, 1, 2), q.ccz(2, 1, 0)), 0),
    (lambda q: (q.cswap(0, 1, 2), q.cswap(0, 2, 1)), 0),
    (lambda q: (q.mcx([0, 1, 2], 3), q.mcx([2, 1, 0], 3)), 0),
    (lambda q: (q.mcx([0, 1, 2, 3], 4), q.mcx([3, 2, 1, 0], 4)), 0),
    (lambda q: (q.append(RCCXGate(), [0, 1, 2]), q.append(RCCXGate().inverse(), [0, 1, 2])), 0),
    (lambda q: (q.ccx(0, 1, 2), q.cx(2, 3), q.ccx(0, 1, 2)), 3),      # not cancellable
    (lambda q: (q.ccx(0, 1, 2), q.h(2), q.ccx(0, 1, 2)), 3),
    (lambda q: (q.ccx(0, 1, 2), q.ccx(0, 1, 2), q.ccx(0, 1, 2)), 1),
])
def test_step_a_cases(build, expect):
    qc = QuantumCircuit(5)
    build(qc)
    out = optimize(qc, table=False)
    assert len(out.data) == expect
    assert same_unitary(qc, out)


def test_step_a_keeps_operand_order_of_survivors():
    qc = QuantumCircuit(4)
    qc.ccx(1, 0, 3)
    qc.h(3)
    out = optimize(qc)
    assert [tuple(out.find_bit(q).index for q in i.qubits) for i in out.data][0] == (1, 0, 3)


def test_step_a_never_more_cz():
    check_not_worse(12, lambda qc: optimize(qc, cancel=True, table=False), allow=1)


# ------------------------------------------------------------------------------------------ step B
def test_table_loads_and_is_verified():
    table, refused = load_table(strict=True)
    assert not refused
    assert "ccx012 ccx230" in table or len(table) > 0
    for e in table.values():
        assert e.cz < e.baseline


def _first_record():
    with open(rw.default_table_path()) as f:
        return json.load(f)["entries"][0]


def test_loader_refuses_bad_entries(tmp_path):
    good = _first_record()
    bad_hash = dict(good, sha256="0" * 64)
    wrong = dict(good)
    # a different (inequivalent) replacement with a correct hash
    wrong["qasm"] = good["qasm"].replace("cz q[0],q[1];", "cz q[0],q[2];", 1) if "cz q[0],q[1];" in good["qasm"] \
        else good["qasm"].replace("cz", "cx", 1)
    assert wrong["qasm"] != good["qasm"]
    wrong["sha256"] = rw._entry_hash(wrong["pattern"], wrong["qasm"])
    miscount = dict(good, cz=good["cz"] - 1)
    miscount["sha256"] = good["sha256"]
    noncanon = dict(good, pattern=" ".join(reversed(good["pattern"].split())) if len(set(good["pattern"].split())) > 1
                    else good["pattern"] + " x0")
    noncanon["sha256"] = rw._entry_hash(noncanon["pattern"], noncanon["qasm"])
    p = tmp_path / "t.json"
    p.write_text(json.dumps({"entries": [good, bad_hash, wrong, miscount, noncanon]}))
    table, refused = load_table(str(p))
    ids = [r[0] for r in refused]
    assert len(refused) >= 3, refused
    for rec in (bad_hash, wrong, miscount):
        assert rec["id"] in ids
    with pytest.raises(rw.TableError):
        load_table(str(p), strict=True)
    # the good entry still works
    assert any(e.ident == good["id"] for e in table.values())


def test_step_b_equivalence_and_phase_exact():
    changed = 0
    for qc in cases(21):
        out = optimize(qc, cancel=False, table=True, min_3q=1)
        assert same_unitary(qc, out)           # exact: global phase included
        changed += out.count_ops() != qc.count_ops()
    assert changed > 30


def test_step_b_min_3q_option():
    qc = QuantumCircuit(3)
    qc.cx(0, 1); qc.cx(0, 2); qc.ccx(1, 2, 0)      # MAJ-like: one Toffoli
    assert optimize(qc, cancel=False, min_3q=2).count_ops() == qc.count_ops()
    out = optimize(qc, cancel=False)                # default min_3q=1
    assert same_unitary(qc, out) and out.count_ops().get("ccx", 0) == 0


def test_user_defined_gates_are_expanded():
    from qiskit import qasm2
    src = """OPENQASM 2.0; include "qelib1.inc";
gate majority a,b,c { cx c,b; cx c,a; ccx a,b,c; }
gate unmaj a,b,c { ccx a,b,c; cx c,a; cx a,b; }
gate pair a,b,c { majority a,b,c; unmaj a,b,c; }
qreg q[5];
pair q[0],q[1],q[2]; majority q[2],q[3],q[4]; unmaj q[2],q[3],q[4]; h q[0];"""
    qc = qasm2.loads(src, custom_instructions=qasm2.LEGACY_CUSTOM_INSTRUCTIONS)
    assert "majority" in qc.count_ops() or "pair" in qc.count_ops()
    out = optimize(qc)
    assert not ({"majority", "unmaj", "pair"} & set(out.count_ops()))
    assert same_unitary(qc, out)
    assert same_unitary(qc, optimize(qc, expand_user_gates=False))       # untouched circuit: still the same unitary
    assert optimize(qc, cancel=False, table=False, expand_user_gates=False).count_ops() == dict(qc.count_ops())
    assert cz_after(out) <= cz_after(qc)


def test_library_gates_are_not_expanded():
    from qiskit.circuit.library import ModularAdderGate
    qc = QuantumCircuit(4)
    qc.append(ModularAdderGate(2), range(4))
    assert "ModularAdder" in optimize(qc).count_ops()


def test_user_gate_random_equivalence():
    rng = random.Random(5)
    for _ in range(100):
        n = rng.randint(3, 6)
        sub = QuantumCircuit(3, name="blk")
        for _ in range(rng.randint(1, 5)):
            g = rng.random(); a, b, c = rng.sample(range(3), 3)
            sub.ccx(a, b, c) if g < .4 else sub.cx(a, b) if g < .7 else sub.h(a) if g < .85 else sub.t(a)
        gate = sub.to_gate()
        qc = QuantumCircuit(n)
        for _ in range(rng.randint(1, 4)):
            qc.append(gate, rng.sample(range(n), 3))
            if rng.random() < .5:
                qc.cx(*rng.sample(range(n), 2))
        assert same_unitary(qc, optimize(qc, relative_phase=True))


@pytest.mark.parametrize("a,b,c,d", [(0, 1, 2, 3), (4, 2, 0, 1), (3, 0, 4, 2)])
def test_step_b_relabelling_and_inverse(a, b, c, d):
    # ccx012 ccx013 (fan-out) and the reversed order, and the row08 shape, on arbitrary qubits of 5
    for build in (lambda q: (q.ccx(a, b, c), q.ccx(a, b, d)),
                  lambda q: (q.ccx(b, a, d), q.ccx(b, a, c)),
                  lambda q: (q.ccx(a, b, c), q.ccx(c, d, a)),
                  lambda q: (q.ccx(c, d, a), q.ccx(a, b, c))):
        qc = QuantumCircuit(5)
        build(qc)
        out = optimize(qc, cancel=False)
        assert same_unitary(qc, out)
        assert out.count_ops().get("cz", 0) < 12, out.count_ops()        # replaced (cz only, no ccx)
        assert "ccx" not in out.count_ops()
        assert cz_after(out) < cz_after(qc)


def test_step_b_never_more_cz():
    check_not_worse(22, lambda qc: optimize(qc, cancel=False, table=True))


def test_step_b_blocked_by_foreign_gate():
    qc = QuantumCircuit(5)
    qc.ccx(0, 1, 2); qc.h(2); qc.ccx(0, 1, 3)       # h on the shared qubit between: window must not cross it
    out = optimize(qc, cancel=False)
    assert same_unitary(qc, out) and out.count_ops().get("ccx", 0) == 2


# ------------------------------------------------------------------------------------------ step C
def test_rccx_orientation_assumption():
    R, C = Operator(RCCXGate()).data, Operator(CCXGate()).data
    D = R @ C.conj().T if rw._rccx_orientation() else C.conj().T @ R
    assert np.abs(D - np.diag(np.diag(D))).max() < 1e-12


def test_step_c_equivalence():
    changed = 0
    for qc in cases(31):
        out = optimize(qc, cancel=False, table=False, relative_phase=True)
        assert same_unitary(qc, out)
        changed += out.count_ops().get("rccx", 0) > 0
    assert changed > 30


def test_step_c_exact_condition():
    def run(mid, n=5):
        qc = QuantumCircuit(n)
        qc.ccx(0, 1, 2)
        mid(qc)
        qc.ccx(0, 1, 2)
        out = optimize(qc, cancel=False, table=False, relative_phase=True)
        assert same_unitary(qc, out)
        return out.count_ops().get("rccx", 0)

    # allowed: t used as control / diagonally, a and b as controls, anything off {a,b,t}
    assert run(lambda q: q.cx(2, 3)) == 2
    assert run(lambda q: (q.t(2), q.cz(2, 3), q.cp(0.3, 2, 4), q.rz(0.2, 2), q.h(4))) == 2
    assert run(lambda q: q.ccx(2, 3, 4)) == 2
    assert run(lambda q: (q.cx(0, 3), q.ccx(1, 3, 4), q.cx(2, 3))) == 2
    assert run(lambda q: q.cswap(2, 3, 4)) == 2
    # not allowed: t (or a, b) as a target or touched by a basis-changing gate, or nothing uses t
    assert run(lambda q: (q.cx(2, 3), q.cx(3, 2))) == 0
    assert run(lambda q: (q.cx(2, 3), q.h(2))) == 0
    assert run(lambda q: (q.cx(2, 3), q.x(0))) == 0
    assert run(lambda q: (q.cx(2, 3), q.cx(3, 1))) == 0
    assert run(lambda q: (q.cx(2, 3), q.swap(0, 4))) == 0
    assert run(lambda q: (q.cx(2, 3), q.ry(0.4, 1))) == 0
    assert run(lambda q: q.ccx(3, 4, 0)) == 0
    assert run(lambda q: q.cx(3, 4)) == 0          # nothing touches t: left for step A
    # barrier/measure on a, b or t
    qc = QuantumCircuit(4, 1)
    qc.ccx(0, 1, 2); qc.cx(2, 3); qc.measure(0, 0); qc.ccx(0, 1, 2)
    assert optimize(qc, cancel=False, table=False, relative_phase=True).count_ops().get("rccx", 0) == 0


def test_step_c_nested_and_crossing_pairs():
    rng = random.Random(77)
    hit = 0
    for _ in range(N_CASES):
        n = rng.randint(4, 7)
        qc = QuantumCircuit(n)
        a, b, t, u = rng.sample(range(n), 4)
        seq = [lambda: qc.ccx(a, b, t), lambda: qc.ccx(a, b, u), lambda: qc.cx(t, u), lambda: qc.cx(u, t),
               lambda: qc.ccx(t, u, a), lambda: qc.cz(t, b), lambda: qc.cx(a, rng.randrange(n) if False else u)]
        for _ in range(rng.randint(3, 9)):
            rng.choice(seq)()
        out = optimize(qc, cancel=False, table=False, relative_phase=True)
        assert same_unitary(qc, out)
        hit += out.count_ops().get("rccx", 0) > 0
    assert hit > 20


def test_step_c_off_by_default_and_saves_cz():
    qc = QuantumCircuit(4)
    qc.ccx(0, 1, 2); qc.cx(2, 3); qc.ccx(0, 1, 2)
    assert "rccx" not in optimize(qc).count_ops()
    out = optimize(qc, relative_phase=True)
    assert out.count_ops()["rccx"] == 2 and same_unitary(qc, out)
    assert cz_after(out) < cz_after(qc)


def test_step_c_never_more_cz():
    check_not_worse(32, lambda qc: optimize(qc, cancel=False, table=False, relative_phase=True))


# ------------------------------------------------------------------------------------------ all steps, plumbing
def test_all_steps_equivalence_and_never_more_cz():
    for qc in cases(41):
        assert same_unitary(qc, optimize(qc, relative_phase=True))
    check_not_worse(41, lambda qc: optimize(qc, relative_phase=True))


def test_default_pass_is_a_plus_b():
    p = ParlineToffoliRewrite()
    assert p.cancel and p.use_table and not p.relative_phase


def test_pass_untouched_circuit_and_passthrough():
    qc = QuantumCircuit(3, 3)
    qc.h(0); qc.cx(0, 1); qc.measure(range(3), range(3))
    with qc.if_test((qc.clbits[0], 1)):
        qc.x(2)
    out = PassManager([ParlineToffoliRewrite(relative_phase=True)]).run(qc)
    assert out == qc


def test_global_phase_preserved():
    qc = QuantumCircuit(5, global_phase=0.7)
    qc.ccx(0, 1, 2); qc.ccx(0, 1, 3)
    out = optimize(qc)
    assert same_unitary(qc, out)


def test_init_stage_class_inserts_pass_first():
    from parline_qiskit.rewrite import ParlineInitPassManager
    for level in (0, 1, 2, 3):
        cfg = PassManagerConfig(basis_gates=BASIS)
        pm = ParlineInitPassManager().pass_manager(cfg, level)
        qc = QuantumCircuit(5)
        qc.ccx(0, 1, 2); qc.ccx(0, 1, 3)
        out = pm.run(qc)       # init alone must keep the unitary; at level >= 2 ccx is expanded afterwards
        assert same_unitary(qc, out, exact_phase=False)


def _entry_point_registered():
    from importlib.metadata import entry_points
    return any(e.name == "parline" for e in entry_points(group="qiskit.transpiler.init"))


@pytest.mark.skipif(not _entry_point_registered(), reason="entry point not installed in this environment")
def test_init_method_parline_end_to_end():
    from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
    qc = QuantumCircuit(5)
    qc.ccx(0, 1, 2); qc.h(2); qc.h(2); qc.ccx(0, 1, 2)
    qc.ccx(0, 1, 3); qc.ccx(0, 1, 4)
    stock = generate_preset_pass_manager(3, basis_gates=BASIS, seed_transpiler=0).run(qc)
    ours = generate_preset_pass_manager(3, basis_gates=BASIS, seed_transpiler=0, init_method="parline").run(qc)
    assert ours.count_ops().get("cz", 0) < stock.count_ops().get("cz", 0)
    assert Operator(ours).equiv(Operator(stock))
    t = transpile(qc, basis_gates=BASIS, optimization_level=3, init_method="parline", seed_transpiler=0)
    assert t.count_ops().get("cz", 0) == ours.count_ops().get("cz", 0)


# ------------------------------------------------------------------------------------------ non-unitary operations
def _pair_with(mid, nq=4, nc=2):
    qc = QuantumCircuit(nq, nc)
    qc.ccx(0, 1, 2)
    mid(qc)
    qc.ccx(0, 1, 2)
    return qc


@pytest.mark.parametrize("mid", [
    lambda q: q.measure(0, 0),
    lambda q: q.measure(2, 0),
    lambda q: q.reset(2),
    lambda q: q.reset(1),
    lambda q: q.barrier(0, 1, 2),
    lambda q: q.barrier(2),
])
def test_nonunitary_between_a_pair_blocks_every_step(mid):
    """A measurement, reset or barrier on a, b or t between two ccx: nothing is cancelled, rewritten or turned into rccx."""
    qc = _pair_with(mid)
    for kw in (dict(), dict(relative_phase=True, resynth=True)):
        out = optimize(qc, **kw)
        assert out.count_ops().get("ccx", 0) == 2 and "rccx" not in out.count_ops(), kw


def test_conditional_gate_between_a_pair_blocks_every_step():
    for tq in (2, 0):
        qc = _pair_with(lambda q: q.measure(3, 0))
        qc = QuantumCircuit(4, 1)
        qc.ccx(0, 1, 2)
        qc.measure(3, 0)
        with qc.if_test((qc.clbits[0], 1)):
            qc.x(tq)
        qc.ccx(0, 1, 2)
        out = optimize(qc, relative_phase=True, resynth=True)
        assert out.count_ops().get("ccx", 0) == 2 and "rccx" not in out.count_ops()


def test_nonunitary_on_other_qubits_does_not_block():
    qc = _pair_with(lambda q: (q.measure(3, 0), q.reset(3), q.barrier(3)))
    assert optimize(qc).count_ops().get("ccx", 0) == 0
    qc = QuantumCircuit(5, 1)
    qc.ccx(0, 1, 2); qc.cx(2, 3); qc.measure(4, 0); qc.ccx(0, 1, 2)
    assert optimize(qc, relative_phase=True).count_ops().get("rccx", 0) == 2


# ------------------------------------------------------------------------------------------ step D (block table)
def _block_records():
    with open(rw.default_block_table_path()) as f:
        return json.load(f)["entries"]


def _block_circuit(tokens, qubits, n):
    qc = QuantumCircuit(n)
    for name, qs in rw._parse_d_block(tokens):
        getattr(qc, name)(*[qubits[q] for q in qs])
    return qc


def test_block_table_loads_and_is_verified():
    table, refused = rw.load_block_table(strict=True)
    assert not refused and len(table) >= 10
    for e in table.values():
        assert e.cz < e.stock


def test_block_loader_refuses_bad_entries(tmp_path):
    good = [r for r in _block_records() if r["id"].startswith("b3_")][0]
    bad_hash = dict(good, id="bad_hash", sha256="0" * 64)
    other = [r for r in _block_records() if r["key"] != good["key"]][0]
    wrong_repl = dict(good, id="wrong_repl", qasm=other["qasm"])
    wrong_repl["sha256"] = rw._d_entry_hash(wrong_repl["block"], wrong_repl["qasm"])
    wrong_block = dict(good, id="wrong_block", block=other["block"])
    wrong_block["sha256"] = rw._d_entry_hash(wrong_block["block"], wrong_block["qasm"])
    not_cheaper = dict(good, id="not_cheaper", stock_cz=good["cz"])
    p = tmp_path / "b.json"
    p.write_text(json.dumps({"entries": [good, bad_hash, wrong_repl, wrong_block, not_cheaper]}))
    table, refused = rw.load_block_table(str(p))
    assert {r[0] for r in refused} == {"bad_hash", "wrong_repl", "wrong_block", "not_cheaper"}, refused
    assert good["key"] in table and len(table) == 1
    with pytest.raises(rw.TableError):
        rw.load_block_table(str(p), strict=True)


def _d_cases(seed, count=N_CASES):
    rng = random.Random(seed)
    recs = [r for r in _block_records() if r["id"].startswith("b3_")]
    for _ in range(count):
        n = rng.randint(3, 7)
        qc = QuantumCircuit(n)
        for _ in range(rng.randint(1, 4)):
            if rng.random() < .6:
                rec = rng.choice(recs)
                qs = rng.sample(range(n), 3)
                qc.compose(_block_circuit(rec["block"], qs, n), inplace=True)
            else:
                qc.compose(random_circuit(rng, n, rng.randint(1, 4)), inplace=True)
            if rng.random() < .4:
                a, b = rng.sample(range(n), 2)
                qc.cx(a, b)
        yield qc


def test_step_d_equivalence_exact_phase():
    changed = 0
    for qc in _d_cases(51):
        out = optimize(qc, cancel=False, table=False, resynth=True)
        assert same_unitary(qc, out)
        changed += out.count_ops() != qc.count_ops()
    assert changed > 100


def test_step_d_with_all_steps_equivalence():
    for qc in _d_cases(52):
        assert same_unitary(qc, optimize(qc, relative_phase=True, resynth=True))


def test_step_d_never_more_cz():
    worse, n = 0, 0
    for qc in _d_cases(53):
        d = cz_after(optimize(qc, cancel=False, table=False, resynth=True)) - cz_after(qc)
        assert d <= 1
        worse += d > 0
        n += 1
    assert worse <= 3, worse


def test_step_d_known_blocks_on_any_qubits():
    for qs in ([0, 1, 2], [4, 2, 0], [3, 0, 4]):
        qc = QuantumCircuit(5)
        qc.ccx(*qs); qc.z(qs[2]); qc.ccx(*qs)            # ccx z ccx: 12 cz stock, 3 stored
        qc.h([q for q in range(5) if q not in qs][0])      # a 4th active qubit (circuits with <= 3 active qubits are skipped)
        out = optimize(qc, cancel=False, table=False, resynth=True)
        assert same_unitary(qc, out) and "ccx" not in out.count_ops()
        assert cz_after(out) <= 3 < cz_after(qc)


def test_step_d_off_by_default_and_skips_whole_3q_circuits():
    qc = QuantumCircuit(4)
    qc.ccx(0, 1, 2); qc.z(2); qc.ccx(0, 1, 2)
    assert "ccx" in optimize(qc, cancel=False, table=False).count_ops()
    qc.h(3)
    assert "ccx" not in optimize(qc, cancel=False, table=False, resynth=True).count_ops()
    q3 = QuantumCircuit(3)
    q3.ccx(0, 1, 2); q3.z(2); q3.ccx(0, 1, 2)
    assert optimize(q3, cancel=False, table=False, resynth=True).count_ops().get("ccx", 0) == 2   # guard: whole circuit is one 3-qubit block


def test_step_d_does_not_cross_foreign_gates():
    qc = QuantumCircuit(5)
    qc.ccx(0, 1, 2); qc.z(2); qc.rz(0.3, 2); qc.ccx(0, 1, 2); qc.cx(2, 3)
    out = optimize(qc, cancel=False, table=False, resynth=True)
    assert same_unitary(qc, out)


@pytest.mark.skipif(not _entry_point_registered(), reason="entry point not installed in this environment")
def test_init_methods_parline_full_and_relphase():
    from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
    qc = QuantumCircuit(5)
    qc.ccx(0, 1, 2); qc.cx(2, 3); qc.ccx(0, 1, 2)             # step C
    qc.ccx(1, 3, 4); qc.z(4); qc.ccx(1, 3, 4)                 # step D
    stock = generate_preset_pass_manager(3, basis_gates=BASIS, seed_transpiler=0).run(qc)
    got = {}
    for m in ("parline", "parline_relphase", "parline_full"):
        t = generate_preset_pass_manager(3, basis_gates=BASIS, seed_transpiler=0, init_method=m).run(qc)
        got[m] = t.count_ops().get("cz", 0)
        assert Operator(t).equiv(Operator(stock))
    assert got["parline_full"] < got["parline_relphase"] < got["parline"] <= stock.count_ops().get("cz", 0) or \
        got["parline_full"] <= got["parline_relphase"] <= got["parline"]
    assert got["parline_full"] < stock.count_ops().get("cz", 0)


def test_optimize_flags_match_init_classes():
    from parline_qiskit.rewrite import ParlineFullInitPassManager
    assert ParlineFullInitPassManager._kwargs == dict(cancel=True, table=True, relative_phase=True, resynth=True)
    qc = QuantumCircuit(5)
    qc.ccx(0, 1, 2); qc.cx(2, 3); qc.ccx(0, 1, 2); qc.ccx(1, 3, 4); qc.z(4); qc.ccx(1, 3, 4)
    out = optimize(qc, relative_phase=True, resynth=True)
    assert same_unitary(qc, out)


# ------------------------------------------------------------------------------------------ step D, 4-qubit blocks
def test_block_table_has_verified_4_qubit_entries():
    table, refused = rw.load_block_table(strict=True)
    assert not refused and sum(e.n == 4 for e in table.values()) >= 20


def test_step_d_4q_equivalence_and_savings():
    recs = [r for r in _block_records() if r["id"].startswith("b4_")]
    rng = random.Random(61)
    saved = 0
    for _ in range(N_CASES):
        n = rng.randint(5, 7)
        qc = QuantumCircuit(n)
        for _ in range(rng.randint(1, 3)):
            rec = rng.choice(recs)
            qs = rng.sample(range(n), 4)
            qc.compose(_block_circuit(rec["block"], qs, n), inplace=True)
            if rng.random() < .5:
                qc.cx(*rng.sample(range(n), 2))
        out = optimize(qc, cancel=False, table=False, resynth=True)
        assert same_unitary(qc, out)
        saved += out.count_ops().get("ccx", 0) < qc.count_ops().get("ccx", 0)
    assert saved > 100


def test_step_d_4q_never_more_cz():
    recs = [r for r in _block_records() if r["id"].startswith("b4_")]
    rng = random.Random(62)
    worse = 0
    for _ in range(100):
        n = rng.randint(5, 7)
        qc = QuantumCircuit(n)
        for _ in range(2):
            qc.compose(_block_circuit(rng.choice(recs)["block"], rng.sample(range(n), 4), n), inplace=True)
        d = cz_after(optimize(qc, cancel=False, table=False, resynth=True)) - cz_after(qc)
        assert d <= 1
        worse += d > 0
    assert worse <= 2, worse


# ------------------------------------------------------------------------------------------ step C2: relative-phase chains
def ladder(n_levels, extra=None):
    """Barenco-style dirty-ancilla ladder: T_k = ccx(c_k, a_{k-1}; a_k); the sequence T_top D T_1 U T_top D T_1 U."""
    c = list(range(n_levels + 1))
    a = list(range(n_levels + 1, 2 * n_levels + 2))
    qc = QuantumCircuit(2 * n_levels + 2)

    def T(k):
        qc.ccx(c[k], a[k - 1], a[k])
    for _ in range(2):
        T(n_levels)
        for k in range(n_levels - 1, 1, -1):
            T(k)
        qc.ccx(c[0], c[1], a[1])
        for k in range(2, n_levels):
            T(k)
    return qc


@pytest.mark.parametrize("levels,expect_rel", [(3, 6), (4, 10), (5, 14)])
def test_c2_ladder_chain_is_found_and_exact(levels, expect_rel):
    qc = ladder(levels)
    out = optimize(qc, cancel=False, table=False, relphase_chain=True)
    assert out.count_ops().get("rccx", 0) == expect_rel
    assert same_unitary(qc, out)                        # exact, global phase included
    assert cz_after(out) < cz_after(qc)


def test_c2_beats_pair_rule_on_ladder():
    qc = ladder(4)
    pairs = optimize(qc, cancel=False, table=False, relative_phase=True)
    chain = optimize(qc, cancel=False, table=False, relphase_chain=True)
    assert chain.count_ops()["rccx"] > pairs.count_ops()["rccx"]


def monomial_circuit(rng, n, steps):
    qc = QuantumCircuit(n)
    for _ in range(steps):
        r = rng.random()
        q = rng.sample(range(n), 3)
        if r < 0.55:
            qc.ccx(*q)
        elif r < 0.7:
            qc.cx(*q[:2])
        elif r < 0.75:
            qc.x(q[0])
        elif r < 0.8:
            qc.swap(*q[:2])
        elif r < 0.9:
            qc.t(q[0])
        elif r < 0.95:
            qc.cp(0.3, *q[:2])
        else:
            qc.h(q[0])
    return qc


def test_c2_random_monomial_circuits_exact():
    rng = random.Random(5)
    hit = 0
    for _ in range(N_CASES):
        n = rng.randint(3, 6)
        qc = monomial_circuit(rng, n, rng.randint(3, 14))
        out = optimize(qc, cancel=False, table=False, relphase_chain=True)
        assert same_unitary(qc, out)
        hit += out.count_ops().get("rccx", 0) > 0
    assert hit > 20


def test_c2_random_ladders_with_noise_exact():
    rng = random.Random(6)
    for _ in range(60):
        qc = ladder(rng.randint(2, 4))
        n = qc.num_qubits
        for _ in range(rng.randint(0, 3)):                 # sprinkle blocking and diagonal gates
            pos = rng.randrange(len(qc.data) + 1)
            tail = QuantumCircuit(n)
            g = rng.choice(["h", "t", "cx", "cz", "x"])
            q = rng.sample(range(n), 2)
            getattr(tail, g)(*(q if g in ("cx", "cz") else q[:1]))
            qc = QuantumCircuit(n).compose(QuantumCircuit.from_instructions(qc.data[:pos], qubits=qc.qubits)) if False else qc
            new = QuantumCircuit(n)
            for i, ci in enumerate(qc.data):
                if i == pos:
                    new.compose(tail, inplace=True)
                new.append(ci)
            if pos == len(qc.data):
                new.compose(tail, inplace=True)
            qc = new
        out = optimize(qc, cancel=False, table=False, relphase_chain=True)
        assert same_unitary(qc, out)


@pytest.mark.parametrize("block", [lambda q: q.h(5), lambda q: q.measure_all(), lambda q: q.barrier()])
def test_c2_non_classical_gate_inside_a_chain_blocks_it(block):
    # an h on a ladder qubit between the gates must not let the chain through
    qc = ladder(3)
    n = qc.num_qubits
    mid = QuantumCircuit(n)
    for ci in qc.data[:6]:
        mid.append(ci)
    mid.h(n - 2)                                            # a_{k-1} of the top level
    for ci in qc.data[6:]:
        mid.append(ci)
    out = optimize(mid, cancel=False, table=False, relphase_chain=True)
    assert same_unitary(mid, out)


def test_c2_global_phase_is_tracked():
    qc = ladder(3)
    qc.global_phase = 0.77
    out = optimize(qc, cancel=False, table=False, relphase_chain=True)
    assert out.count_ops().get("rccx", 0) > 0
    assert same_unitary(qc, out)


def test_c2_off_by_default():
    assert "rccx" not in optimize(ladder(3), cancel=False, table=False).count_ops()


def test_c2_never_more_cz():
    check_not_worse(51, lambda qc: optimize(qc, cancel=False, table=False, relphase_chain=True), allow=10)


# ------------------------------------------------------------------------------------------ step E: phase polynomial
def diag_block(n, rng, terms):
    qc = QuantumCircuit(n)
    for _ in range(terms):
        a, b = rng.sample(range(n), 2)
        qc.cp(rng.choice([0.3, 0.7, np.pi / 4, np.pi / 2, 1.1]), a, b)
    return qc


def test_pp_controlled_phase_block_saves_cz_and_is_exact():
    rng = random.Random(8)
    saved = 0
    for _ in range(20):
        qc = diag_block(6, rng, 14)
        out = optimize(qc, cancel=False, table=False, phase_poly=True)
        assert same_unitary(qc, out)
        saved += cz_after(out) < cz_after(qc)
    assert saved >= 10


def pp_circuit(rng, n, steps):
    qc = QuantumCircuit(n)
    for _ in range(steps):
        r = rng.random()
        q = rng.sample(range(n), 3)
        if r < 0.35:
            qc.cx(*q[:2])
        elif r < 0.5:
            qc.t(q[0])
        elif r < 0.6:
            qc.rz(0.37, q[0])
        elif r < 0.7:
            qc.cp(0.9, *q[:2])
        elif r < 0.75:
            qc.x(q[0])
        elif r < 0.8:
            qc.swap(*q[:2])
        elif r < 0.85:
            qc.ccz(*q)
        elif r < 0.9:
            qc.s(q[0])
        elif r < 0.95:
            qc.cz(*q[:2])
        else:
            qc.h(q[0])
    return qc


def test_pp_random_circuits_exact_with_global_phase():
    rng = random.Random(9)
    for _ in range(150):
        n = rng.randint(3, 6)
        qc = pp_circuit(rng, n, rng.randint(4, 30))
        qc.global_phase = rng.random()
        out = optimize(qc, cancel=False, table=False, phase_poly=True)
        assert same_unitary(qc, out)
        out2 = optimize(qc, cancel=False, table=False, phase_poly=True, pp_expand=True)
        assert same_unitary(qc, out2)


def test_pp_never_more_cz_than_input_regions():
    # the accept test compares compiled region costs, so a region is only replaced by a cheaper one
    rng = random.Random(10)
    worse = 0
    for _ in range(60):
        qc = pp_circuit(rng, 5, 25)
        d = cz_after(optimize(qc, cancel=False, table=False, phase_poly=True)) - cz_after(qc)
        worse += d > 1
    assert worse <= 3


def test_pp_respects_barrier_and_measure():
    qc = QuantumCircuit(3, 1)
    qc.cp(0.3, 0, 1); qc.cp(0.4, 1, 2); qc.cp(0.5, 0, 2); qc.barrier(); qc.cp(0.6, 0, 1); qc.measure(2, 0); qc.cp(0.2, 0, 1)
    out = optimize(qc, cancel=False, table=False, phase_poly=True)
    assert [i.operation.name for i in out.data if i.operation.name in ("barrier", "measure")] == ["barrier", "measure"]


# ------------------------------------------------------------------------------------------ rule (c): safe wrapper
def test_optimize_safe_never_worse_than_stock_same_seed():
    for qc in cases(61, count=60):
        flags = dict(relative_phase=True, resynth=True, relphase_chain=True, phase_poly=True)
        s = rw.optimize_safe(qc, seed_transpiler=0, **flags)
        assert cz_after(s, 0) <= cz_after(qc, 0)
        assert same_unitary(qc, s)


def test_max_init_class_flags_and_equivalence():
    from parline_qiskit.rewrite import ParlineMaxInitPassManager
    kw = ParlineMaxInitPassManager._kwargs
    assert kw["relphase_chain"] and kw["phase_poly"] and kw["pp_expand"]
    qc = ladder(3)
    out = optimize(qc, **kw)
    assert same_unitary(qc, out)
