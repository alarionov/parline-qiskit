"""Greedy Pauli-rotation synthesis (greedy.py, variant 'gsynth'): exactness (including global phase after restoration), determinism, every option on and off,
registration, and the PAULI_EXTRA_VARIANTS switch."""
import math
import random

import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.quantum_info import Clifford, Operator, Pauli

import parline_qiskit.greedy as G
import parline_qiskit.pauli as P
import parline_qiskit.rewrite as R

OPTIONS = [
    {},
    dict(look="ready"), dict(look="layers", layers=1), dict(look="layers", layers=0), dict(look="all", discount=0.5), dict(look="all", discount=0.9),
    dict(tab=0.25), dict(tab=1.0),
    dict(block=1.0), dict(block=2.0, block_mode="free"),
    dict(emit=2),
    dict(look="all", discount=0.7, tab=0.5, block=0.5, emit=2),
]
IDS = [str(o) if o else "baseline" for o in OPTIONS]


def pauli_unitary(label, qs, angle, nq):
    s = ["I"] * nq
    for ch, q in zip(label, qs):
        s[nq - 1 - q] = ch
    pm = Pauli("".join(s)).to_matrix()
    return math.cos(angle / 2) * np.eye(2 ** nq) - 1j * math.sin(angle / 2) * pm


def network_unitary(net, nq):
    U = np.eye(2 ** nq, dtype=complex)
    for lab, qs, a in net:
        U = pauli_unitary(lab, qs, a, nq) @ U
    return U


def random_net(rng, nq, m, special=None):
    net = []
    angs = [0.0, math.pi / 2, math.pi, -math.pi / 2, 3 * math.pi / 2, 2 * math.pi, math.pi / 4]
    for _ in range(m):
        w = rng.randint(1, nq)
        qs = sorted(rng.sample(range(nq), w))
        if special == "z":
            lab = "Z" * w
        elif special == "repeat" and net and rng.random() < 0.5:
            lab, qs = rng.choice(net)[:2]
        else:
            lab = "".join(rng.choice("XYZ") for _ in range(w))
        a = rng.choice(angs) if rng.random() < 0.3 else rng.uniform(-6, 6)
        net.append((lab, list(qs), a))
    return net


def stream_of(net_like_rng, rng, nq, m):
    """a random stream of Clifford gates and rz rotations"""
    s = []
    for _ in range(m):
        for _ in range(rng.randint(0, 3)):
            k = rng.choice(["h", "s", "sdg", "cx", "cz", "x", "y", "z", "sx", "sxdg", "swap", "cy"])
            if k in ("cx", "cz", "swap", "cy"):
                a, b = rng.sample(range(nq), 2)
                s.append((k, (a, b), None))
            else:
                s.append((k, (rng.randrange(nq),), None))
        s.append(("rz", (rng.randrange(nq),), rng.choice([0.3, -1.1, math.pi / 4, math.pi / 2, 2.5, math.pi])))
    for _ in range(rng.randint(0, 6)):
        a, b = rng.sample(range(nq), 2)
        s.append(("cx", (a, b), None))
    return s


@pytest.mark.parametrize("params", OPTIONS, ids=IDS)
@pytest.mark.parametrize("special", [None, "z", "repeat"])
def test_network_exact_with_global_phase(params, special):
    """the emitted gates followed by the inverse of the frame Clifford are EXACTLY the network (no phase freedom)"""
    rng = random.Random(7)
    for nq in (2, 3, 4, 5, 6):
        for _ in range(3):
            net = random_net(rng, nq, rng.randint(1, 14), special)
            gates, moves, info = G.greedy_network(net, nq, None, params)
            W = P.stream_to_circuit(gates, nq)
            Gc = QuantumCircuit(nq)
            for n, qs, _ in moves:
                getattr(Gc, n)(*qs)
            full = W.compose(Gc.inverse())
            assert np.allclose(Operator(full).data, network_unitary(net, nq), atol=1e-9)
            assert info["rotations"] == len(net)


@pytest.mark.parametrize("params", OPTIONS, ids=IDS)
def test_stream_synthesis_equal_up_to_phase(params):
    rng = random.Random(11)
    for nq in (2, 3, 4, 5, 6):
        for _ in range(3):
            st = stream_of(None, rng, nq, rng.randint(1, 10))
            out = G.synth_greedy(st, nq, params)
            assert Operator(P.stream_to_circuit(st, nq)).equiv(Operator(out), atol=1e-8)


@pytest.mark.parametrize("params", [{}, dict(tab=0.5, look="all"), dict(emit=2), dict(block=1.0)], ids=["baseline", "tab_all", "emit2", "block"])
def test_rewrite_gsynth_exact_including_phase(params, monkeypatch):
    rng = random.Random(5)
    monkeypatch.setattr(G, "PARAMS", dict(G.PARAMS, **params))
    for nq in (2, 3, 5):
        qc = QuantumCircuit(nq)
        for _ in range(25):
            k = rng.choice(["rz", "rx", "ry", "rzz", "t", "h", "cx", "s", "rxx", "p"])
            if k in ("rzz", "rxx", "cx"):
                a, b = rng.sample(range(nq), 2)
                getattr(qc, k)(*([rng.uniform(-3, 3)] if k != "cx" else []), a, b)
            elif k in ("rz", "rx", "ry", "p"):
                getattr(qc, k)(rng.uniform(-3, 3), rng.randrange(nq))
            else:
                getattr(qc, k)(rng.randrange(nq))
        stats = {}
        out = P.rewrite(qc, "gsynth", stats=stats)
        assert stats["phase_exact"]
        assert np.allclose(Operator(out).data, Operator(qc).data, atol=1e-8)       # equal including the global phase


def test_deterministic():
    rng = random.Random(3)
    for params in OPTIONS:
        st = stream_of(None, rng, 5, 12)
        a, b = G.synth_greedy(st, 5, params), G.synth_greedy(st, 5, params)
        ka = [(i.operation.name, tuple(a.find_bit(q).index for q in i.qubits), tuple(i.operation.params)) for i in a.data]
        kb = [(i.operation.name, tuple(b.find_bit(q).index for q in i.qubits), tuple(i.operation.params)) for i in b.data]
        assert ka == kb


def test_move_table_is_nine_cx_classes():
    assert len(G.MOVES) == 9 and len(set(G.MOVES)) == 9


def test_no_rotation_and_single_qubit_networks():
    gates, moves, info = G.greedy_network([], 3)
    assert gates == [] and moves == []
    gates, moves, info = G.greedy_network([("X", [1], 0.4), ("Y", [1], 0.2), ("Z", [0], 1.0)], 2)
    assert moves == [] and not any(g[0] == "cx" for g in gates)


def test_stats_recorded():
    del G.STATS[:]
    G.synth_greedy([("rz", (0,), 0.3), ("cx", (0, 1), None), ("rz", (1,), 0.5)], 2)
    assert len(G.STATS) == 1 and {"net_2q", "left_2q", "moves", "rotations"} <= set(G.STATS[0])


def test_registered_and_default(monkeypatch):
    assert "gsynth" in P._SYNTH
    assert "gsynth" in R._PauliGuardedRewrite.VARIANTS and "ygsynth" in R._PauliGuardedRewrite.VARIANTS
    monkeypatch.delenv("PAULI_EXTRA_VARIANTS", raising=False)
    cfg = _cfg()
    assert R._PauliGuardedRewrite(cfg, 3).variants == R._PauliGuardedRewrite.VARIANTS
    monkeypatch.setenv("PAULI_EXTRA_VARIANTS", "synthc, ysynth")
    assert R._PauliGuardedRewrite(cfg, 3).variants == R._PauliGuardedRewrite.VARIANTS + ("synthc", "ysynth")


def _cfg():
    from qiskit.transpiler import PassManagerConfig
    return PassManagerConfig(basis_gates=["cz", "rz", "sx", "x"])


def test_defaults_are_the_settled_option_set():
    assert G.PARAMS == dict(look="layers", layers=1, discount=0.5, tab=0.25, block=0.0, block_mode="run", emit=1, refold=True)


def test_refold_exact_and_merges_something():
    """fold is not idempotent (a merged rotation that became a Clifford angle changes the frame of later rotations): refold merges more and stays exact"""
    rng = random.Random(21)
    merged_any = False
    for _ in range(300):
        nq = rng.randint(2, 4)
        st = []
        for _ in range(rng.randint(4, 14)):
            for _ in range(rng.randint(0, 2)):
                k = rng.choice(["h", "s", "cx", "cz"])
                if k in ("cx", "cz"):
                    a, b = rng.sample(range(nq), 2); st.append((k, (a, b), None))
                else:
                    st.append((k, (rng.randrange(nq),), None))
            st.append(("rz", (rng.randrange(nq),), rng.choice([math.pi / 4, math.pi / 4, 0.7, math.pi / 2, -math.pi / 4])))
        f1 = P.fold_stream(st, nq)[0]
        f2, m, d, _ = P.fold_stream(f1, nq)
        if m or d:
            merged_any = True
            on = G.synth_greedy(f1, nq, dict(refold=True))
            off = G.synth_greedy(f1, nq, dict(refold=False))
            ref = Operator(P.stream_to_circuit(f1, nq))
            assert ref.equiv(Operator(on), atol=1e-8) and ref.equiv(Operator(off), atol=1e-8)
            assert G.STATS[-2]["refolded"] > 0 and G.STATS[-1]["refolded"] == 0
    assert merged_any


def test_precomputed_move_tables_equal_the_derivation():
    moves, T, F, D = G._tables()
    assert moves == G.MOVES
    assert (T == G._T).all() and T.dtype == G._T.dtype
    assert (F == G._F).all() and F.dtype == G._F.dtype
    assert (D == G._D).all() and D.dtype == G._D.dtype
