"""Greedy Pauli-rotation synthesis ("gsynth"): our own implementation, pure Python + numpy.

Input is a Pauli network, an ordered list of rotations exp(-i a/2 P_j) (``pauli._net`` of a folded stream), followed in time by one Clifford C
(the Clifford gates of the stream). The synthesiser keeps all remaining rotations in the CURRENT frame (conjugated by the Clifford gates emitted so
far, G). Loop:

1. Every ready rotation (no earlier remaining rotation anticommutes with it) of weight <= ``emit`` (1, or 2) is emitted in place: single-qubit basis
   change, rz (for weight 2: cx, rz, cx), undo. The frame is not changed. Ready rotations commute pairwise, so the order among them is free.
2. Otherwise one two-qubit Clifford "move" V on a pair (a, b) is chosen from ``MOVES`` (the nine two-qubit Clifford classes of CX type: CX conjugated
   by single-qubit Cliffords, modulo single-qubit Cliffords applied after it, which cannot change a Pauli weight). All remaining rotations (and the
   tracked tableau rows) are conjugated by V and V is appended to the output (cost: one CX).
   Cost of a move (lower is better), with W the window of remaining rotations, depth(j) the layer of j in the commutation DAG of the remaining
   rotations (0 = ready), wt(P) the number of non-identity qubits:
       cost(V) = sum_{j in W} d^depth(j) wt(V P_j V^dagger)  +  t * sum_{r in rows} wt(V r V^dagger)  -  b * [pair (a,b) is in an open block]
   (the first term is the "window cost", the second the optional tableau term over the 2n rows of the leftover Clifford, the third the optional block
   bonus). Normal mode only considers moves that strictly lower the window cost and takes the cheapest (ties: lowest pair index (a<b, lexicographic),
   then move index); when there is none, the "forced" mode takes the ready rotation of least weight (lowest index) as target and applies, among the
   moves that lower the weight of that target, the cheapest, until the target is emitted. That guarantees termination.
3. When nothing remains, the frame G has to be undone and the stream's Clifford C applied: M = C G^dagger, synthesised with Qiskit
   (``synth_clifford_full``), exactly as the Rustiq path does for its leftover Clifford.

The result equals the stream up to a global phase (the rz gates are exact; Qiskit's Clifford synthesis is exact up to phase).
"""
from __future__ import annotations

import json
import math
import os

import numpy as np
from qiskit.circuit import QuantumCircuit

# Option set. look: "ready" (window = ready rotations), "layers" (ready + ``layers`` more DAG layers), "all" (whole network, weights d^depth).
# discount d; tab: factor t of the tableau term; block: bonus b; block_mode: "run" (bonus when the pair was the previous move's pair, whatever the run
# length) or "free" (bonus only when the run already has 3 moves, i.e. the new move should cost nothing after consolidation); emit: 1 or 2;
# refold: fold the stream again (until nothing merges) before synthesising: a merged rotation whose angle became a Clifford angle turns into a gate, which
# changes the frame of later rotations and can make new equal Paulis (``pauli.fold_stream`` is not idempotent).
PARAMS = dict(look="layers", layers=1, discount=0.5, tab=0.25, block=0.0, block_mode="run", emit=1, refold=True)
if os.environ.get("GREEDY_PARAMS"):
    PARAMS.update(json.loads(os.environ["GREEDY_PARAMS"]))

STATS: list = []        # one dict per synthesised region (read and cleared by benchmarks)

_EPS = 1e-9


# ---------------------------------------------------------------------------------------------- move tables
def _tables():
    H = np.array([[1, 1], [1, -1]], dtype=complex) / math.sqrt(2)
    S = np.diag([1, 1j])
    gates = [("h", H), ("s", S), ("sdg", S.conj())]

    def key(U):
        k = int(np.argmax(np.abs(U.ravel()) > 1e-9))
        V = U / (U.ravel()[k] / abs(U.ravel()[k]))
        return tuple(np.round(np.concatenate([V.real.ravel(), V.imag.ravel()]), 6) + 0.0)
    words = {key(np.eye(2)): ((), np.eye(2, dtype=complex))}
    frontier = [((), np.eye(2, dtype=complex))]
    while frontier:
        nxt = []
        for w, U in frontier:
            for nm, g in gates:
                V = g @ U
                k = key(V)
                if k not in words:
                    words[k] = (w + (nm,), V)
                    nxt.append((w + (nm,), V))
        frontier = nxt
    cl = sorted(words.values(), key=lambda t: (len(t[0]), t[0]))
    assert len(cl) == 24
    X = np.array([[0, 1], [1, 0]], dtype=complex)
    Z = np.diag([1, -1]).astype(complex)

    def pauli1(x, z):
        return (1j ** (x * z)) * np.linalg.matrix_power(X, x) @ np.linalg.matrix_power(Z, z)
    P2 = [np.kron(pauli1(i & 1, (i >> 1) & 1), pauli1((i >> 2) & 1, (i >> 3) & 1)) for i in range(16)]
    CX = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]], dtype=complex)

    def table(U):
        T, F = [0] * 16, [0] * 16
        for i in range(16):
            M = U @ P2[i] @ U.conj().T
            for j in range(16):
                if np.allclose(M, P2[j], atol=1e-9):
                    T[i], F[i] = j, 0
                    break
                if np.allclose(M, -P2[j], atol=1e-9):
                    T[i], F[i] = j, 1
                    break
            else:
                raise AssertionError("not a Clifford")
        return T, F
    sup = lambda j: ((j & 3) != 0, (j >> 2) != 0)
    classes = {}
    for wa, Ua in cl:
        for wb, Ub in cl:
            T, F = table(CX @ np.kron(Ua, Ub))
            sig = tuple(sup(T[i]) for i in range(16))
            cand = (len(wa) + len(wb), wa, wb)
            if sig not in classes or cand < classes[sig][0]:
                classes[sig] = (cand, T, F)
    reps = sorted(classes.values(), key=lambda t: t[0])
    assert len(reps) == 9, len(reps)
    moves = [(wa, wb) for (_, wa, wb), _, _ in reps]
    T = np.array([t for _, t, _ in reps], dtype=np.uint8)          # (9, 16)
    F = np.array([f for _, _, f in reps], dtype=np.uint8)
    w2 = np.array([int((i & 3) != 0) + int((i >> 2) != 0) for i in range(16)])
    D = (w2[T] - w2[None, :]).T.astype(float)                       # (16, 9): weight change of pattern i under move m
    return moves, T, F, D


# Precomputed result of ``_tables()`` (building it costs about 3 s at import: 576 four-by-four Clifford tables compared with numpy). tests/test_greedy.py
# checks that these constants equal ``_tables()``.
_MOVES = [((), ()), ((), ("h",)), ((), ("s",)), (("h",), ()), (("h",), ("h",)), (("h",), ("s",)), (("s", "h"), ()), (("s", "h"), ("h",)), (("s", "h"), ("s",))]
_T_ROWS = [[0, 5, 2, 7, 4, 1, 6, 3, 10, 15, 8, 13, 14, 11, 12, 9], [0, 5, 2, 7, 10, 15, 8, 13, 4, 1, 6, 3, 14, 11, 12, 9], [0, 5, 2, 7, 14, 11, 12, 9, 10, 15, 8, 13, 4, 1, 6, 3],
           [0, 2, 5, 7, 4, 6, 1, 3, 10, 8, 15, 13, 14, 12, 11, 9], [0, 2, 5, 7, 10, 8, 15, 13, 4, 6, 1, 3, 14, 12, 11, 9], [0, 2, 5, 7, 14, 12, 11, 9, 10, 8, 15, 13, 4, 6, 1, 3],
           [0, 7, 5, 2, 4, 3, 1, 6, 10, 13, 15, 8, 14, 9, 11, 12], [0, 7, 5, 2, 10, 13, 15, 8, 4, 3, 1, 6, 14, 9, 11, 12], [0, 7, 5, 2, 14, 9, 11, 12, 10, 13, 15, 8, 4, 3, 1, 6]]
_F_ROWS = [[0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1], [0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 1, 1, 1, 0], [0, 0, 0, 0, 0, 0, 0, 1, 0, 1, 0, 0, 1, 1, 1, 1],
           [0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 1, 1, 0, 0, 0, 0], [0, 0, 0, 1, 0, 0, 1, 1, 0, 0, 0, 1, 1, 1, 1, 1], [0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 0],
           [0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 1, 1, 0, 0, 0, 1], [0, 1, 0, 1, 0, 1, 1, 1, 0, 1, 0, 1, 1, 1, 1, 0], [0, 1, 0, 1, 0, 0, 0, 1, 0, 1, 1, 1, 1, 0, 1, 0]]


def _tables_fast():
    w2 = np.array([int((i & 3) != 0) + int((i >> 2) != 0) for i in range(16)])
    T = np.array(_T_ROWS, dtype=np.uint8)
    return list(_MOVES), T, np.array(_F_ROWS, dtype=np.uint8), (w2[T] - w2[None, :]).T.astype(float)


MOVES, _T, _F, _D = _tables_fast()


# ---------------------------------------------------------------------------------------------- core
def _anticommute_pred(X, Z):
    """Pm[i, j] = 1 when i < j and rotations i and j anticommute (i is a predecessor of j in the commutation DAG)."""
    m = X.shape[1]
    Xf, Zf = X.astype(np.float32), Z.astype(np.float32)
    A = (Xf.T @ Zf + Zf.T @ Xf)
    A = (A.astype(np.int64) & 1).astype(np.uint8)
    return np.triu(A, 1)


def _weights(P, alive, npred, Pm, m, nrow):
    """window weights of the items (rotations then tableau rows): d^depth for rotations of depth <= Lmax, t for rows."""
    look = P["look"]
    d = float(P["discount"])
    if look == "ready":
        Lmax, dd = 0, 1.0
    elif look == "layers":
        Lmax, dd = int(P["layers"]), d
    else:
        Lmax, dd = (int(math.ceil(math.log(1e-4) / math.log(d))) if d < 1 else 50), d
    w = np.zeros(m + nrow)
    cnt = npred.copy()
    rem = alive.copy()
    cur = rem & (cnt == 0)
    depth = 0
    while depth <= Lmax and cur.any():
        w[:m][cur] = dd ** depth
        rem &= ~cur
        cnt = cnt - Pm[cur].sum(axis=0, dtype=np.int64)
        cur = rem & (cnt == 0)
        depth += 1
    w[m:] = float(P["tab"])
    return w


def greedy_network(net, nq, rows=None, params=None):
    """Greedy synthesis of the rotations of ``net`` [(label, qubits, angle)] (angle sign folded into the angle; Paulis unsigned).
    ``rows``: optional initial tableau rows [(xmask, zmask)] (2n of them) used by the tableau term.
    Returns (gates, moves, info): gates = the output stream [(name, qubits, angle)] (moves and rotations, time order), moves = the Clifford gates of
    the moves only (the frame G, time order), info = dict(rotations, moves, emitted2)."""
    P = dict(PARAMS)
    P.update(params or {})
    emit_w = int(P["emit"])
    t = float(P["tab"])
    block = float(P["block"])
    m = len(net)
    use_rows = t > 0 and rows is not None
    nrow = 2 * nq if use_rows else 0
    N = m + nrow
    X = np.zeros((nq, N), dtype=np.uint8)
    Z = np.zeros((nq, N), dtype=np.uint8)
    for j, (lab, qs, a) in enumerate(net):
        for ch, q in zip(lab, qs):
            if ch in "XY":
                X[q, j] = 1
            if ch in "ZY":
                Z[q, j] = 1
    if use_rows:
        for r, (xm, zm) in enumerate(rows):
            for q in range(nq):
                X[q, m + r] = (xm >> q) & 1
                Z[q, m + r] = (zm >> q) & 1
    ang = np.array([a for _, _, a in net], dtype=float)
    sg = np.zeros(m, dtype=np.uint8)
    alive = np.ones(m, dtype=bool)
    Pm = _anticommute_pred(X[:, :m], Z[:, :m]) if m else np.zeros((0, 0), np.uint8)
    npred = Pm.sum(axis=0, dtype=np.int64)
    gates, mv = [], []
    last = {}            # qubit -> pair of the last two-qubit operation touching it
    run = {}             # pair -> number of consecutive CX on it
    n_moves = n_emit2 = reordered = 0
    target = None

    def touch(a, b, k):
        pr = (a, b)
        if last.get(a) == pr and last.get(b) == pr:
            run[pr] = run.get(pr, 0) + k
        else:
            run[pr] = k
        last[a] = last[b] = pr

    def emit(j):
        nonlocal n_emit2, reordered
        if j != int(np.argmax(alive)):
            reordered += 1
        qs = [q for q in range(nq) if X[q, j] or Z[q, j]]
        a = ang[j] * (-1.0 if sg[j] else 1.0)
        for q in qs:                                   # basis change to Z (time order: Y -> sdg, h; X -> h)
            if X[q, j] and Z[q, j]:
                gates.append(("sdg", (q,), None))
            if X[q, j]:
                gates.append(("h", (q,), None))
        if len(qs) == 1:
            gates.append(("rz", (qs[0],), a))
        else:
            gates.append(("cx", (qs[0], qs[1]), None)); gates.append(("rz", (qs[1],), a)); gates.append(("cx", (qs[0], qs[1]), None))
            touch(qs[0], qs[1], 2)
            n_emit2 += 1
        for q in qs:                                   # undo (Y -> h, s; X -> h)
            if X[q, j]:
                gates.append(("h", (q,), None))
            if X[q, j] and Z[q, j]:
                gates.append(("s", (q,), None))

    while alive.any():
        # ---- 1. emission
        while True:
            ready = np.nonzero(alive & (npred == 0))[0]
            if ready.size == 0:
                break
            wts = (X[:, ready] | Z[:, ready]).sum(axis=0)
            em = ready[wts <= emit_w]
            if em.size == 0:
                break
            for j in em:
                j = int(j)
                emit(j)
                alive[j] = False
                npred -= Pm[j]
                if target == j:
                    target = None
        if not alive.any():
            break
        # ---- 2. move
        ready = np.nonzero(alive & (npred == 0))[0]
        w = _weights(P, alive, npred, Pm, m, nrow)
        act = np.nonzero(w > 0)[0]
        # keep rotations first, rows after
        k = int(np.searchsorted(act, m))
        Xs, Zs = X[:, act], Z[:, act]
        ws = w[act]
        if target is not None and not alive[target]:
            target = None
        if target is None:
            supp = (X[:, ready] | Z[:, ready]).astype(bool)         # (nq, R)
            pairmask = np.triu((supp.astype(np.int32) @ supp.T.astype(np.int32)) > 0, 1)
        else:
            sp = (X[:, target] | Z[:, target]).astype(bool)
            pairmask = np.triu(np.outer(sp, sp), 1)
        pairs = np.argwhere(pairmask)
        best = None            # (cost, pair index, move) over window-lowering moves
        bestf = None           # forced mode
        if target is not None:
            tgt_forced = target
        else:
            tgt_forced = int(ready[np.argmin((X[:, ready] | Z[:, ready]).sum(axis=0))])
        for pi, (a, b) in enumerate(pairs):
            a, b = int(a), int(b)
            pat = Xs[a] | (Zs[a] << 1) | (Xs[b] << 2) | (Zs[b] << 3)
            win = np.bincount(pat[:k], weights=ws[:k], minlength=16) @ _D
            tab = (np.bincount(pat[k:], minlength=16) @ _D) * t if k < len(act) else 0.0
            cost = win + tab
            if block:
                pr = (a, b)
                if last.get(a) == pr and last.get(b) == pr:
                    r_ = run.get(pr, 0)
                    if (P["block_mode"] == "run" and r_ >= 1) or (P["block_mode"] == "free" and r_ >= 3):
                        cost = cost - block
            if target is None:
                for mi in np.nonzero(win < -_EPS)[0]:
                    c = float(cost[mi])
                    if best is None or c < best[0] - _EPS:
                        best = (c, pi, int(mi), a, b)
            if best is None or target is not None:
                tp = int(X[a, tgt_forced]) | (int(Z[a, tgt_forced]) << 1) | (int(X[b, tgt_forced]) << 2) | (int(Z[b, tgt_forced]) << 3)
                for mi in np.nonzero(_D[tp] < 0)[0]:
                    c = float(cost[mi])
                    if bestf is None or c < bestf[0] - _EPS:
                        bestf = (c, pi, int(mi), a, b)
        if target is None and best is not None:
            _, _, mi, a, b = best
        else:
            if bestf is None:
                raise RuntimeError("greedy: no progress move")
            _, _, mi, a, b = bestf
            target = tgt_forced
        # apply the move
        pat = X[a] | (Z[a] << 1) | (X[b] << 2) | (Z[b] << 3)
        npat = _T[mi][pat]
        sg ^= _F[mi][pat[:m]]
        X[a], Z[a], X[b], Z[b] = npat & 1, (npat >> 1) & 1, (npat >> 2) & 1, (npat >> 3) & 1
        wa, wb = MOVES[mi]
        seq = [(g, (a,), None) for g in wa] + [(g, (b,), None) for g in wb] + [("cx", (a, b), None)]
        gates.extend(seq)
        mv.extend(seq)
        touch(a, b, 1)
        n_moves += 1
    return gates, mv, dict(rotations=m, moves=n_moves, emitted2=n_emit2, reordered=reordered)


# ---------------------------------------------------------------------------------------------- stream level
def _net_tab(stream, nq):
    """(network [(label, qubits, angle)], final tableau rows [(xmask, zmask)]) of a stream (same as ``pauli._net``)."""
    from .pauli import _Tab
    tab = _Tab(nq)
    net = []
    for name, qs, a in stream:
        if name != "rz":
            tab.gate(name, qs)
            continue
        xm, zm, s = tab.z_image(qs[0])
        idx, lab = [], []
        for q in range(nq):
            xb, zb = (xm >> q) & 1, (zm >> q) & 1
            if xb or zb:
                idx.append(q)
                lab.append("Y" if xb and zb else ("X" if xb else "Z"))
        net.append(("".join(lab), idx, -a if s else a))
    return net, [(r[0], r[1]) for r in tab.rows]


def synth_greedy(stream, nq, params=None):
    """Greedy synthesis of a stream: QuantumCircuit equal to the stream up to a global phase (global_phase left 0). Appends one record to STATS."""
    from qiskit.quantum_info import Clifford
    from qiskit.synthesis import synth_clifford_full
    from .pauli import stream_to_circuit
    P = dict(PARAMS)
    P.update(params or {})
    refolded = 0
    if P.get("refold"):
        from .pauli import fold_stream
        for _ in range(8):
            stream, mg, dr, _ph = fold_stream(stream, nq)
            if not (mg or dr):
                break
            refolded += mg + dr
    net, rows = _net_tab(stream, nq)
    gates, mv, info = greedy_network(net, nq, rows, P)
    W = stream_to_circuit(gates, nq)
    G = QuantumCircuit(nq)
    for name, qs, _ in mv:
        getattr(G, name)(*qs)
    C = QuantumCircuit(nq)
    for name, qs, _ in stream:
        if name != "rz":
            getattr(C, name)(*qs)
    M = Clifford(G).adjoint().compose(Clifford(C))              # first G^dagger, then C
    L = synth_clifford_full(M)
    out = W.copy()
    out.compose(L, inplace=True)
    out.global_phase = 0.0
    n2 = lambda c: sum(1 for i in c.data if i.operation.num_qubits == 2)
    STATS.append(dict(nq=nq, refolded=refolded, **info, net_2q=n2(W), left_2q=n2(L)))
    return out
