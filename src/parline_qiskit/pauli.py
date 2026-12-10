"""Pauli-rotation region step ("step P").

Maximal regions made of Clifford gates and single-qubit-axis rotations (rz, rx, ry, p, u*, t, tdg, rzz, rxx, ryy, rzx, cp, crz, crx, cry and
what they are made of) are lowered to Clifford gates plus ``rz``. In that form every ``rz`` is a Pauli rotation exp(-i theta P / 2): P is the
Pauli obtained by conjugating Z on the rotation's qubit with all Clifford gates before it (Litinski's frame). Two rotations about the same Pauli
(up to sign) can be added when every rotation between them commutes with that Pauli (Cliffords in between do not matter: they are part of the
frame). Several variants are produced for a region:

``fold``   the lowered gate list with merged rotations removed and the surviving angle changed (no resynthesis; Clifford gates unchanged).
``synth``  the merged rotations as a Pauli network, synthesised by Rustiq (``synth_pauli_network_rustiq``, ``upto_clifford=True``), followed by
           one Clifford that is synthesised by Qiskit's Clifford synthesis (the Clifford of the region composed with the inverse of the
           Clifford Rustiq left out).
``synthc`` as ``synth`` but cut into pieces of ``CHUNK`` rotations; each piece is kept as the original piece when that costs no more two-qubit
           gates after a level-3 compile of the piece alone (deterministic, seed 0).

``gsynth`` the merged rotations as a Pauli network synthesised by our own greedy synthesiser (``greedy.py``; defaults ``greedy.PARAMS``: one DAG layer of
           lookahead, tableau term 0.25, the stream folded again first), followed by one Clifford synthesised by Qiskit.

All are exact up to a global phase (the phase is not tracked; angles that are integer multiples of 2*pi are dropped, which is a global
phase). Regions never contain measurements, resets, barriers, conditional or control-flow instructions, unbound parameters, or gates not in
the table: those split the region on their qubits and are copied through unchanged. Whether a variant is kept is decided by the caller
(``parline_pauli`` compiles the candidates and keeps the cheapest, ties go to the earlier one).
"""
from __future__ import annotations

import math

import numpy as np
from qiskit.circuit import QuantumCircuit
from qiskit.circuit.quantumcircuitdata import CircuitInstruction

_TWO_PI = 2 * math.pi
_CLIFF_TOL = 1e-12

_CLIFFORD_1Q = {"h", "s", "sdg", "x", "y", "z", "sx", "sxdg"}
_CLIFFORD_2Q = {"cx", "cz", "cy", "swap"}
_PI4 = math.pi / 4


def _is_number(v):
    return isinstance(v, (int, float, np.floating, np.integer)) and not isinstance(v, bool)


def _angle_gate(theta, q, out, ph=None, ptype=False):
    """Append the Z-rotation rz(theta) on q: a Clifford gate when theta is a multiple of pi/2, else ('rz', t) with t in (-pi, pi].
    ``ph`` (a one-element list) collects the global phase: the INTENDED gate (rz(theta), or p(theta) when ``ptype``) equals e^{i ph} times
    what was appended."""
    theta = float(theta)
    if ph is not None and ptype:
        ph[0] += theta / 2                      # p(theta) = e^{i theta/2} rz(theta)
    t = math.fmod(theta, _TWO_PI)
    if t < 0:
        t += _TWO_PI
    m = round((theta - t) / _TWO_PI)
    k = round(t / (math.pi / 2))
    if abs(t - k * math.pi / 2) < _CLIFF_TOL:
        if k == 4:
            k, t, m = 0, 0.0, m + 1
        t = k * math.pi / 2
        if ph is not None:
            ph[0] += math.pi * m - t / 2        # rz(theta) = (-1)^m rz(t) = (-1)^m e^{-i t/2} diag(1, e^{i t})
        if k == 1:
            out.append(("s", (q,), None))
        elif k == 2:
            out.append(("z", (q,), None))
        elif k == 3:
            out.append(("sdg", (q,), None))
        return
    tp = t if t <= math.pi else t - _TWO_PI
    if ph is not None:
        ph[0] += math.pi * round((theta - tp) / _TWO_PI)
    out.append(("rz", (q,), tp))


def _rx(theta, q, out, ph=None):
    out.append(("h", (q,), None)); _angle_gate(theta, q, out, ph); out.append(("h", (q,), None))


def _ry(theta, q, out, ph=None):
    out.append(("sdg", (q,), None)); out.append(("h", (q,), None)); _angle_gate(theta, q, out, ph)
    out.append(("h", (q,), None)); out.append(("s", (q,), None))


def _rzz(theta, a, b, out, ph=None):
    out.append(("cx", (a, b), None)); _angle_gate(theta, b, out, ph); out.append(("cx", (a, b), None))


def _crz(theta, a, b, out, ph=None):
    _angle_gate(theta / 2, b, out, ph); out.append(("cx", (a, b), None)); _angle_gate(-theta / 2, b, out, ph); out.append(("cx", (a, b), None))


def _cp(lam, a, b, out, ph=None):
    _angle_gate(lam / 2, a, out, ph, True); _angle_gate(lam / 2, b, out, ph, True); out.append(("cx", (a, b), None))
    _angle_gate(-lam / 2, b, out, ph, True); out.append(("cx", (a, b), None))


def lower_gate(op, qs, out, toffoli=False, ph=None):
    """Append the lowered form of ``op`` on qubit indices ``qs`` to ``out`` (items (name, qubits, angle)); return False (and append nothing)
    when the gate is not in the table, has non-numeric parameters, a condition or classical bits. ``ph`` (one-element list) accumulates the
    global phase: the gate equals e^{i ph} times the appended stream."""
    n = op.name
    if op.num_clbits or getattr(op, "condition", None) is not None:
        return False
    ps = op.params
    if n == "id":
        return True
    if n in ("barrier", "measure", "reset", "delay", "snapshot", "global_phase"):
        return False
    if any(not _is_number(p) for p in ps):
        return False
    if n in _CLIFFORD_1Q or n in _CLIFFORD_2Q:
        out.append((n, tuple(qs), None))
    elif n == "rz":
        _angle_gate(ps[0], qs[0], out, ph)
    elif n in ("p", "u1", "phase"):
        _angle_gate(ps[0], qs[0], out, ph, True)
    elif n == "t":
        _angle_gate(_PI4, qs[0], out, ph, True)
    elif n == "tdg":
        _angle_gate(-_PI4, qs[0], out, ph, True)
    elif n == "rx":
        _rx(ps[0], qs[0], out, ph)
    elif n == "ry":
        _ry(ps[0], qs[0], out, ph)
    elif n in ("u", "u3"):
        th, phi, la = ps
        _angle_gate(la, qs[0], out, ph, True); _ry(th, qs[0], out, ph); _angle_gate(phi, qs[0], out, ph, True)
    elif n == "u2":
        phi, la = ps
        _angle_gate(la, qs[0], out, ph, True); _ry(math.pi / 2, qs[0], out, ph); _angle_gate(phi, qs[0], out, ph, True)
    elif n == "rzz":
        _rzz(ps[0], qs[0], qs[1], out, ph)
    elif n == "rxx":
        out.append(("h", (qs[0],), None)); out.append(("h", (qs[1],), None)); _rzz(ps[0], qs[0], qs[1], out, ph)
        out.append(("h", (qs[0],), None)); out.append(("h", (qs[1],), None))
    elif n == "ryy":
        for q in qs:
            out.append(("sdg", (q,), None)); out.append(("h", (q,), None))
        _rzz(ps[0], qs[0], qs[1], out, ph)
        for q in qs:
            out.append(("h", (q,), None)); out.append(("s", (q,), None))
    elif n == "rzx":
        out.append(("h", (qs[1],), None)); _rzz(ps[0], qs[0], qs[1], out, ph); out.append(("h", (qs[1],), None))
    elif n in ("cp", "cu1"):
        if getattr(op, "ctrl_state", 1) != 1:
            return False
        _cp(ps[0], qs[0], qs[1], out, ph)
    elif n == "crz":
        if getattr(op, "ctrl_state", 1) != 1:
            return False
        _crz(ps[0], qs[0], qs[1], out, ph)
    elif n == "crx":
        if getattr(op, "ctrl_state", 1) != 1:
            return False
        out.append(("h", (qs[1],), None)); _crz(ps[0], qs[0], qs[1], out, ph); out.append(("h", (qs[1],), None))
    elif n == "cry":
        if getattr(op, "ctrl_state", 1) != 1:
            return False
        b = qs[1]
        out.append(("sdg", (b,), None)); out.append(("h", (b,), None)); _crz(ps[0], qs[0], b, out, ph)
        out.append(("h", (b,), None)); out.append(("s", (b,), None))
    elif toffoli and n in ("ccz", "ccx"):
        if getattr(op, "ctrl_state", None) not in (None, 3):
            return False
        a, b, c = qs
        if n == "ccx":
            out.append(("h", (c,), None))
        # ccz = exp(i pi/8 (...)): seven T-type rotations on the parities of a, b, c
        for q in (a, b, c):
            _angle_gate(_PI4, q, out, ph, True)
        for (x, y) in ((a, b), (b, c), (a, c)):
            out.append(("cx", (x, y), None)); _angle_gate(-_PI4, y, out, ph, True); out.append(("cx", (x, y), None))
        out.append(("cx", (a, c), None)); out.append(("cx", (b, c), None)); _angle_gate(_PI4, c, out, ph, True)
        out.append(("cx", (b, c), None)); out.append(("cx", (a, c), None))
        if n == "ccx":
            out.append(("h", (c,), None))
    else:
        return False
    return True


# ---------------------------------------------------------------------------------------------- regions
def split_regions(qc: QuantumCircuit, toffoli: bool = False):
    """Return a list of segments in output order: ('gate', CircuitInstruction) or ('region', stream, qubit_list, original_instructions, phase) where stream items are
    (name, qubits, angle) on circuit qubit indices. A blocker (a gate not in the table) closes the pending region when they share a qubit and is
    otherwise emitted immediately (it commutes with the whole pending region: disjoint qubits)."""
    idx = {q: i for i, q in enumerate(qc.qubits)}
    segs, cur, act, orig, rph = [], [], set(), [], [0.0]

    def flush():
        nonlocal cur, act, orig, rph
        if cur or orig:
            segs.append(("region", cur, sorted(act), orig, rph[0]))
        cur, act, orig, rph = [], set(), [], [0.0]
    for ci in qc.data:
        qs = [idx[q] for q in ci.qubits]
        tmp = []
        if lower_gate(ci.operation, qs, tmp, toffoli, rph):
            cur.extend(tmp)
            act.update(qs)
            orig.append(ci)
            continue
        if act & set(qs) or ci.clbits:
            flush()
        segs.append(("gate", ci))
    flush()
    return segs


# ---------------------------------------------------------------------------------------------- tableau
def _mul_sign(r1, r2, extra=0):
    """sign bit of i**extra * P1 * P2 for Hermitian Paulis P1=(x1,z1,s1), P2=(x2,z2,s2) given as (xmask, zmask, sign); returns (x3, z3, sign);
    the phase must come out real (products of commuting Paulis, or i times a product of anticommuting ones)."""
    x1, z1, s1 = r1
    x2, z2, s2 = r2
    x3, z3 = x1 ^ x2, z1 ^ z2
    e = (extra + (x1 & z1).bit_count() + (x2 & z2).bit_count() - (x3 & z3).bit_count() + 2 * (z1 & x2).bit_count()) % 4
    if e % 2:
        raise ValueError("non-Hermitian product")
    return x3, z3, (s1 ^ s2 ^ (e // 2)) & 1


class _Tab:
    """D = (Clifford so far)^dagger: rows hold the Hermitian Paulis D X_k D^dagger (index k) and D Z_k D^dagger (index n + k). A rotation
    exp(-i theta Z_q / 2) that comes after the Clifford C (time order) equals, up to the Clifford, the rotation about D Z_q D^dagger =
    C^dagger Z_q C placed before it, with sign included. Appending a gate g (time order) is D <- D g^dagger, a row operation."""

    def __init__(self, n):
        self.n = n
        self.rows = [[1 << k, 0, 0] for k in range(n)] + [[0, 1 << k, 0] for k in range(n)]

    def h(self, a):
        n = self.n
        self.rows[a], self.rows[n + a] = self.rows[n + a], self.rows[a]

    def _y(self, a, plus):
        """row of Y_a: i * R(X_a) R(Z_a)"""
        n = self.n
        return _mul_sign(self.rows[a], self.rows[n + a], extra=1)

    def s(self, a):                      # D <- D S^dagger: X -> -Y
        x, z, sg = self._y(a, False)
        self.rows[a] = [x, z, sg ^ 1]

    def sdg(self, a):                    # D <- D S: X -> +Y
        self.rows[a] = list(self._y(a, True))

    def cx(self, a, b):
        n, R = self.n, self.rows
        R[a] = list(_mul_sign(R[a], R[b]))
        R[n + b] = list(_mul_sign(R[n + a], R[n + b]))

    def gate(self, name, qs):
        n, R = self.n, self.rows
        if name == "h": self.h(qs[0])
        elif name == "s": self.s(qs[0])
        elif name == "sdg": self.sdg(qs[0])
        elif name == "z": R[qs[0]][2] ^= 1
        elif name == "x": R[n + qs[0]][2] ^= 1
        elif name == "y": R[qs[0]][2] ^= 1; R[n + qs[0]][2] ^= 1
        elif name == "sx": self.h(qs[0]); self.s(qs[0]); self.h(qs[0])
        elif name == "sxdg": self.h(qs[0]); self.sdg(qs[0]); self.h(qs[0])
        elif name == "cx": self.cx(*qs)
        elif name == "cz": self.h(qs[1]); self.cx(*qs); self.h(qs[1])
        elif name == "cy": self.sdg(qs[1]); self.cx(*qs); self.s(qs[1])
        elif name == "swap":
            a, b = qs
            R[a], R[b] = R[b], R[a]
            R[n + a], R[n + b] = R[n + b], R[n + a]
        else:
            raise ValueError(name)

    def z_image(self, q):
        """(xmask, zmask, sign) of C^dagger Z_q C"""
        x, z, s = self.rows[self.n + q]
        return x, z, s


def _commute(a, b):
    return ((a[0] & b[1]) ^ (a[1] & b[0])).bit_count() % 2 == 0


def _mod2pi(t):
    t = math.fmod(t, _TWO_PI)
    if t > math.pi:
        t -= _TWO_PI
    elif t <= -math.pi:
        t += _TWO_PI
    return t


def fold_stream(stream, nq):
    """Merge rotations about the same Pauli. ``stream`` items (name, qubits, angle) on indices 0..nq-1.
    Returns (new_stream, merged_count, dropped_count, phase) with stream = e^{i phase} new_stream exactly (as unitaries)."""
    dph = [0.0]
    tab = _Tab(nq)
    L = []            # alive rotations in order: [key(xm, zm), stream index]
    last = {}         # key -> position in L
    ang = {}          # stream index -> angle (signed to the stream's own frame)
    sgn = {}          # stream index -> sign of its Pauli
    dead = set()
    merged = dropped = 0
    alive_pos = []    # parallel to L: key tuples for commutation scans
    for i, (name, qs, a) in enumerate(stream):
        if name != "rz":
            tab.gate(name, qs)
            continue
        xm, zm, s = tab.z_image(qs[0])
        key = (xm, zm)
        ang[i] = a
        sgn[i] = s
        j = last.get(key)
        if j is not None:
            # L[j] is the previous same-Pauli rotation; every alive rotation after it must commute with P
            ok = True
            for t in range(j + 1, len(L)):
                if L[t] is not None and not _commute(L[t][0], key):
                    ok = False
                    break
            if ok:
                jj = L[j][1]
                ang[jj] = ang[jj] + (1 if sgn[jj] == s else -1) * a
                dead.add(i)
                merged += 1
                if abs(_mod2pi(ang[jj])) < _CLIFF_TOL:
                    dead.add(jj); dropped += 1
                    dph[0] += math.pi * round(ang[jj] / _TWO_PI)    # a rotation by 2 pi m about any Pauli is (-1)^m
                    L[j] = None
                    del last[key]
                continue
        last[key] = len(L)
        L.append((key, i))
    out = []
    for i, (name, qs, a) in enumerate(stream):
        if i in dead:
            continue
        if name == "rz":
            tmp = []
            _angle_gate(ang[i], qs[0], tmp, dph)    # rz(0 mod 2 pi) vanishes, a Clifford angle becomes a Clifford gate; phase booked
            out.extend((n2, q2, a2) for n2, q2, a2 in tmp)
        else:
            out.append((name, qs, a))
    return out, merged, dropped, dph[0]


def stream_to_circuit(stream, nq):
    qc = QuantumCircuit(nq)
    for name, qs, a in stream:
        if name == "rz":
            qc.rz(a, qs[0])
        else:
            getattr(qc, name)(*qs)
    return qc


def _net(stream, nq):
    """Pauli network [(label, qubits, angle)] of the rz gates of ``stream`` (Litinski frame), in order."""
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
    return net


def _synth_clifford_net(stream, nq):
    """Rustiq network with ``upto_clifford=True`` plus ONE Clifford (Qiskit's Clifford synthesis) for what Rustiq left out. Equal to the stream up to a
    global phase. (Rustiq's own Clifford resynthesis, ``resynth_clifford_method=2``, was tried and NOT used: in Qiskit 2.6.3 it returns a circuit that
    differs from the network by a Clifford.)"""
    from qiskit.quantum_info import Clifford
    from qiskit.synthesis import synth_clifford_full, synth_pauli_network_rustiq
    net = _net(stream, nq)
    W = synth_pauli_network_rustiq(nq, net, optimize_count=True, preserve_order=True, upto_clifford=True)
    K = QuantumCircuit(nq)
    for ci in W.data:
        if not ci.operation.params:
            K.append(ci.operation, [W.find_bit(q).index for q in ci.qubits])
    C = QuantumCircuit(nq)
    for name, qs, a in stream:
        if name != "rz":
            getattr(C, name)(*qs)
    M = Clifford(K).adjoint().compose(Clifford(C))        # first K^dagger, then C
    out = W.copy()
    out.compose(synth_clifford_full(M), inplace=True)
    out.global_phase = 0.0
    return out


def _local_cz(qc):
    """Two-qubit cost of a small circuit: cz count after Qiskit level 3 (all-to-all, basis cz, rz, sx, x, seed 0). Deterministic."""
    from qiskit import transpile
    return transpile(qc, basis_gates=["cz", "rz", "sx", "x"], optimization_level=3, seed_transpiler=0).count_ops().get("cz", 0)


CHUNK = 24        # rotations per chunk of the chunked variant


def _synth_greedy(stream, nq):
    from .greedy import synth_greedy
    return synth_greedy(stream, nq)


def synth_stream(stream, nq, chunk=0, guard=False, method="rustiq"):
    """Pauli-network synthesis of a stream. Returns a QuantumCircuit on nq qubits (equal to the stream up to a global phase), or None when the stream
    has no rotation.
    ``chunk`` > 0 cuts the stream after every ``chunk`` rotations and synthesises each piece on its own (each piece is a standalone stream: its own
    Pauli frame); with ``guard`` each piece is replaced by the original piece when the original piece costs no more two-qubit gates after Qiskit's
    level-3 compile of the piece alone (``_local_cz``; ties keep the original). The result is then never worse than the stream piece by piece."""
    if not any(n == "rz" for n, _, _ in stream):
        return None
    fn = _synth_greedy if method == "greedy" else _synth_clifford_net
    if not chunk:
        return fn(stream, nq)
    pieces, cur, cnt = [], [], 0
    for it in stream:
        cur.append(it)
        if it[0] == "rz":
            cnt += 1
            if cnt % chunk == 0:
                pieces.append(cur)
                cur = []
    if cur:
        pieces.append(cur)
    out = QuantumCircuit(nq)
    for pc in pieces:
        orig = stream_to_circuit(pc, nq)
        s = fn(pc, nq) if any(n == "rz" for n, _, _ in pc) else None
        if s is None or (guard and _local_cz(s) >= _local_cz(orig)):
            s = orig
        out.compose(s, inplace=True)
    out.global_phase = 0.0
    return out


def _emit(qc_out, stream_circ, qubits, qmap):
    for ci in stream_circ.data:
        qc_out._append(CircuitInstruction(ci.operation, tuple(qmap[qubits[stream_circ.find_bit(q).index]] for q in ci.qubits), ()))


def _phase_possible(a: QuantumCircuit, b: QuantumCircuit):
    """True when ``_region_phase`` can be attempted (size and gate types); it may still return None if the circuits are not equal up to a phase."""
    return not (a.num_qubits > PHASE_MAX_QUBITS or a.num_clbits or b.num_clbits or any(
        not hasattr(ci.operation, "to_matrix") and ci.operation.name != "barrier" for ci in list(a.data) + list(b.data)))


def _region_phase(a: QuantumCircuit, b: QuantumCircuit):
    """phase rho with a = e^{i rho} b (unitary circuits on the same qubits), from one fixed random state; None if not possible or not equal up to phase"""
    import cmath
    from qiskit.quantum_info import random_statevector
    n = a.num_qubits
    if not _phase_possible(a, b):
        return None
    try:
        v = random_statevector(2 ** n, seed=20261210)
        z = np.vdot(v.evolve(b).data, v.evolve(a).data)
        return cmath.phase(z) if abs(abs(z) - 1) < 1e-6 else None
    except Exception:
        return None


# variant -> (chunk, guard) for synth_stream: 'synth' the whole region; 'synthc' the region cut into pieces of CHUNK rotations with a per-piece guard against the
# original piece
# 'gsynth': the whole region by our own greedy synthesiser (``greedy.py``; option set in ``greedy.PARAMS``, overridable with the GREEDY_PARAMS environment variable)
_SYNTH = {"synth": (0, False), "synthc": (CHUNK, True), "gsynth": (0, False, "greedy")}


def rewrite(qc: QuantumCircuit, variant: str = "fold", toffoli: bool = False, min_gates: int = 2, stats: dict | None = None, V=None,
            max_rotations: int = 4000, defer_phase: bool = False):
    """Return ``qc`` with every region rewritten by ``variant`` ('fold', 'synth' or 'synthc'), or ``qc`` itself when nothing changed.
    The result equals ``qc`` up to a global phase; ``stats['phase_exact']`` says whether the output's global_phase was set so that it equals
    ``qc`` exactly: always for 'fold' (the phase is booked analytically), for 'synth' only for regions of at most PHASE_MAX_QUBITS qubits
    (found by comparing the region on one random state). ``stats['skipped']`` lists regions left alone because of ``max_rotations`` (synth).
    ``defer_phase``: do not compute the per-region phase of synth candidates (it costs a state-vector evolution per region); the (folded stream, result)
    circuits of those regions are returned in ``stats['pending_phase']`` and ``finish_phase`` adds the phase to the result later (only the candidate that is kept needs it)."""
    segs = split_regions(qc, toffoli)
    out = qc.copy_empty_like()
    changed = False
    nreg = nmerged = ndropped = 0
    phase_exact = True
    skipped = []
    pending = []
    for sg in segs:
        if sg[0] == "gate":
            out._append(sg[1])
            continue
        _, stream, qubits, orig, rph = sg
        pos = {q: i for i, q in enumerate(qubits)}
        local = [(n, tuple(pos[q] for q in qs), a) for n, qs, a in stream]
        nreg += 1
        res = None
        extra = 0.0
        if sum(1 for n, _, _ in local if n == "rz") >= min_gates - 1:
            try:
                folded, m, d, dph = fold_stream(local, len(qubits))
                nmerged += m; ndropped += d
                if variant == "fold":
                    if m:
                        res = stream_to_circuit(folded, len(qubits))
                        extra = rph + dph
                else:
                    if sum(1 for n, _, _ in folded if n == "rz") > max_rotations:
                        skipped.append(f"synth region with {sum(1 for n, _, _ in folded if n == 'rz')} rotations (limit {max_rotations})")
                    else:
                        res = synth_stream(folded, len(qubits), *_SYNTH[variant])
                        if res is not None and defer_phase:
                            ref = stream_to_circuit(folded, len(qubits))
                            if _phase_possible(ref, res):
                                pending.append((ref, res))
                                extra = rph + dph
                            else:
                                phase_exact = False
                                extra = rph + dph
                        elif res is not None:
                            rho = _region_phase(stream_to_circuit(folded, len(qubits)), res)
                            if rho is None:
                                phase_exact = False
                                extra = rph + dph
                            else:
                                extra = rph + dph + rho
            except Exception as ex:      # a failed region is left as it was
                if stats is not None:
                    stats.setdefault("errors", []).append(type(ex).__name__ + ": " + str(ex)[:120])
                res = None
        if res is None:
            for ci in orig:
                out._append(ci)
        else:
            if V is not None:
                _verify_region(V, orig, res, qubits, qc, variant, extra if (variant == "fold" or phase_exact) else 0.0)
            changed = True
            out.global_phase += extra
            _emit(out, res, qubits, qc.qubits)
    if stats is not None:
        stats.update(regions=nreg, merged=nmerged, dropped=ndropped, phase_exact=phase_exact, skipped=skipped,
                     pending_phase=pending)
    return out if changed else qc


def finish_phase(cand: QuantumCircuit, pending):
    """Complete the global phase of a ``rewrite(..., defer_phase=True)`` result: add the phase of every pending region. Returns (circuit, exact);
    ``exact`` is False when a region's phase could not be found (the circuit is then equal to the source only up to a global phase)."""
    if not pending:
        return cand, True
    out = cand.copy()
    exact = True
    for a, b in pending:
        rho = _region_phase(a, b)
        if rho is None:
            exact = False
        else:
            out.global_phase += rho
    return out, exact


def _verify_region(V, orig, res, qubits, qc, variant, delta=0.0):
    """verify mode: the region's original gates against the replacement. Exact (dense unitary) up to 12 qubits; for 13..20 qubits a comparison on
    random states, recorded as unverified (it is a test, not a proof); a mismatch raises (strict) in both cases."""
    from .verify import DENSE_MAX, RewriteVerificationError
    idx = {q: i for i, q in enumerate(qc.qubits)}
    before = [(ci.operation, tuple(idx[q] for q in ci.qubits)) for ci in orig]
    after = [(ci.operation, tuple(qubits[res.find_bit(q).index] for q in ci.qubits)) for ci in res.data]
    what = f"{variant} region on {len(qubits)} qubits, {len(orig)} gates"
    if len(qubits) <= DENSE_MAX:
        V.check_ops("P", before, after, delta, what=what)
        return
    res_ = dict(ok=None, n=len(qubits), reason=f"{len(qubits)} qubits (more than {DENSE_MAX}); " + ("random-state check only" if len(qubits) <= 20 else "not checked"), method=None, phase_exact=None)
    if len(qubits) <= 20:
        from qiskit.quantum_info import Statevector, random_statevector
        pos = {q: i for i, q in enumerate(qubits)}
        a, b = QuantumCircuit(len(qubits)), QuantumCircuit(len(qubits))
        for op, qs in before:
            a.append(op, [pos[q] for q in qs])
        for op, qs in after:
            b.append(op, [pos[q] for q in qs])
        ok = True
        for sd in (1, 2):
            v = random_statevector(2 ** len(qubits), seed=sd)
            x, y = v.evolve(a).data, v.evolve(b).data
            ok = ok and abs(abs(np.vdot(x, y)) - 1) < 1e-8
        if not ok:
            res_.update(ok=False)
        else:
            res_["reason"] += " (equal on 2 random states)"
    V._record("P", res_, what)


PHASE_MAX_QUBITS = 16


def fix_global_phase(ref: QuantumCircuit, cand: QuantumCircuit):
    """Return (cand with global_phase corrected so that it equals ``ref`` exactly, True) when both are unitary circuits on at most PHASE_MAX_QUBITS
    qubits (compared on one fixed random state), else (cand, False). Valid only if cand equals ref up to a phase."""
    rho = _region_phase(ref, cand)
    if rho is None:
        return cand, False
    out = cand.copy()
    out.global_phase = float(out.global_phase + rho)
    return out, True
