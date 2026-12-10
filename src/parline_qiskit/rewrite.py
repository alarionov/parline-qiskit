"""ParlineToffoliRewrite: a transpiler pass for Toffoli-heavy circuits, meant to run BEFORE Qiskit expands
three-qubit gates (the first thing the default init stage does at optimization levels 2 and 3).

Four independent, switchable steps (all exact: the circuit unitary is unchanged and the global phase is tracked, so the
circuit equals the input exactly; step 0 first inlines user-defined gates):

A  ``cancel``         Cancel mutually inverse pairs of unexpanded gates (ccx, ccz, cswap, c3x, c4x, mcx, rccx ...),
                      also through commuting gates and through self-inverse one-qubit pairs between them.
                      This is Qiskit's own CommutativeInverseCancellation, run early, after the operands of symmetric
                      gates (ccx controls, ccz, cswap targets, mcx controls) are put in index order so that
                      ``ccx(0,1,2); ccx(1,0,2)`` is recognised.
B  ``table``          Replace a recognised sequence of up to 3 three-qubit gates (with cx/x/cz/swap between) on at
                      most 5 qubits by a stored cheaper circuit. The table is data (``data/rewrite_table.json``);
                      every entry is verified with Operator equivalence on load and unverifiable entries are refused.
D  ``resynth``        (OFF by default) replace a block on 3 qubits (h,t,s,x,y,z,sx,cx,cz,swap,ccx,ccz,cswap with at least one
                      three-qubit gate) whose unitary is in data/block_table.json by the stored circuit, verified equal,
                      only when it has fewer cz than the block costs stock (recorded in the table). Skipped for circuits with
                      3 or fewer active qubits.
C  ``relative_phase`` (OFF by default)  ccx(a,b,t) M ccx(a,b,t) -> rccx(a,b,t) M rccx(a,b,t)^dagger when
                      every gate of M that touches a, b or t is diagonal in the computational basis on the qubits it
                      shares with {a, b, t} (see ``_step_c`` for the proof).

C2 ``relphase_chain`` (OFF by default) generalises C: in a stretch of gates that only permute basis states (ccx, cx, x, swap)
                      or are diagonal, replace a set of ccx by rccx / rccx^dagger when an exact truth-table check over the
                      stretch shows the introduced phases cancel (Barenco ladders).
E  ``phase_poly``     (OFF by default) regions of cx/x/swap/diagonal gates are resynthesised with Qiskit's GraySynth
                      (synth_cnot_phase_aam) + PMH, kept only when cheaper at level 3. ``pp_expand`` first expands the
                      remaining ccx/rccx/ccz/cswap to Clifford+T so more regions are visible.
``optimize_safe`` compiles both the input and the rewrite and returns the cheaper input.
``verify=True`` (``optimize(..., verify=True)``, ``optimize_verified``): every rewrite is checked exactly on its own window, see verify.py.
``coupling_map`` / ``target`` (given by the init-stage plugins from the PassManagerConfig): see ``routed_pp`` of the pass.
init methods: ``parline`` (A,B), ``parline_relphase`` (+C), ``parline_full`` (+D), ``parline_c2pp`` (+C2, E; the recommended
unguarded configuration), ``parline_max`` (+E with Toffoli expansion; measured slightly worse), ``parline_guard`` (parline_c2pp kept only
if the whole nested compilation for this target and seed has fewer two-qubit gates than for the input), ``parline_pauli``
(parline_c2pp plus step P, below, kept only if its nested compilation is strictly cheaper than plain parline_c2pp's).

P  ``pauli``          (OFF by default; ``pauli="fold"|"synth"``, ``init_method="parline_pauli"``) regions of Clifford gates and rotations
                      (rz, rx, ry, p, u, t, rzz, rxx, ryy, rzx, cp, crz, crx, cry) are written as Pauli rotations followed by a Clifford,
                      rotations about equal Paulis are merged when everything between them commutes with the Pauli, and the result is either
                      the original gate list with fewer rotations (``fold``) or a Rustiq Pauli network plus one synthesised Clifford
                      (``synth``). See ``pauli.py``. Exact up to a GLOBAL PHASE, which is not preserved.

No network access, nothing is exec'd or eval'd; table circuits are parsed with qiskit.qasm2.
"""
from __future__ import annotations

import hashlib
import itertools
import json
import os
import re
import warnings
from bisect import bisect_right
from functools import lru_cache
from importlib import resources

import numpy as np
from qiskit import QuantumCircuit, qasm2
from qiskit.circuit import CircuitInstruction
from qiskit.circuit.library import CCXGate, RCCXGate
from qiskit.converters import circuit_to_dag, dag_to_circuit
from qiskit.quantum_info import Operator
from qiskit.transpiler import PassManager
from qiskit.transpiler.basepasses import TransformationPass
from qiskit.transpiler.passes import CommutativeInverseCancellation
from qiskit.transpiler.preset_passmanagers.plugin import PassManagerStagePlugin

from .verify import RewriteVerificationError, VerifyReport, Verifier, _Model, verify_window

__all__ = ["ParlineToffoliRewrite", "optimize_safe", "optimize_verified", "VerifyReport", "RewriteVerificationError", "verify_window", "ParlineInitPassManager", "ParlineRelPhaseInitPassManager", "ParlineFullInitPassManager", "ParlineMaxInitPassManager", "ParlineGuardInitPassManager", "ParlineC2PPInitPassManager", "optimize",
           "load_table", "TableError", "default_table_path"]

TOL = 1e-9
MAX_QUBITS = 5          # step B window width
MAX_3Q = 3              # step B: at most this many three-qubit gates in a window
MAX_WINDOW_GATES = 16
LOOKAHEAD = 256         # step B: how many later instructions a window may reach over
_NAIVE = {"ccx": 6, "ccz": 6, "cswap": 7, "c3x": 14, "cx": 1, "cz": 1, "x": 0, "swap": 3}
_TOKEN = re.compile(r"^(c3x|ccx|ccz|cswap|cx|cz|swap|x)(\d+)$")


class TableError(ValueError):
    """An entry of the rewrite table could not be verified."""


def default_table_path() -> str:
    return str(resources.files("parline_qiskit").joinpath("data/rewrite_table.json"))


# ------------------------------------------------------------------------------------------ gate classification
def _kind(op):
    """Pattern name of a plain, all-controls-on, unconditioned gate, else None."""
    if op.num_clbits or getattr(op, "condition", None) is not None:
        return None
    n = op.name
    cs = getattr(op, "ctrl_state", None)
    if n == "ccx" and cs == 3:
        return "ccx"
    if n == "cx" and cs == 1:
        return "cx"
    if n == "cz" and cs == 1:
        return "cz"
    if n == "mcx" and op.num_qubits == 4 and cs == 7:
        return "c3x"
    if n == "cswap" and cs == 1:
        return "cswap"
    if n in ("x", "ccz", "swap"):
        return n
    return None


_SIZE = {"ccx": 3, "ccz": 3, "cswap": 3, "c3x": 4, "cx": 2, "cz": 2, "x": 1, "swap": 2}


def _norm(name, qs):
    if name in ("ccx", "c3x"):
        return tuple(sorted(qs[:-1])) + (qs[-1],)
    if name in ("ccz", "cz", "swap"):
        return tuple(sorted(qs))
    if name == "cswap":
        return (qs[0],) + tuple(sorted(qs[1:]))
    return tuple(qs)


def _token(name, qs):
    return name + "".join(str(q) for q in qs)


def _parse_pattern(pattern: str):
    out = []
    for t in pattern.split():
        m = _TOKEN.match(t)
        if not m:
            raise TableError(f"bad pattern token {t!r}")
        qs = tuple(int(c) for c in m.group(2))
        if len(qs) != _SIZE[m.group(1)] or len(set(qs)) != len(qs):
            raise TableError(f"bad pattern token {t!r}")
        out.append((m.group(1), qs))
    return out


def _pattern_circuit(gates) -> QuantumCircuit:
    n = max(q for _, qs in gates for q in qs) + 1
    qc = QuantumCircuit(n)
    for name, qs in gates:
        if name == "ccx":
            qc.ccx(*qs)
        elif name == "ccz":
            qc.ccz(*qs)
        elif name == "cswap":
            qc.cswap(*qs)
        elif name == "c3x":
            qc.mcx(list(qs[:3]), qs[3])
        elif name == "cx":
            qc.cx(*qs)
        elif name == "cz":
            qc.cz(*qs)
        elif name == "swap":
            qc.swap(*qs)
        else:
            qc.x(qs[0])
    return qc


def _layered(gates, perm):
    """Gates relabelled by perm, operands normalised, ASAP layers, each layer sorted -> tuple of tokens."""
    last = {}
    layers = []
    for name, qs in gates:
        q2 = _norm(name, [perm[q] for q in qs])
        lv = 1 + max((last.get(q, -1) for q in q2), default=-1)
        lv = max(lv, 0)
        for q in q2:
            last[q] = lv
        while len(layers) <= lv:
            layers.append([])
        layers[lv].append(_token(name, q2))
    return tuple(t for layer in layers for t in sorted(layer))


@lru_cache(maxsize=None)
def _canon(raw: tuple):
    """raw: tuple of (name, qubits) with labels 0..k-1. Returns (key string, perm) minimising the layered form
    over all relabellings; perm[raw label] = canonical label."""
    k = 1 + max(q for _, qs in raw for q in qs)
    best, bperm = None, None
    for p in itertools.permutations(range(k)):
        c = _layered(raw, p)
        if best is None or c < best:
            best, bperm = c, p
    return " ".join(best), bperm


def _canon_key(pattern: str) -> str:
    return _canon(tuple(_parse_pattern(pattern)))[0]


# ------------------------------------------------------------------------------------------ the table
class _Entry:
    __slots__ = ("key", "repl", "cz", "phase", "baseline", "ident", "inverse")

    def __init__(self, key, repl, cz, phase, baseline, ident, inverse):
        self.key, self.repl, self.cz, self.phase, self.baseline, self.ident, self.inverse = (
            key, repl, cz, phase, baseline, ident, inverse)


def _equiv_phase(a: QuantumCircuit, b: QuantumCircuit):
    """If a == e^{i phi} b as unitaries return phi, else None."""
    A, B = Operator(a).data, Operator(b).data
    if A.shape != B.shape:
        return None
    k = int(np.argmax(np.abs(B)))
    z = A.flat[k] / B.flat[k]
    if abs(abs(z) - 1) > 1e-6:
        return None
    z /= abs(z)
    if np.abs(A - z * B).max() > TOL:
        return None
    return float(np.angle(z))


def _entry_hash(pattern, qasm):
    return hashlib.sha256(json.dumps({"pattern": pattern, "qasm": qasm}, sort_keys=True).encode()).hexdigest()


def _cz_count(qc: QuantumCircuit) -> int:
    ops = qc.count_ops()
    for k in ops:
        if k not in ("cz", "cx", "u", "u3", "rz", "sx", "x", "h", "s", "sdg", "t", "tdg", "ry", "rx", "id", "u1", "u2", "p"):
            raise TableError(f"replacement contains unsupported gate {k!r}")
    return ops.get("cz", 0) + ops.get("cx", 0)


def _build_entries(rec):
    """Verify one JSON record; return list of _Entry (forward, and inverse when its key differs)."""
    pattern, qasm = rec["pattern"], rec["qasm"]
    if _entry_hash(pattern, qasm) != rec["sha256"]:
        raise TableError("hash mismatch")
    gates = _parse_pattern(pattern)
    key, _ = _canon(tuple(gates))
    if key != pattern:
        raise TableError("pattern is not in canonical form")
    pc = _pattern_circuit(gates)
    if pc.num_qubits > MAX_QUBITS or sum(_SIZE[n] >= 3 for n, _ in gates) > MAX_3Q:
        raise TableError("pattern too large")
    if pc.num_qubits != rec["qubits"] or len({q for _, qs in gates for q in qs}) != pc.num_qubits:
        raise TableError("qubit count does not match the pattern")
    rc = qasm2.loads(qasm, custom_instructions=qasm2.LEGACY_CUSTOM_INSTRUCTIONS)
    if rc.num_qubits != pc.num_qubits:
        raise TableError("replacement has a different number of qubits")
    cz = _cz_count(rc)
    if cz != rec["cz"]:
        raise TableError(f"recorded cz {rec['cz']} but the replacement has {cz}")
    phi = _equiv_phase(pc, rc)
    if phi is None:
        raise TableError("replacement is not equivalent to the pattern")
    naive = sum(_NAIVE[n] for n, _ in gates)
    out = []

    def mk(k, circ, ph, stock, ident, inv):
        base = naive if stock is None else min(naive, int(stock))
        if cz < base:
            out.append(_Entry(k, circ, cz, ph, base, ident, inv))

    mk(key, rc, phi, rec.get("stock_cz"), rec.get("id", key), False)
    inv_gates = list(reversed(gates))
    ikey, _ = _canon(tuple(inv_gates))
    if ikey != key:
        ic = rc.inverse()
        ipc = _pattern_circuit(inv_gates)
        iphi = _equiv_phase(ipc, ic)
        if iphi is None:
            raise TableError("inverse replacement is not equivalent to the inverse pattern")
        # the inverse pattern is stored under its own canonical key; relabel the replacement to that key
        gk, perm = _canon(tuple(inv_gates))
        relab = QuantumCircuit(ic.num_qubits, global_phase=ic.global_phase)
        for ci in ic.data:
            relab.append(ci.operation, [perm[ic.find_bit(q).index] for q in ci.qubits])
        ph2 = _equiv_phase(_pattern_circuit(_parse_pattern(ikey)), relab)
        if ph2 is None:
            raise TableError("relabelled inverse replacement is not equivalent")
        mk(ikey, relab, ph2, rec.get("stock_cz_inverse", rec.get("stock_cz")), rec.get("id", key) + "^-1", True)
    return out


def load_table(path: str | None = None, strict: bool = False):
    """Load and verify a rewrite table. Returns (dict key -> best _Entry, list of (id, reason) for refused entries).

    Entries that fail verification are refused (with a warning, or TableError when strict)."""
    path = path or default_table_path()
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    table, refused = {}, []
    for rec in data.get("entries", []):
        try:
            for e in _build_entries(rec):
                cur = table.get(e.key)
                if cur is None or e.cz < cur.cz:
                    table[e.key] = e
        except Exception as ex:  # noqa: BLE001  any failure means: refuse this entry
            refused.append((rec.get("id", "?"), f"{type(ex).__name__}: {ex}"))
            if strict:
                raise
            warnings.warn(f"parline_qiskit: refused rewrite-table entry {rec.get('id', '?')}: {ex}")
    return table, refused


@lru_cache(maxsize=4)
def _cached_table(path):
    return load_table(path)[0]


# ------------------------------------------------------------------------------------------ step 0: user gates
MAX_EXPAND_DEPTH = 8
MAX_EXPAND_GATES = 2_000_000
_STD_NAMES = None


def _is_user_gate(op) -> bool:
    """A gate defined by the user (QASM `gate majority ...`, QuantumCircuit.to_gate()): not a Qiskit library class,
    unitary, with a definition."""
    global _STD_NAMES
    if _STD_NAMES is None:
        from qiskit.circuit.library import get_standard_gate_name_mapping
        _STD_NAMES = set(get_standard_gate_name_mapping())
    if op.name in _STD_NAMES or op.num_clbits or getattr(op, "_directive", False):
        return False
    if type(op).__module__.startswith("qiskit.circuit.library") or type(op).__module__.startswith("qiskit.circuit.controlflow"):
        return False
    if op.name in ("measure", "reset", "barrier", "delay", "store", "initialize") or hasattr(op, "blocks"):
        return False
    try:
        return getattr(op, "condition", None) is None and op.definition is not None
    except Exception:  # noqa: BLE001
        return False


def _expand_user_gates(qc: QuantumCircuit, V=None) -> QuantumCircuit:
    """Inline user-defined gates that have a definition (recursively, depth <= 8). Exact; global phase kept.
    Library gates (ModularAdder, MCX ...) are left alone so that high-level-synthesis plugins still see them."""
    if not any(_is_user_gate(ci.operation) for ci in qc.data):
        return qc

    def expand(src, depth):
        out = src.copy_empty_like()
        for ci in src.data:
            op = ci.operation
            if depth < MAX_EXPAND_DEPTH and _is_user_gate(op):
                d = expand(op.definition, depth + 1)
                qmap = dict(zip(d.qubits, ci.qubits))
                out.global_phase += d.global_phase
                if V is not None:      # window = the gate against its (fully expanded) definition
                    ints = {q: i for i, q in enumerate(src.qubits)}
                    V.check_ops("U", [(op, tuple(ints[q] for q in ci.qubits))],
                                [(x.operation, tuple(ints[qmap[q]] for q in x.qubits)) for x in d.data],
                                d.global_phase, what=op.name)
                for dci in d.data:
                    out._append(CircuitInstruction(dci.operation, tuple(qmap[q] for q in dci.qubits), ()))
            else:
                out._append(ci)
        return out
    out = expand(qc, 0)
    if len(out.data) > MAX_EXPAND_GATES:
        return qc
    return out


# ------------------------------------------------------------------------------------------ step A
_SYM_NAMES = {"ccx", "ccz", "cswap", "mcx"}


def _normalise_operands(qc: QuantumCircuit) -> QuantumCircuit:
    """Sort the operands of symmetric gates (ccx/c3x/c4x/mcx controls, ccz all, cswap targets) by qubit index."""
    out = qc.copy_empty_like()
    idx = {q: i for i, q in enumerate(qc.qubits)}
    for ci in qc.data:
        op, qs = ci.operation, ci.qubits
        if op.name in _SYM_NAMES and not op.num_clbits and getattr(op, "condition", None) is None:
            cs = getattr(op, "ctrl_state", None)
            if op.name == "ccz" and cs == 3:
                qs = tuple(sorted(qs, key=idx.__getitem__))
            elif op.name == "cswap" and cs == 1:
                qs = (qs[0],) + tuple(sorted(qs[1:], key=idx.__getitem__))
            elif op.name in ("ccx", "mcx") and cs == (1 << (op.num_qubits - 1)) - 1:
                qs = tuple(sorted(qs[:-1], key=idx.__getitem__)) + (qs[-1],)
        out._append(CircuitInstruction(op, qs, ci.clbits))
    return out


def _step_a(qc: QuantumCircuit, V=None) -> QuantumCircuit:
    """Operand-normalise, cancel with Qiskit's CommutativeInverseCancellation, then put the surviving gates back in
    their original operand order. (Normalising permanently is not free: stock level 3 synthesises ccx(1,0,t) and
    ccx(0,1,t) with different cz counts in about 1 random circuit in 8, so survivors keep the user's order.)"""
    norm = _normalise_operands(qc)
    orig_dag = circuit_to_dag(qc)
    # node ids are assigned in instruction order, so they agree between the two DAGs
    orig_q = {n._node_id: n.qargs for n in orig_dag.op_nodes()}
    dag = circuit_to_dag(norm)
    if len(orig_q) != len(dag.op_nodes()):  # pragma: no cover
        return qc
    CommutativeInverseCancellation().run(dag)
    if len(dag.op_nodes()) == len(orig_q):
        return qc               # nothing cancelled: return the user's circuit untouched
    out = qc.copy_empty_like()
    out.global_phase = dag.global_phase
    for n in dag.topological_op_nodes():
        out._append(CircuitInstruction(n.op, orig_q[n._node_id], n.cargs))
    if V is not None:
        rank = {nid: i for i, nid in enumerate(sorted(orig_q))}
        kept = {rank[n._node_id] for n in dag.op_nodes()}
        declined = V.cancellations(qc, sorted(set(range(len(rank))) - kept), out)
        if declined is not None:       # some cancelled gates could not be proved: they stay (counted as declined)
            return declined
    return out


# ------------------------------------------------------------------------------------------ step B
def _verify_replacements(V, step, qc, done, out):
    """Steps B and D: window = the replaced gates (plus gates on a path between them), replacement placed at the last gate."""
    model = _Model(qc)
    qidx = {q: i for i, q in enumerate(qc.qubits)}
    total = 0.0
    for gates, last, e, lab, delta in done:
        new = [(op, tuple(qidx[q] for q in qs)) for op, qs in _repl_ops(e, lab, qc)]
        res = V.apply(step, model, gates, {last: new}, delta, what=f"{len(gates)} gates", moved=True)
        total += delta
    V.finish(step, model, out, out.global_phase - qc.global_phase - total)


def _repl_ops(e, lab, qc):
    """The gates of table entry ``e`` placed on the circuit qubits ``lab`` (canonical label -> qubit index)."""
    return [(rc.operation, tuple(qc.qubits[lab[e.repl.find_bit(q).index]] for q in rc.qubits)) for rc in e.repl.data]


def _step_b(qc: QuantumCircuit, table, min_3q: int = 1, V=None) -> QuantumCircuit:
    if not table:
        return qc
    data = list(qc.data)
    n = len(data)
    qidx = {q: i for i, q in enumerate(qc.qubits)}
    kinds, qsets = [], []
    for ci in data:
        kinds.append(_kind(ci.operation))
        qsets.append(tuple(qidx[q] for q in ci.qubits))
    consumed = [False] * n
    replace_at = {}      # index -> (entry, mapping canonical label -> circuit qubit index)
    removed = set()
    done = []
    phase = 0.0
    for s in range(n):
        if consumed[s] or kinds[s] is None:
            continue
        # grow a window starting at s
        Q = set()
        blocked = set()
        win = []
        raw_lab = {}
        raw = []
        n3 = 0
        best = None
        steps = 0
        j = s
        while j < n and steps < LOOKAHEAD:
            steps += 1
            qs = qsets[j]
            if consumed[j]:
                # a gate already rewritten acts as a hard blocker on its qubits
                if Q.intersection(qs):
                    break
                blocked.update(qs)
                j += 1
                continue
            if not Q.intersection(qs) and j != s:
                blocked.update(qs)
                j += 1
                continue
            if kinds[j] is None or blocked.intersection(qs):
                break
            newq = set(qs) - Q
            if len(Q) + len(newq) > MAX_QUBITS or len(win) >= MAX_WINDOW_GATES:
                break
            is3 = _SIZE[kinds[j]] >= 3
            if is3 and n3 >= MAX_3Q:
                break
            Q |= newq
            for q in qs:
                if q not in raw_lab:
                    raw_lab[q] = len(raw_lab)
            win.append(j)
            raw.append((kinds[j], tuple(raw_lab[q] for q in qs)))
            n3 += is3
            if n3 >= min_3q:
                key, perm = _canon(tuple(raw))
                e = table.get(key)
                if e is not None:
                    gain = e.baseline - e.cz
                    if best is None or gain >= best[0]:
                        best = (gain, len(win), e, perm, dict(raw_lab))
            j += 1
        if best is None:
            continue
        gain, w, e, perm, lab = best
        gates = win[:w]
        inv_lab = {perm[r]: q for q, r in lab.items()}   # canonical label -> circuit qubit index
        for g in gates:
            consumed[g] = True
            removed.add(g)
        last = gates[-1]
        replace_at[last] = (e, inv_lab)
        phase += e.phase + e.repl.global_phase
        done.append((gates, last, e, inv_lab, e.phase + e.repl.global_phase))
    if not replace_at:
        return qc
    out = qc.copy_empty_like()
    for i, ci in enumerate(data):
        if i in replace_at:
            e, lab = replace_at[i]
            for op, qs in _repl_ops(e, lab, qc):
                out._append(CircuitInstruction(op, qs, ()))
        elif i not in removed:
            out._append(ci)
    # pattern = e^{i phi} * Operator(replacement) and Operator(replacement) = e^{i g} * (product of its gates)
    out.global_phase = qc.global_phase + phase
    if V is not None:
        _verify_replacements(V, "B", qc, done, out)
    return out


# ------------------------------------------------------------------------------------------ step C
_DIAG_CACHE = {}


def _diag_positions(op):
    """Set of operand positions p such that the gate is diagonal in the computational basis of operand p
    (i.e. it never changes that qubit's basis state; it may apply a phase that depends on it).
    None if the gate is not a plain unitary with a known matrix of at most 5 qubits."""
    if op.num_clbits or getattr(op, "condition", None) is not None or getattr(op, "_directive", False):
        return None
    if op.num_qubits > 5:
        return None
    try:
        params = tuple(float(p) for p in op.params)
    except (TypeError, ValueError):
        return None
    key = (type(op).__name__, op.name, params, op.num_qubits, getattr(op, "ctrl_state", None))
    if key in _DIAG_CACHE:
        return _DIAG_CACHE[key]
    try:
        U = Operator(op).data
    except Exception:  # noqa: BLE001
        _DIAG_CACHE[key] = None
        return None
    k = op.num_qubits
    idx = np.arange(1 << k)
    res = set()
    for p in range(k):
        differ = ((idx[:, None] ^ idx[None, :]) >> p) & 1
        if np.abs(U[differ == 1]).max(initial=0.0) < 1e-12:
            res.add(p)
    _DIAG_CACHE[key] = res
    return res


@lru_cache(maxsize=1)
def _rccx_orientation():
    """Return True if rccx = D ccx with D diagonal (then ccx M ccx == rccx^dagger M rccx for admissible M, and the
    circuit order is [rccx, M, rccx^dagger]); False if rccx = ccx D (order [rccx^dagger, M, rccx])."""
    R, C = Operator(RCCXGate()).data, Operator(CCXGate()).data
    A = R @ C.conj().T
    if np.abs(A - np.diag(np.diag(A))).max() < TOL:
        return True
    B = C.conj().T @ R
    if np.abs(B - np.diag(np.diag(B))).max() < TOL:
        return False
    raise RuntimeError("rccx is not ccx times a diagonal matrix on either side")  # pragma: no cover


def _merge_after(per_q, S, i):
    """Ascending indices > i of the instructions touching any qubit of S (each once)."""
    ptr = {q: bisect_right(per_q[q], i) for q in S}
    last = -1
    while True:
        nxt = min((per_q[q][ptr[q]] for q in S if ptr[q] < len(per_q[q])), default=None)
        if nxt is None:
            return
        for q in S:
            while ptr[q] < len(per_q[q]) and per_q[q][ptr[q]] <= nxt:
                ptr[q] += 1
        yield nxt


def _step_c(qc: QuantumCircuit, V=None) -> QuantumCircuit:
    """Compute-use-uncompute with a relative-phase Toffoli.

    Claim. Let R = D * CCX(a,b;t) with D diagonal in the computational basis of (a, b, t) (this is RCCX, checked
    numerically at import).  Let M be the operator of everything between two CCX(a,b;t) gates.  If M commutes with D,
    then  CCX M CCX = R^dagger M R,  because R^dagger M R = CCX D^dagger M D CCX = CCX M CCX.
    M commutes with D whenever every gate of M that touches a, b or t is diagonal (never flips the basis state) on every
    one of those qubits it touches: such a gate is block diagonal over the basis states of (a, b, t) with every
    block an operator on the other qubits, and D is a scalar on each block.  So the safe condition is exactly:
    between the two ccx, every gate acting on a, b or t acts on it only as a control or through a diagonal gate;
    nothing between may use a, b or t as a target (or measure/reset/barrier/condition them).  Gates that touch none
    of a, b, t are unrestricted.  After one pair is replaced the operator of the region is unchanged, so the
    conditions for the remaining pairs stay valid; rccx is itself diagonal on its controls and non-diagonal on its
    target, which the generic matrix test reproduces.
    Only pairs with at least one gate of M touching t are rewritten (a pair with no such gate is step A's job).
    """
    data = list(qc.data)
    n = len(data)
    qidx = {q: i for i, q in enumerate(qc.qubits)}
    qsets = [tuple(qidx[q] for q in ci.qubits) for ci in data]
    is_ccx = [(ci.operation.name == "ccx" and getattr(ci.operation, "ctrl_state", None) == 3
               and not ci.operation.num_clbits) for ci in data]
    per_q = {}
    for i, qs in enumerate(qsets):
        for q in qs:
            per_q.setdefault(q, []).append(i)
    pairs = []
    orient = _rccx_orientation()
    used = set()
    for i in range(n):
        if not is_ccx[i] or i in used:
            continue
        a, b, t = qsets[i]
        S = {a, b, t}
        ctrl = {a, b}
        # merge the position lists of the three qubits after i
        touched_t = False
        for k in _merge_after(per_q, S, i):
            if k in used:
                break
            qs = qsets[k]
            if is_ccx[k] and set(qs[:2]) == ctrl and qs[2] == t:
                if touched_t:
                    pairs.append((i, k))
                    used.update((i, k))
                break
            dp = _diag_positions(data[k].operation)
            if dp is None:
                break
            ok = all(pos in dp for pos, q in enumerate(qs) if q in S)
            if not ok:
                break
            if t in qs:
                touched_t = True
    if not pairs:
        return qc
    first = {i: k for i, k in pairs}
    second = {k for _, k in pairs}
    out = qc.copy_empty_like()
    r, rd = RCCXGate(), RCCXGate().inverse()
    partner = {k: i for i, k in pairs}
    for i, ci in enumerate(data):
        if i in first or i in second:
            op = r if (i in first) == orient else rd
            qs = ci.qubits if i in first else data[partner[i]].qubits   # rccx is not symmetric in its controls
            out._append(CircuitInstruction(op, qs, ()))
        else:
            out._append(ci)
    if V is not None:
        model = _Model(qc)
        for i, k in pairs:
            qs = tuple(qidx[q] for q in data[i].qubits)
            V.apply("C", model, (i, k), {i: [(r if orient else rd, qs)], k: [(r if not orient else rd, qs)]}, 0.0,
                    what="pair", fallback=lambda m, H, res, i=i, k=k, qs=qs: V.relphase_fallback(
                        m, H, res, i, k, qs, r if orient else rd, r if not orient else rd))
        V.finish("C", model, out, 0.0)
    return out


# ------------------------------------------------------------------------------------------ step C2
C2_MAX_QUBITS = 20          # a run of classical-reversible gates is analysed by truth table over its qubits
C2_MAX_CELLS = 120_000_000  # gates x 2^qubits budget for one run
C2_PAIR_LIMIT = 500         # removal sets of two gates are searched only in runs with at most this many ccx
_C2_PERM = {"x", "cx", "swap", "ccx"}


@lru_cache(maxsize=1)
def _rccx_phase_tables():
    """(when, table): rccx = D ccx with D diagonal and applied AFTER the ccx ('after', table of D indexed a+2b+4t)
    or rccx = ccx D ('before'). Values are exponents of i (Z_4); RCCX has only the phases 1, i, -1, -i."""
    R, C = Operator(RCCXGate()).data, Operator(CCXGate()).data
    for when, A in (("after", R @ C.conj().T), ("before", C.conj().T @ R)):
        d = np.diag(A)
        if np.abs(A - np.diag(d)).max() < TOL:
            e = np.angle(d) / (np.pi / 2)
            if np.abs(e - np.round(e)).max() < 1e-6:
                return when, np.round(e).astype(np.int64) % 4
    raise RuntimeError("rccx is not ccx times a Z_4 diagonal")  # pragma: no cover


def _c2_kind(op):
    """'ccx'/'cx'/'x'/'swap' (permutation of basis states), 'diag' (diagonal gate: never changes a basis state and its
    phase commutes with everything we move), or None (blocks)."""
    if op.num_clbits or getattr(op, "condition", None) is not None or getattr(op, "_directive", False):
        return None
    n, cs = op.name, getattr(op, "ctrl_state", None)
    if n == "ccx" and cs == 3:
        return "ccx"
    if n == "cx" and cs == 1:
        return "cx"
    if n in ("x", "swap"):
        return n
    dp = _diag_positions(op)
    if dp is not None and len(dp) == op.num_qubits:
        return "diag"
    return None


def _c2_runs(data, kinds, qsets):
    """Runs of gates of the kinds above, in program order. Gates that are not of those kinds are skipped; a later gate
    touching a skipped gate's qubits is skipped too, so every gate kept can be moved in front of the skipped ones
    (it acts on other qubits).  A run holds at most C2_MAX_QUBITS qubits."""
    runs, cur, Q, blocked = [], [], set(), set()

    def close():
        nonlocal cur, Q, blocked
        if cur:
            runs.append(cur)
        cur, Q, blocked = [], set(), set()
    for i, qs in enumerate(qsets):
        if kinds[i] is None or blocked.intersection(qs):
            blocked.update(qs)
            continue
        if len(Q | set(qs)) > C2_MAX_QUBITS:
            close()
        cur.append(i)
        Q.update(qs)
    close()
    return runs


def _c2_vectors(run, kinds, qsets, scheme, qpos, N, rng_cache):
    """For each ccx of the run (in order): its Z_4 phase function over the initial basis state of the run's qubits if
    it is replaced by rccx / rccx^dagger (scheme 0/1: controls as written, 2/3: controls swapped; even = rccx, odd = rccx^dagger)
    Returns (list of ccx positions, array (m, N) uint8 normalised to value 0 at x = 0, list of the values at 0)."""
    when, tab = _rccx_phase_tables()
    x = np.arange(N, dtype=np.int64)
    bits = [((x >> i) & 1).astype(np.uint8) for i in range(len(qpos))]
    swapped, dag = scheme >= 2, scheme % 2 == 1
    pos, vecs, zeros = [], [], []
    for k, g in enumerate(run):
        qs = [qpos[q] for q in qsets[g]]
        kd = kinds[g]
        if kd == "diag":
            continue
        if kd == "x":
            bits[qs[0]] ^= 1
        elif kd == "cx":
            bits[qs[1]] ^= bits[qs[0]]
        elif kd == "swap":
            bits[qs[0]], bits[qs[1]] = bits[qs[1]], bits[qs[0]]
        else:
            a, b, t = qs
            if swapped:
                a, b = b, a
            before = bits[a] + 2 * bits[b] + 4 * bits[t]
            bits[t] = bits[t] ^ (bits[a] & bits[b])
            after = bits[a] + 2 * bits[b] + 4 * bits[t]
            # rccx: D after (when == 'after') -> phase tab[after]; rccx^dagger = ccx D^dagger -> -tab[before].
            # when == 'before': rccx = ccx D -> tab[before]; rccx^dagger = D^dagger ccx -> -tab[after].
            if when == "after":
                v = tab[after] if not dag else (-tab[before]) % 4
            else:
                v = tab[before] if not dag else (-tab[after]) % 4
            v = v.astype(np.uint8)
            z = int(v[0])
            vecs.append((v - z) % 4)
            zeros.append(z)
            pos.append(k)
    return pos, vecs, zeros


def _c2_search(vecs, N, seed=12345):
    """Intervals [i, j] (indices into the ccx list of a run) and removal sets R of at most two gates inside, such that
    the Z_4-valued functions of vecs[k], k in [i..j] minus R, sum to zero. Hash-based, candidates verified exactly by the
    caller. Returns list of (i, j, R tuple)."""
    m = len(vecs)
    K = 32 if N * 32 <= (1 << 24) else 16
    rng = np.random.default_rng(seed)
    W = rng.integers(0, 4, size=(K, N)).astype(np.float32)
    V = np.stack(vecs).astype(np.float32)          # (m, N)
    H = (np.rint(W @ V.T).astype(np.int64) % 4).T  # (m, K)
    pw = (np.uint64(1) << (np.uint64(2) * np.arange(K, dtype=np.uint64)))

    def enc(arr):                                   # (..., K) in Z_4 -> uint64 keys
        return (arr.astype(np.uint64) * pw).sum(axis=-1, dtype=np.uint64)
    P = np.zeros((m + 1, K), dtype=np.int64)
    P[1:] = np.cumsum(H, axis=0) % 4
    single = {}
    for k in range(m):
        single.setdefault(int(enc(H[k])), []).append((k,))
    pair = {}
    if m <= C2_PAIR_LIMIT:
        for k in range(m):
            keys = enc((H[k] + H[k + 1:]) % 4)
            for l, key in enumerate(keys.tolist(), start=k + 1):
                pair.setdefault(key, []).append((k, l))
    out = []
    for i in range(m):
        d = enc((P[i + 1:] - P[i]) % 4)               # key of the sum over [i..j], j = i..m-1
        for off, key in enumerate(d.tolist()):
            j = i + off
            if key == 0:
                out.append((i, j, ()))
                continue
            for table in (single, pair):
                hit = next((r for r in table.get(key, ()) if all(i <= q <= j for q in r)), None)
                if hit is not None:
                    out.append((i, j, hit))
                    break
    return out


def _step_c2(qc: QuantumCircuit, V=None) -> QuantumCircuit:
    """Chains of relative-phase Toffolis (Maslov's 'advantages of using relative-phase Toffolis', ladders of dirty-ancilla
    Toffolis), found by an exact truth-table check, not by a pattern.

    Fact used. rccx = D ccx (or ccx D) with D diagonal. Take a stretch of gates that only permute basis states (ccx, cx,
    x, swap) or are diagonal (any diagonal gate: z, s, t, rz, cz, ccz, cp ...). Replace a set S of its ccx gates by
    rccx or rccx^dagger (one fixed choice for the whole stretch, controls as written or swapped). Every replaced gate
    multiplies the computational-basis state |x> by a phase psi_g(x) (D evaluated on the three bits it sees, which are
    polynomials of the input bits).  Diagonal gates do not change bits and commute with D, so the new stretch equals
    the old one times exp(i pi/2 * sum_g psi_g(x)); when that sum is a constant c for all x, the stretch is the same
    unitary up to the global phase exp(i pi c / 2), which is corrected.  The sum is evaluated for all 2^n inputs of
    the run's n <= 20 qubits (exact) and is searched over stretches [i..j] with up to two ccx left unreplaced.
    A stretch is moved over gates acting on other qubits only (run construction), so the check is valid in place.
    Gates of other kinds (h, measure, barrier, conditions, ...) end a stretch on their qubits."""
    data = list(qc.data)
    n = len(data)
    qidx = {q: i for i, q in enumerate(qc.qubits)}
    qsets = [tuple(qidx[q] for q in ci.qubits) for ci in data]
    kinds = [_c2_kind(ci.operation) for ci in data]
    chosen = {}      # data index -> (scheme)
    groups = []      # (data indices of one accepted stretch, its phase constant c)
    phase = 0
    for run in _c2_runs(data, kinds, qsets):
        ccx_idx = [g for g in run if kinds[g] == "ccx"]
        if len(ccx_idx) < 2:
            continue
        qlist = sorted({q for g in run for q in qsets[g]})
        qpos = {q: i for i, q in enumerate(qlist)}
        N = 1 << len(qlist)
        if len(ccx_idx) * N > C2_MAX_CELLS:
            continue
        cand = []        # (gain, scheme, i, j, removed, ccx positions)
        info = {}
        for scheme in range(4):
            pos, vecs, zeros = _c2_vectors(run, kinds, qsets, scheme, qpos, N, None)
            info[scheme] = (pos, vecs, zeros)
            for (i, j, rem) in _c2_search(vecs, N):
                gain = (j - i + 1) - len(rem)
                if gain >= 2 or (gain >= 1 and not rem):
                    cand.append((gain, scheme, i, j, rem))
        # best non-overlapping set of verified intervals (weighted interval scheduling, verification on demand)
        cand.sort(key=lambda c: (-c[0], c[2]))
        taken = []                                     # (i, j) already used
        for gain, scheme, i, j, rem in cand:
            if any(not (j < a or i > b) for a, b in taken):
                continue
            pos, vecs, zeros = info[scheme]
            acc = np.zeros(N, dtype=np.int64)
            for k in range(i, j + 1):
                if k not in rem:
                    acc += vecs[k]
            if (acc % 4).any():
                continue
            taken.append((i, j))
            c = 0
            grp = []
            for k in range(i, j + 1):
                if k not in rem:
                    chosen[ccx_idx[k]] = scheme
                    grp.append(ccx_idx[k])
                    c += zeros[k]
            phase += c
            groups.append((grp, c))
        # (greedy by gain; a longer interval wins over its sub-intervals because it sorts first)
    if not chosen:
        return qc
    out = qc.copy_empty_like()
    R, Rd = RCCXGate(), RCCXGate().inverse()
    for i, ci in enumerate(data):
        if i in chosen:
            s = chosen[i]
            a, b, t = ci.qubits
            if s >= 2:
                a, b = b, a
            out._append(CircuitInstruction(Rd if s % 2 else R, (a, b, t), ()))
        else:
            out._append(ci)
    out.global_phase = qc.global_phase - phase * np.pi / 2
    if V is not None:
        model = _Model(qc)
        for grp, c in groups:
            new = {}
            for g in grp:
                a, b, t = qsets[g]
                if chosen[g] >= 2:
                    a, b = b, a
                new[g] = [(Rd if chosen[g] % 2 else R, (a, b, t))]
            V.apply("C2", model, grp, new, -c * np.pi / 2, what=f"{len(grp)} ccx")
        V.finish("C2", model, out, out.global_phase - qc.global_phase + phase * np.pi / 2)
    return out


# ------------------------------------------------------------------------------------------ step E (phase polynomial)
PP_MAX_QUBITS = 20
PP_MIN_2Q = 3
_PP_KINDS = {"cx", "x", "swap", "diag"}
_PP_COST_CACHE = {}


def _pp_gate_cost(op) -> int:
    """cz count of one gate when compiled alone (cached): the weight of a region gate in the accept test."""
    if op.name in ("cx", "cz"):
        return 1
    if op.name == "swap":
        return 3
    if op.num_qubits < 2:
        return 0
    try:
        key = (op.name, tuple(round(float(p), 10) for p in op.params), op.num_qubits)
    except (TypeError, ValueError):
        key = None
    if key is not None and key in _PP_COST_CACHE:
        return _PP_COST_CACHE[key]
    from qiskit import transpile
    c = QuantumCircuit(op.num_qubits)
    c.append(op, range(op.num_qubits))
    cost = transpile(c, basis_gates=["cz", "rz", "sx", "x"], optimization_level=1).count_ops().get("cz", 0)
    if key is not None:
        _PP_COST_CACHE[key] = cost
    return cost


def _l3_cz(qc: QuantumCircuit) -> int:
    from qiskit import transpile
    return transpile(qc, basis_gates=["cz", "rz", "sx", "x"], optimization_level=3, seed_transpiler=0).count_ops().get("cz", 0)


def _pp_regions(kinds, qsets, maxq):
    """Maximal CONVEX regions of allowed gates (instruction indices). A region is convex when no path in the circuit leaves it
    and comes back, which is what replacing it by one block needs. A gate that is not allowed ends the region on its qubit
    (one-qubit gate: the qubit becomes "closed" for that region) or seals every region active on its qubits (several
    qubits). A later allowed gate on a closed qubit would rejoin the region through another qubit with the blocker in
    between (non-convex), so that region is sealed first and the gate starts or joins another one. Two regions that touched
    a qubit, or one of whose closed qubits the other touched, are never merged."""
    regs = []
    active = {}

    def drop(r):
        regs[r]["sealed"] = True
        for qq in [x for x, y in active.items() if y == r]:
            del active[qq]
    for i, qs in enumerate(qsets):
        if kinds[i] is None:
            for q in qs:
                r = active.get(q)
                if r is None:
                    continue
                if len(qs) == 1:
                    del active[q]
                    regs[r]["closed"].add(q)
                else:
                    drop(r)
            continue
        ids = []
        for q in qs:
            a = active.get(q)
            if a is not None and a not in ids:
                ids.append(a)
        for a in [a for a in ids if regs[a]["closed"] & set(qs)]:
            drop(a)
            ids.remove(a)
        tot = set(qs)
        for a in ids:
            tot |= regs[a]["qubits"]
        ok = len(tot) <= maxq and not any(
            regs[a]["qubits"] & regs[b]["qubits"] or regs[a]["closed"] & regs[b]["qubits"] or regs[b]["closed"] & regs[a]["qubits"]
            for a, b in itertools.combinations(ids, 2))
        if not ok:
            for a in ids:
                drop(a)
            ids = []
        if not ids:
            regs.append({"gates": [], "qubits": set(), "closed": set(), "sealed": False})
            rid = len(regs) - 1
        else:
            rid = ids[0]
            for a in ids[1:]:
                regs[rid]["gates"] += regs[a]["gates"]
                regs[rid]["qubits"] |= regs[a]["qubits"]
                regs[rid]["closed"] |= regs[a]["closed"]
                regs[a]["gates"] = []
                for qq in [x for x, y in active.items() if y == a]:
                    active[qq] = rid
        regs[rid]["gates"].append(i)
        regs[rid]["qubits"].update(qs)
        for q in qs:
            active[q] = rid
    out = []
    for r in regs:
        if r["gates"]:
            out.extend(_pp_make_convex(sorted(r["gates"]), qsets))
    return out


def _pp_make_convex(reg, qsets):
    """Exact convexity: split ``reg`` (sorted instruction indices) into convex parts. A gate outside the region that is both
    reachable from it and leads back into it (a "violator") makes it non-convex. The gates of the region that depend on a
    violator are cut off (they form the next candidate), the rest is convex: any path out of it and back in runs through a
    violator, and everything it reaches back is cut off. Repeated until no violator is left."""
    parts, cur = [], list(reg)
    while cur:
        lo, hi = cur[0], cur[-1]
        if hi - lo + 1 == len(cur):
            parts.append(cur)
            break
        inr = set(cur)
        pred = {}
        last = {}
        for i in range(lo, hi + 1):
            pred[i] = [last[q] for q in qsets[i] if q in last]
            for q in qsets[i]:
                last[q] = i
        succ = {i: [] for i in range(lo, hi + 1)}
        for i, ps in pred.items():
            for p_ in ps:
                succ[p_].append(i)
        desc = {}
        for i in range(lo, hi + 1):
            desc[i] = any(p_ in inr or desc[p_] for p_ in pred[i])
        anc = {}
        for i in range(hi, lo - 1, -1):
            anc[i] = any(s_ in inr or anc[s_] for s_ in succ[i])
        viol = {i for i in range(lo, hi + 1) if i not in inr and desc[i] and anc[i]}
        if not viol:
            parts.append(cur)
            break
        dv = {}
        for i in range(lo, hi + 1):
            dv[i] = any(p_ in viol or dv[p_] for p_ in pred[i])
        head = [i for i in cur if not dv[i]]
        cur = [i for i in cur if dv[i]]
        parts.append(head)
    return parts


def _pp_extract(ops, nq):
    """ops: list of (op, local qubit tuple), kinds cx/x/swap/diag. Returns (parities {mask: angle}, wire masks v,
    wire constants c, global phase) so that the region equals e^{i gp} * Lin(v, c) composed after
    prod_P p(angle_P)(parity P of the inputs)... precisely: U|x> = e^{i(gp + sum_P angle_P * P(x))} |v.x + c>."""
    v = [1 << i for i in range(nq)]
    c = [0] * nq
    par = {}
    gp = 0.0
    for op, w in ops:
        nm = op.name
        if nm == "cx":
            v[w[1]] ^= v[w[0]]
            c[w[1]] ^= c[w[0]]
        elif nm == "x":
            c[w[0]] ^= 1
        elif nm == "swap":
            v[w[0]], v[w[1]] = v[w[1]], v[w[0]]
            c[w[0]], c[w[1]] = c[w[1]], c[w[0]]
        else:
            k = len(w)
            d = np.angle(np.diag(Operator(op).data))
            gp += float(d[0])
            ys = np.arange(1 << k)
            Z = np.array([[bin(y & S).count("1") & 1 for S in range(1, 1 << k)] for y in ys], dtype=float)
            # phase(y) - phase(0) = sum_S theta_S * parity_S(y) (mod 2 pi); least squares then exact check
            target = np.angle(np.exp(1j * (d - d[0])))
            th = np.linalg.lstsq(Z, target, rcond=None)[0]
            if np.abs(np.exp(1j * (Z @ th)) - np.exp(1j * target)).max() > 1e-8:
                raise ValueError("diagonal gate not representable")
            for S in range(1, 1 << k):
                t = float(th[S - 1])
                if abs(t) < 1e-12:
                    continue
                P, cc = 0, 0
                for j in range(k):
                    if (S >> j) & 1:
                        P ^= v[w[j]]
                        cc ^= c[w[j]]
                if cc:                       # parity of the actual bits = P(x) xor 1:  t * (1 - P(x))
                    gp += t
                    t = -t
                par[P] = par.get(P, 0.0) + t
    return par, v, c, gp


def _pp_synth(nq, par, v, c, gp):
    """Circuit on nq qubits: GraySynth (Qiskit's synth_cnot_phase_aam) for the parities, then a PMH linear map
    (synth_cnot_count_full_pmh) for the wire map, then x gates. Both orders are built (linear first with the parities
    re-expressed over the new wires is not needed: Qiskit's aam returns the wires to their input values), the cheaper
    result is kept by the caller."""
    from qiskit.synthesis import synth_cnot_count_full_pmh, synth_cnot_phase_aam
    out = QuantumCircuit(nq)
    terms = {P: ((a + np.pi) % (2 * np.pi)) - np.pi for P, a in par.items()}
    terms = {P: a for P, a in terms.items() if abs(a) > 1e-10}
    if terms:
        cols = list(terms)
        M = [[(P >> i) & 1 for P in cols] for i in range(nq)]
        out.compose(synth_cnot_phase_aam(M, [float(terms[P]) for P in cols], section_size=1), inplace=True)
    A = np.array([[(v[j] >> i) & 1 for i in range(nq)] for j in range(nq)], dtype=bool)
    if not np.array_equal(A, np.eye(nq, dtype=bool)):
        out.compose(synth_cnot_count_full_pmh(A, section_size=1), inplace=True)
    for j in range(nq):
        if c[j]:
            out.x(j)
    out.global_phase = gp
    return out


def _pp_expand(qc: QuantumCircuit, V=None) -> QuantumCircuit:
    """Expand every remaining three-qubit Toffoli-type gate (ccx, rccx, ccz, cswap, c3x ...) to its Qiskit definition
    in h/t/tdg/cx/p/u gates (definition recursion), so phase-polynomial regions between the h gates are visible."""
    names = {"ccx", "rccx", "ccz", "cswap", "mcx", "rcccx", "c3x", "c4x"}
    if not any(ci.operation.name in names or ci.operation.name.startswith("rc") for ci in qc.data):
        return qc
    out = qc.copy_empty_like()
    for ci in qc.data:
        op = ci.operation
        if op.num_qubits >= 3 and op.name in names and not op.num_clbits and getattr(op, "condition", None) is None:
            d = op.definition
            for _ in range(4):
                if not any(x.operation.num_qubits >= 3 for x in d.data):
                    break
                d = d.decompose()
            m = dict(zip(d.qubits, ci.qubits))
            out.global_phase += d.global_phase
            for x in d.data:
                out._append(CircuitInstruction(x.operation, tuple(m[q] for q in x.qubits), ()))
            if V is not None:
                ints = {q: i for i, q in enumerate(qc.qubits)}
                V.check_ops("X", [(op, tuple(ints[q] for q in ci.qubits))],
                            [(x.operation, tuple(ints[m[q]] for q in x.qubits)) for x in d.data], d.global_phase, what=op.name)
        else:
            out._append(ci)
    return out


def _coupling_of(coupling_map=None, target=None):
    """The CouplingMap to reason about, or None when the target is all-to-all / unknown."""
    from qiskit.transpiler import CouplingMap
    cm = coupling_map
    if cm is None and target is not None:
        try:
            cm = target.build_coupling_map()
        except Exception:  # noqa: BLE001
            cm = None
    if cm is None:
        return None
    if not isinstance(cm, CouplingMap):
        try:
            cm = CouplingMap(cm)
        except Exception:  # noqa: BLE001
            return None
    n = cm.size()
    und = {(min(a, b), max(a, b)) for a, b in cm.get_edges()}
    return None if not und or len(und) >= n * (n - 1) // 2 else cm       # no edges = no information about the device


_SUBMAP_CACHE = {}


def _pp_submap(cm, nq):
    """A connected nq-qubit piece of the coupling map (breadth-first ball around its most central qubit), or None."""
    from qiskit.transpiler import CouplingMap
    key = (id(cm), nq)
    if key in _SUBMAP_CACHE:
        return _SUBMAP_CACHE[key][1]
    n = cm.size()
    sub = None
    if 2 <= nq <= n:
        adj = {i: set() for i in range(n)}
        for a, b in cm.get_edges():
            adj[a].add(b)
            adj[b].add(a)

        def bfs(s):
            order, seen, i = [s], {s: 0}, 0
            while i < len(order):
                for w in sorted(adj[order[i]]):
                    if w not in seen:
                        seen[w] = seen[order[i]] + 1
                        order.append(w)
                i += 1
            return order, seen
        best = None
        for s0 in range(n):
            order, dist = bfs(s0)
            if len(order) == n:
                ecc = max(dist.values())
                if best is None or ecc < best[0]:
                    best = (ecc, order)
        if best is not None:
            keep = best[1][:nq]
            pos = {q: i for i, q in enumerate(keep)}
            edges = [[pos[a], pos[b]] for a, b in cm.get_edges() if a in pos and b in pos]
            sub = CouplingMap(edges)
    _SUBMAP_CACHE[key] = (cm, sub)      # keeps cm alive so the id stays valid
    return sub


def _l3_cz_on(qc: QuantumCircuit, cm) -> int:
    from qiskit import transpile
    return transpile(qc, basis_gates=["cz", "rz", "sx", "x"], coupling_map=cm, optimization_level=3,
                     seed_transpiler=0).count_ops().get("cz", 0)


def _step_pp(qc: QuantumCircuit, expand: bool = False, V=None, local_map=None, stats=None) -> QuantumCircuit:
    """Phase-polynomial resynthesis. A region of gates that are cx, x, swap or diagonal (t, s, z, rz, p, cz, cp, ccz ...) is
    U|x> = e^{i phi(x)} |A x + b> with phi a phase polynomial over parities of x. It is rebuilt with Qiskit's GraySynth
    (synth_cnot_phase_aam) plus a PMH linear map, and kept only when its weighted cz count is lower than the region's.
    Exact (Operator-equal up to a tracked global phase). ``stats`` (a dict, optional) receives the counts pp_regions, pp_replaced
    and, as errors that are never silent, pp_synth_errors (extraction/synthesis of a region raised) and pp_nonconvex (the DAG
    refused a region as non-convex; the regions are built convex, so this should stay 0)."""
    st = stats if stats is not None else {}
    for k in ("pp_regions", "pp_replaced", "pp_synth_errors", "pp_nonconvex"):
        st.setdefault(k, 0)
    if expand:
        qc = _pp_expand(qc, V)
    data = list(qc.data)
    qidx = {q: i for i, q in enumerate(qc.qubits)}
    qsets = [tuple(qidx[q] for q in ci.qubits) for ci in data]
    kinds = []
    for ci in data:
        k = _c2_kind(ci.operation)
        kinds.append(k if k in _PP_KINDS else None)
    repl = {}
    dag = None
    for reg in _pp_regions(kinds, qsets, PP_MAX_QUBITS):
        n2 = sum(1 for i in reg if len(qsets[i]) == 2)
        if n2 < PP_MIN_2Q:
            continue
        st["pp_regions"] += 1
        qs = sorted({q for i in reg for q in qsets[i]})
        pos = {q: i for i, q in enumerate(qs)}
        try:
            par, v, c, gp = _pp_extract([(data[i].operation, tuple(pos[q] for q in qsets[i])) for i in reg], len(qs))
            new = _pp_synth(len(qs), par, v, c, gp)
        except Exception as e:  # noqa: BLE001
            st["pp_synth_errors"] += 1
            st.setdefault("pp_error_samples", []).append(f"{type(e).__name__}: {e}"[:120])
            continue
        # accept test: cz count of both versions compiled alone at level 3, all-to-all or (routed targets, local_map given)
        # on a connected piece of the real coupling map of the region's width
        sub = QuantumCircuit(len(qs))
        for i in reg:
            sub.append(data[i].operation, [pos[q] for q in qsets[i]])
        if local_map is None:
            ok = _l3_cz(new) < _l3_cz(sub)
        else:
            piece = _pp_submap(local_map, len(qs))
            ok = piece is not None and _l3_cz_on(new, piece) < _l3_cz_on(sub, piece)
        if ok:
            repl[reg[-1]] = (reg, qs, new)
    if not repl:
        return qc
    # contract each accepted region to one node of the DAG and inline the new circuit there (checks convexity)
    from qiskit.converters import circuit_to_dag as c2d
    dag = c2d(qc)
    nodes = sorted(dag.op_nodes(), key=lambda n: n._node_id)
    if len(nodes) != len(data):  # pragma: no cover
        return qc
    model = _Model(qc) if V is not None else None
    booked, done = 0.0, []
    for last, (reg, qs, new) in repl.items():
        block = [nodes[i] for i in reg]
        wmap = {qc.qubits[q]: j for j, q in enumerate(qs)}
        try:
            node = dag.replace_block_with_op(block, new.to_instruction(), wmap, cycle_check=True)
        except Exception as e:  # noqa: BLE001
            st["pp_nonconvex"] += 1
            st.setdefault("pp_error_samples", []).append(f"{type(e).__name__}: {e}"[:120])
            continue
        st["pp_replaced"] += 1
        sub = c2d(new)
        dag.substitute_node_with_dag(node, sub)
        if V is not None:
            ops = [(x.operation, tuple(qs[new.find_bit(q).index] for q in x.qubits)) for x in new.data]
            V.apply("E", model, reg, {reg[-1]: ops}, new.global_phase, what=f"region {len(reg)} gates, {len(qs)} qubits",
                    commit=False, convex=True)
            done.append((reg, ops))
            booked += new.global_phase
    out = dag_to_circuit(dag)
    if V is not None:
        V.finish_regions("E", qc, done, out, out.global_phase - qc.global_phase - booked)
    return out


# ------------------------------------------------------------------------------------------ step D
# Block resynthesis from a verified table keyed by the unitary of a 3-qubit block.
D_SIZE = {"x": 1, "y": 1, "z": 1, "h": 1, "s": 1, "sdg": 1, "t": 1, "tdg": 1, "sx": 1, "sxdg": 1,
          "cx": 2, "cz": 2, "swap": 2, "ccx": 3, "ccz": 3, "cswap": 3}
_D3 = {"ccx", "ccz", "cswap"}
_DTOKEN = re.compile(r"^(sxdg|sdg|tdg|cswap|ccx|ccz|swap|sx|cx|cz|x|y|z|h|s|t)(\d+)$")
D_MAX_QUBITS = 3
D_MAX_GATES = 40
_CTRL_OK = {"cx": 1, "cz": 1, "ccx": 3, "cswap": 1}


def default_block_table_path() -> str:
    return str(resources.files("parline_qiskit").joinpath("data/block_table.json"))


def _dkind(op):
    n = op.name
    if n not in D_SIZE or op.num_clbits or getattr(op, "condition", None) is not None:
        return None
    if n in _CTRL_OK and getattr(op, "ctrl_state", None) != _CTRL_OK[n]:
        return None
    return n


def _d_circuit(raw, perm=None) -> QuantumCircuit:
    k = 1 + max(q for _, qs in raw for q in qs)
    qc = QuantumCircuit(k)
    for name, qs in raw:
        getattr(qc, name)(*[(perm[q] if perm else q) for q in qs])
    return qc


def _round_key(U):
    flat = U.flatten()
    k = int(np.argmax(np.abs(flat) > 1e-3))
    ph = flat[k] / abs(flat[k])
    V = np.round(U / ph, 5) + 0.0
    V = V.real + 0.0 + 1j * (V.imag + 0.0)
    return np.round(V.real, 5).tobytes() + np.round(V.imag, 5).tobytes()


@lru_cache(maxsize=None)
def _d_canon(raw: tuple):
    """raw: tuple of (name, labels) with labels 0..2 (first-appearance relabelling). Returns
    (key, perm, U_canonical) where U_canonical is the unitary of the block with qubits relabelled by perm
    (perm[raw label] = canonical label) minimising the rounded, phase-normalised matrix."""
    best = None
    k = 1 + max(q for _, qs in raw for q in qs)
    for p in itertools.permutations(range(k)):
        U = Operator(_d_circuit(raw, p)).data
        kb = _round_key(U)
        if best is None or kb < best[0]:
            best = (kb, p, U)
    return hashlib.sha256(best[0]).hexdigest()[:24], best[1], best[2]


class _DEntry:
    __slots__ = ("key", "repl", "cz", "stock", "ident", "n")

    def __init__(self, key, repl, cz, stock, ident):
        self.key, self.repl, self.cz, self.stock, self.ident = key, repl, cz, stock, ident
        self.n = repl.num_qubits


def _parse_d_block(block: str):
    out = []
    for t in block.split():
        m = _DTOKEN.match(t)
        if not m:
            raise TableError(f"bad block token {t!r}")
        qs = tuple(int(c) for c in m.group(2))
        if len(qs) != D_SIZE[m.group(1)] or len(set(qs)) != len(qs) or max(qs) > 3:
            raise TableError(f"bad block token {t!r}")
        out.append((m.group(1), qs))
    return tuple(out)


def _d_entry_hash(block, qasm):
    return hashlib.sha256(json.dumps({"block": block, "qasm": qasm}, sort_keys=True).encode()).hexdigest()


def load_block_table(path: str | None = None, strict: bool = False):
    """Load and verify the step-D table. Entry: {id, block (gate tokens, first-appearance labels), key, qasm (replacement
    on the block's canonical labelling), cz, stock_cz, sha256}. Verified: hash, key recomputed from the block's unitary,
    replacement equals the canonical unitary up to global phase, cz recount, cz < stock_cz. Refused entries are reported."""
    path = path or default_block_table_path()
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except FileNotFoundError:
        return {}, []
    table, refused = {}, []
    for rec in data.get("entries", []):
        try:
            if _d_entry_hash(rec["block"], rec["qasm"]) != rec["sha256"]:
                raise TableError("hash mismatch")
            raw = _parse_d_block(rec["block"])
            nq = 1 + max(q for _, qs in raw for q in qs)
            n3 = sum(1 for n, _ in raw if n in _D3)
            if nq not in (3, 4) or n3 < (1 if nq == 3 else 2) or len({q for _, qs in raw for q in qs}) != nq:
                raise TableError("block must have 3 qubits and a three-qubit gate, or 4 qubits and two")
            key, perm, U = _d_canon(raw)
            if key != rec["key"]:
                raise TableError("key does not match the block's unitary")
            rc = qasm2.loads(rec["qasm"], custom_instructions=qasm2.LEGACY_CUSTOM_INSTRUCTIONS)
            if rc.num_qubits != nq:
                raise TableError("replacement has a different number of qubits")
            cz = _cz_count(rc)
            if cz != rec["cz"] or not cz < rec["stock_cz"]:
                raise TableError(f"cz {cz} (recorded {rec['cz']}, stock {rec['stock_cz']})")
            if _equiv_phase_mat(U, Operator(rc).data) is None:
                raise TableError("replacement is not equivalent to the block")
            cur = table.get(key)
            if cur is None or cz < cur.cz:
                table[key] = _DEntry(key, rc, cz, int(rec["stock_cz"]), rec.get("id", key))
        except Exception as ex:  # noqa: BLE001
            refused.append((rec.get("id", "?"), f"{type(ex).__name__}: {ex}"))
            if strict:
                raise
            warnings.warn(f"parline_qiskit: refused block-table entry {rec.get('id', '?')}: {ex}")
    return table, refused


def _equiv_phase_mat(A, B):
    if A.shape != B.shape:
        return None
    k = int(np.argmax(np.abs(B)))
    z = A.flat[k] / B.flat[k]
    if abs(abs(z) - 1) > 1e-6:
        return None
    z /= abs(z)
    return float(np.angle(z)) if np.abs(A - z * B).max() <= TOL else None


@lru_cache(maxsize=4)
def _cached_block_table(path):
    return load_block_table(path)[0]


def _d_windows(data, kinds, qsets, consumed, s, max_q=3):
    """Maximal window (<= 3 qubits, <= D_MAX_GATES gates) of D-gates starting at index s that may be replaced as one
    block: gates on other qubits are skipped over, and any gate touching the window qubits that is not a D-gate (or would
    widen it beyond 3 qubits) ends it. Returns (list of gate indices, {qubit: raw label})."""
    Q, blocked, win, lab = set(), set(), [], {}
    j, steps = s, 0
    n = len(data)
    while j < n and steps < LOOKAHEAD:
        steps += 1
        qs = qsets[j]
        if consumed[j]:
            if Q.intersection(qs):
                break
            blocked.update(qs)
            j += 1
            continue
        if not Q.intersection(qs) and j != s:
            blocked.update(qs)
            j += 1
            continue
        if kinds[j] is None or blocked.intersection(qs):
            break
        newq = set(qs) - Q
        if len(Q) + len(newq) > max_q or len(win) >= D_MAX_GATES:
            break
        Q |= newq
        for q in qs:
            if q not in lab:
                lab[q] = len(lab)
        win.append(j)
        j += 1
    return win, lab


def _d_ok_prefix(gates, kinds, qsets, max_q):
    """A candidate block: exactly max_q qubits; at least one three-qubit gate (3 qubits) or two (4 qubits)."""
    if len({q for g in gates for q in qsets[g]}) != max_q:
        return False
    return sum(1 for g in gates if kinds[g] in _D3) >= (1 if max_q == 3 else 2)


def _step_d(qc: QuantumCircuit, table, collect=None, max_q: int = 3, V=None) -> QuantumCircuit:
    """Replace a block of at most 3 qubits (gates from D_SIZE, at least one ccx/ccz/cswap) whose unitary is in the table
    by the stored circuit, which has fewer cz than the block costs at stock level 3 (recorded in the table).
    Exact up to nothing: the replacement is verified equal to the block (global phase tracked). `collect(raw, count)` is
    used by the offline table builder only."""
    data = list(qc.data)
    n = len(data)
    qidx = {q: i for i, q in enumerate(qc.qubits)}
    kinds = [_dkind(ci.operation) for ci in data]
    qsets = [tuple(qidx[q] for q in ci.qubits) for ci in data]
    consumed = [False] * n
    replace_at, removed = {}, set()
    done = []
    phase = 0.0
    for s in range(n):
        if consumed[s] or kinds[s] is None:
            continue
        win, lab = _d_windows(data, kinds, qsets, consumed, s, max_q)
        raws = [(kinds[g], tuple(lab[q] for q in qsets[g])) for g in win]
        ends = [i + 1 for i, g in enumerate(win) if kinds[g] in _D3]
        if not ends:
            continue
        if collect is not None:
            # offline: maximal windows only (a greedy partition), and the prefixes ending at a three-qubit gate
            for e in sorted(set(ends + [len(win)])):
                if _d_ok_prefix(win[:e], kinds, qsets, max_q):
                    collect(tuple(raws[:e]))
            for g in win:
                consumed[g] = True
            continue
        best = None
        for e in sorted(set(ends + [len(win)]), reverse=True):
            if not _d_ok_prefix(win[:e], kinds, qsets, max_q):
                continue
            hit = _d_lookup(tuple(raws[:e]), table)
            if hit is not None:
                gain = hit[0].stock - hit[0].cz
                if best is None or gain > best[0]:
                    best = (gain, e, hit)
        if best is None:
            continue
        gain, e, (ent, perm, ph, repl_ops) = best
        gates = win[:e]
        inv = {perm[r]: q for q, r in lab.items() if r < max_q}   # canonical label -> circuit qubit index
        for g in gates:
            consumed[g] = True
            removed.add(g)
        replace_at[gates[-1]] = (ent, inv)
        phase += ph + ent.repl.global_phase
        done.append((gates, gates[-1], ent, inv, ph + ent.repl.global_phase))
    if collect is not None or not replace_at:
        return qc
    out = qc.copy_empty_like()
    for i, ci in enumerate(data):
        if i in replace_at:
            ent, inv = replace_at[i]
            for op, qs in _repl_ops(ent, inv, qc):
                out._append(CircuitInstruction(op, qs, ()))
        elif i not in removed:
            out._append(ci)
    out.global_phase = qc.global_phase + phase
    if V is not None:
        _verify_replacements(V, "D", qc, done, out)
    return out


_D_LOOKUP = {}


def _d_lookup(raw, table):
    ck = (raw, id(table))
    if ck in _D_LOOKUP:
        return _D_LOOKUP[ck]
    key, perm, U = _d_canon(raw)
    ent = table.get(key)
    res = None
    if ent is not None and ent.cz < ent.stock and ent.n == 1 + max(q for _, qs in raw for q in qs):
        ph = _equiv_phase_mat(U, Operator(ent.repl).data)
        if ph is not None:            # exactness re-check of this very block (guards rounding collisions)
            res = (ent, perm, ph, None)
    _D_LOOKUP[ck] = res
    return res


# ------------------------------------------------------------------------------------------ the pass
class ParlineToffoliRewrite(TransformationPass):
    """Exact rewrites of Toffoli-type gates, to run before three-qubit gates are expanded. See the module docstring.

    Args:
        cancel: step A (default True).
        table: step B (default True). The rewrite table; True uses the bundled table, a path string uses that file.
        relative_phase: step C (default False; experimental, see ``_step_c``).
        table_path: path of a rewrite table JSON file (default: the bundled one).
        min_3q: step B only rewrites windows with at least this many three-qubit gates (default 1, which also lets
            single-Toffoli patterns such as MAJ/UMA with their cx neighbours be rewritten; 2 = pairs and longer only).
        coupling_map, target: the compilation target when known (the init-stage plugins pass the PassManagerConfig's).
            When it is not all-to-all, ``routed_pp`` decides what step E does: ``"ignore"`` (default; accept test on an
            all-to-all compile) was the best of the three in our measurements, ``"skip"`` does not run
            step E on a routed target, ``"local"`` accepts a region only if it is cheaper when compiled on a connected piece of
            the real coupling map (both measured worse in total on heavy-hex).
        verify: check every rewrite exactly on its own window (see verify.py); ``strict`` raises on a failed window.
        resynth: step D (off by default): replace 3-qubit blocks found in data/block_table.json (see _step_d).
        expand_user_gates: first inline user-defined gates (QASM `gate ...`) so the steps can see the Toffolis in them
            (default True; exact, library gates are not touched).
        pauli: step P (off by default), ``"fold"`` or ``"synth"``: rewrite regions of Clifford gates and rotations as Pauli rotations, merge
            rotations about equal Paulis and (``"synth"``) resynthesise them; see ``pauli.py``. Exact up to a global phase, which is NOT
            preserved. Unguarded: it can make the compiled circuit larger; ``init_method="parline_pauli"`` keeps it only when it compiles cheaper.
    """

    def __init__(self, cancel: bool = True, table: bool = True, relative_phase: bool = False,
                 table_path: str | None = None, min_3q: int = 1, expand_user_gates: bool = True,
                 resynth: bool = False, block_table_path: str | None = None, relphase_chain: bool = False,
                 phase_poly: bool = False, pp_expand: bool = False, verify: bool = False, strict: bool = True,
                 coupling_map=None, target=None, routed_pp: str = "ignore", pauli: str | None = None):
        super().__init__()
        if pauli not in (None, "fold", "synth"):
            raise ValueError("pauli must be None, 'fold' or 'synth'")
        self.pauli = pauli
        if routed_pp not in ("skip", "local", "ignore"):
            raise ValueError("routed_pp must be 'skip', 'local' or 'ignore'")
        self.routed_pp = routed_pp
        self._cmap = _coupling_of(coupling_map, target)       # None: all-to-all (or no target given)
        self.verify, self.strict = bool(verify), bool(strict)
        self.report = None
        self.phase_poly, self.pp_expand = bool(phase_poly), bool(pp_expand)
        self.relphase_chain = bool(relphase_chain)
        self.resynth = bool(resynth)
        self.block_table_path = block_table_path or default_block_table_path()
        self.min_3q = int(min_3q)
        self.expand_user_gates = bool(expand_user_gates)
        self.cancel, self.use_table, self.relative_phase = bool(cancel), bool(table), bool(relative_phase)
        self.table_path = table_path or (table if isinstance(table, str) else None) or default_table_path()
        self.stats = {}

    def run(self, dag):
        qc = dag_to_circuit(dag, copy_operations=False)
        V = Verifier(strict=self.strict) if self.verify else None
        self.report = V.report if V is not None else None
        if self.expand_user_gates:
            qc = _expand_user_gates(qc, V)
        before = len(qc.data)
        if self.cancel:
            qc = _step_a(qc, V)
        a_n = len(qc.data)
        if self.use_table:
            qc = _step_b(qc, _cached_table(self.table_path), self.min_3q, V)
        b_n = len(qc.data)
        if self.relphase_chain:
            qc = _step_c2(qc, V)
        if self.relative_phase:
            qc = _step_c(qc, V)
        if self.resynth:
            # guard: when the whole circuit is one block, stock level 3 re-synthesises it as a unitary and a block cost
            # recorded for the block alone does not predict the result (seen: 6 -> 7 cz on W-state), so D steps aside
            tab = _cached_block_table(self.block_table_path)
            active = len({q for ci in qc.data for q in ci.qubits})
            if any(e.n == 4 for e in tab.values()) and active > 4:
                qc = _step_d(qc, tab, max_q=4, V=V)
            if active > 3:
                qc = _step_d(qc, tab, max_q=3, V=V)
        pp_stats = {}
        if self.phase_poly and not (self._cmap is not None and self.routed_pp == "skip"):
            qc = _step_pp(qc, expand=self.pp_expand, V=V,
                          local_map=self._cmap if self.routed_pp == "local" else None, stats=pp_stats)
        pauli_stats = {}
        if self.pauli:
            from . import pauli as _pauli
            qc = _pauli.rewrite(qc, self.pauli, stats=pauli_stats, V=V)
        self.stats = {"n_before": before, "n_after_a": a_n, "n_after_b": b_n, "n_after": len(qc.data), **pp_stats,
                      **({"pauli": pauli_stats} if self.pauli else {})}
        return circuit_to_dag(qc)


def optimize(circuit: QuantumCircuit, cancel: bool = True, table: bool = True, relative_phase: bool = False,
             table_path: str | None = None, min_3q: int = 1,
             expand_user_gates: bool = True, resynth: bool = False,
             block_table_path: str | None = None, relphase_chain: bool = False,
             phase_poly: bool = False, pp_expand: bool = False, verify: bool = False, coupling_map=None, target=None,
             routed_pp: str = "ignore", pauli: str | None = None) -> QuantumCircuit:
    """Return `circuit` rewritten by ParlineToffoliRewrite (unitary unchanged, global phase included).
    ``verify=True`` checks every rewrite exactly on its own window (see ``verify.py``) and raises
    RewriteVerificationError if one is wrong; use ``optimize_verified`` to also get the report."""
    return optimize_verified(circuit, cancel=cancel, table=table, relative_phase=relative_phase, table_path=table_path,
                             min_3q=min_3q, expand_user_gates=expand_user_gates, resynth=resynth,
                             block_table_path=block_table_path, relphase_chain=relphase_chain, phase_poly=phase_poly,
                             pp_expand=pp_expand, verify=verify, coupling_map=coupling_map, target=target,
                             routed_pp=routed_pp, pauli=pauli)[0]


def optimize_verified(circuit: QuantumCircuit, verify: bool = True, **flags):
    """``(optimize(circuit, **flags), VerifyReport)``. With verify=True (default) every rewrite the pass applies is checked
    on its own window: the unitary of the window on the qubits it touches equals the unitary of its replacement up to a
    global phase, tolerance 1e-9 (numpy, exact, no sampling); windows of more than 12 qubits that only contain permutation
    and diagonal gates are checked by the full truth table. The report counts rewrites, windows verified exactly,
    verified by truth table and not verified (with reasons)."""
    p = ParlineToffoliRewrite(verify=verify, **flags)
    out = PassManager([p]).run(circuit)
    return out, p.report


def _count_2q(qc: QuantumCircuit) -> int:
    return sum(3 if i.operation.name == "swap" else 1 for i in qc.data if i.operation.num_qubits == 2
               and i.operation.name not in ("measure", "reset", "barrier"))


def optimize_safe(circuit: QuantumCircuit, basis_gates=None, coupling_map=None, seed_transpiler: int = 0,
                  optimization_level: int = 3, **flags) -> QuantumCircuit:
    """Rule (c): return whichever of `circuit` and `optimize(circuit, **flags)` compiles to fewer two-qubit gates with
    Qiskit's own transpile(optimization_level=3, seed_transpiler=seed) on the given target; ties return `circuit`
    unchanged.  The result is therefore never worse than stock for that target and seed (it is NOT a guarantee for a
    different seed or target). Costs two compilations. The return value is the circuit to hand to transpile, not the
    compiled circuit. The same guarantee, with the same cost, is available inside a transpile call as the init method
    ``parline_guard`` (it rebuilds the rest of the preset pipeline from the PassManagerConfig and runs it on both versions).
    Neither guards a different seed, level or target than the one given; with ``seed_transpiler=None`` the two compilations use
    different random seeds and the comparison is not a guarantee. The guarantee is strict only when the seed is set."""
    from qiskit import transpile
    cand = optimize(circuit, **({"coupling_map": coupling_map} if coupling_map is not None else {}), **flags)
    if cand is circuit:
        return circuit
    kw = dict(basis_gates=basis_gates or ["cz", "rz", "sx", "x"], coupling_map=coupling_map,
              optimization_level=optimization_level, seed_transpiler=seed_transpiler)
    a = _count_2q(transpile(circuit, **kw))
    b = _count_2q(transpile(cand, **kw))
    return cand if b < a else circuit


# ------------------------------------------------------------------------------------------ init stage plugins
def _default_init(pass_manager_config, optimization_level):
    from qiskit.transpiler.preset_passmanagers.builtin_plugins import DefaultInitPassManager
    return DefaultInitPassManager().pass_manager(pass_manager_config, optimization_level)


def _stage_kwargs(cfg):
    return dict(coupling_map=getattr(cfg, "coupling_map", None), target=getattr(cfg, "target", None))


# PassManagerConfig fields the nested compilation copies, when generate_preset_pass_manager accepts them (checked against the
# installed Qiskit's signature, so a field that one version lacks, e.g. instruction_durations, is not forwarded).
# Not forwarded on purpose: init_method (the nested pipeline uses the default init stage: no recursion into the guard),
# scheduling_method, instruction_durations and timing_constraints (scheduling only adds delays and the guard compares
# two-qubit counts; the durations cannot be passed to generate_preset_pass_manager anyway), and basis_gates / coupling_map
# when a target is present (transpile() always builds one; it carries both, and passing all three would make Qiskit filter
# the target a second time). The optimization level is the outer call's. seed_transpiler is handled in ``_inner``.
_NESTED_FIELDS = ("initial_layout", "layout_method", "routing_method", "translation_method", "approximation_degree",
                  "unitary_synthesis_method", "unitary_synthesis_plugin_config", "hls_config", "optimization_method",
                  "qubits_initially_zero")


def _accepted_by_generate_preset():
    """Names the installed ``generate_preset_pass_manager`` accepts, or None when it takes ``**kwargs`` (any wrapper, e.g. a
    test harness, then receives everything: a ``(*a, **k)`` wrapper used to make this return {'a', 'k'} and every keyword,
    target and seed included, was silently filtered out of the nested pipeline)."""
    import inspect
    from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
    params = inspect.signature(generate_preset_pass_manager).parameters
    if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return None
    return set(params)


# Config fields without which the nested compilation is not the outer one: when the outer call has them (non-None) and the
# installed function cannot take them, the guard declines (returns the input unchanged) instead of comparing the wrong thing.
_ESSENTIAL = ("target", "basis_gates", "coupling_map", "seed_transpiler", "initial_layout", "layout_method", "routing_method",
              "translation_method", "hls_config")


class _GuardedRewrite(TransformationPass):
    """Whole-circuit guard: run the rewrite, then the REST OF THE PRESET PIPELINE on both versions (same level, same
    target, same seed as the outer compilation) and hand on the version with fewer two-qubit gates (ties: the original).
    Costs two nested compilations on top of the outer one. The nested pipeline is the default init stage plus the
    caller's own layout/routing/translation/optimization stages, rebuilt from the PassManagerConfig.

    Seed. With ``seed_transpiler`` set, both nested compilations and the outer one are the same deterministic pipeline, so the
    comparison is exact for this call. Without it, ONE seed is drawn per guard run and used for both nested compilations (a fair
    comparison); the outer compilation that follows draws its own seed, so the final circuit can still differ from the
    nested one and the guarantee is then "better on the seed that was drawn", not "better on the seed that is used"
    (``self.nested_seed`` records it)."""

    def __init__(self, pass_manager_config, optimization_level, **flags):
        super().__init__()
        self.cfg, self.level, self.flags = pass_manager_config, optimization_level, flags
        self.chosen = None
        self.nested_seed = None
        self.nested_kwargs = None
        self.counts = None            # (two-qubit count of the input, of the rewrite) from the nested compilations
        self.dropped = ()             # essential config fields the installed Qiskit cannot take (guard then declines)

    def _inner(self):
        from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
        c = self.cfg
        ok = _accepted_by_generate_preset()
        kw = {}
        if getattr(c, "target", None) is not None:
            kw["target"] = c.target
        else:
            kw["basis_gates"], kw["coupling_map"] = getattr(c, "basis_gates", None), getattr(c, "coupling_map", None)
        for name in _NESTED_FIELDS:
            v = getattr(c, name, None)
            if name == "approximation_degree" or v is not None:     # None is meaningful for approximation_degree
                kw[name] = v
        seed = getattr(c, "seed_transpiler", None)
        if seed is None:
            if self.nested_seed is None:
                import random
                self.nested_seed = random.SystemRandom().randrange(2 ** 31)
            seed = self.nested_seed
        kw["seed_transpiler"] = seed
        if ok is not None:
            kw = {k: v for k, v in kw.items() if k in ok}
        self.dropped = tuple(f for f in _ESSENTIAL if getattr(c, f, None) is not None and f not in kw
                             and not (f in ("basis_gates", "coupling_map") and "target" in kw))
        self.nested_kwargs = kw
        return generate_preset_pass_manager(self.level if self.level is not None else 2, **kw)

    def run(self, dag):
        qc = dag_to_circuit(dag, copy_operations=False)
        self.nested_seed = None             # a new seed is drawn per run when the caller gave none
        self.counts = None
        cand = optimize(qc, coupling_map=getattr(self.cfg, "coupling_map", None), target=getattr(self.cfg, "target", None),
                        **self.flags)
        if cand.count_ops() == qc.count_ops() and len(cand.data) == len(qc.data):
            self.chosen = "input"
            return dag
        pm = self._inner()
        if self.dropped:                    # the nested pipeline would not be the outer one: no honest comparison, so stock
            self.chosen = "declined"
            return dag
        a, b = _count_2q(pm.run(qc)), _count_2q(pm.run(cand))
        self.counts = (a, b)
        self.chosen = "rewrite" if b < a else "input"
        return circuit_to_dag(cand) if b < a else dag


class ParlineInitPassManager(PassManagerStagePlugin):
    """init_method="parline": Qiskit's default init stage for the requested level, with steps A and B placed in
    front of it, i.e. before generate_unroll_3q (UnitarySynthesis + HighLevelSynthesis) expands ccx and friends."""

    _kwargs = dict(cancel=True, table=True, relative_phase=False)

    def pass_manager(self, pass_manager_config, optimization_level=None):
        init = _default_init(pass_manager_config, optimization_level)
        head = PassManager([ParlineToffoliRewrite(**self._kwargs, **_stage_kwargs(pass_manager_config))])
        return head if init is None else head + init


class ParlineRelPhaseInitPassManager(ParlineInitPassManager):
    """init_method="parline_relphase": as "parline" plus step C (relative-phase Toffoli)."""

    _kwargs = dict(cancel=True, table=True, relative_phase=True)


class ParlineFullInitPassManager(ParlineInitPassManager):
    """init_method="parline_full": steps A, B, C and D (block table)."""

    _kwargs = dict(cancel=True, table=True, relative_phase=True, resynth=True)


class ParlineMaxInitPassManager(ParlineInitPassManager):
    """init_method="parline_max": parline_full plus step C2 (relative-phase chains) and step E (phase polynomial, with
    Toffoli expansion). Not worse than stock on any of the 41 benchmark circuits on all-to-all (seeds 0..4), but slightly
    worse in total than ``parline_c2pp`` (hwb8 +41 cz on all-to-all, several circuits +1..+2 on heavy-hex and line)."""

    _kwargs = dict(cancel=True, table=True, relative_phase=True, resynth=True, relphase_chain=True, phase_poly=True,
                   pp_expand=True)


class ParlineC2PPInitPassManager(ParlineInitPassManager):
    """init_method="parline_c2pp": steps A, B, C, D, C2 and E (no Toffoli expansion before E). The recommended unguarded
    configuration: on all-to-all never worse than stock level 3 on the 41 benchmark circuits for seeds 0..4 (min and median);
    on heavy-hex and line it is better in total but can lose on single circuits."""

    _kwargs = dict(cancel=True, table=True, relative_phase=True, resynth=True, relphase_chain=True, phase_poly=True)


class ParlineGuardInitPassManager(ParlineInitPassManager):
    """init_method="parline_guard": the parline_c2pp configuration, kept only if the whole compilation (the rest of the
    preset pipeline, same level/target/seed) comes out with fewer two-qubit gates than for the unmodified circuit.
    Guarantee, with ``seed_transpiler`` set: for the target, level and seed of THIS transpile call the result is never worse
    than stock in two-qubit gate count (the nested compilations are the same deterministic pipeline as the outer one).
    Without ``seed_transpiler``: one seed is drawn and used for both nested compilations (a fair comparison), but the outer
    compilation draws its own, so only "better on the drawn seed" holds, not "better on the seed that is used".
    The guarantee is strict only with ``seed_transpiler`` set; without it the two nested compilations are independent random
    runs and it does not hold strictly. When an essential argument (target, coupling map, basis gates, seed, layout, routing or
    translation method, HLS config) cannot be passed on to the nested compilations, the guard declines (``chosen == "declined"``)
    and the stock pipeline runs on the input.
    Costs two extra compilations. The nested pipeline gets every PassManagerConfig field that the installed
    ``generate_preset_pass_manager`` accepts (see ``_NESTED_FIELDS``; a ``**kwargs`` signature accepts all), except scheduling."""

    _kwargs = ParlineC2PPInitPassManager._kwargs

    def pass_manager(self, pass_manager_config, optimization_level=None):
        init = _default_init(pass_manager_config, optimization_level)
        head = PassManager([_GuardedRewrite(pass_manager_config, optimization_level, **self._kwargs)])
        return head if init is None else head + init


class _PauliGuardedRewrite(_GuardedRewrite):
    """Step P with a whole-circuit acceptance test, built on ``_GuardedRewrite`` (same nested pipeline, same argument forwarding, same
    decline path). Candidates, in order: ``input`` (the circuit as given: stock), ``base`` (the parline_c2pp rewrite), then for each variant in
    ``variants`` the base circuit rewritten by ``pauli.rewrite`` ('fold'/'synth'/'synthc'/'gsynth' on the base circuit; 'yfold'/'ysynth'/'ygsynth' on the base circuit after
    Qiskit's own expansion of three-qubit gates, so Toffolis appear as Clifford+T). 'synth' is Rustiq, 'gsynth' our own greedy synthesiser
    (``greedy.py``), 'synthc' Rustiq in chunks (not in the default list: it costs the most time).
    The default list is ``VARIANTS``; the environment variable PAULI_EXTRA_VARIANTS ("synthc,...")
    appends further variants. Every candidate is compiled with the rest of the preset
    pipeline (same level, target, seed as the outer call) and the one with the fewest two-qubit gates is handed on; a candidate replaces an
    earlier one only if it is strictly cheaper. With ``seed_transpiler`` set the result is therefore never worse than stock and never worse than
    parline_c2pp for this call (same guarantee and the same limits as ``parline_guard``). When the nested pipeline cannot be the outer one the
    pass declines and returns the input.
    Cost limits (a candidate that exceeds one is skipped and recorded in ``self.skipped``; the input and base candidates are never skipped):
    ``MAX_GATES`` (no Pauli candidate when the base circuit has more gates), ``GROWTH`` (a candidate with more than GROWTH times the gates of its
    source, plus 500, is not compiled), a deterministic work limit ``WORK_FACTOR * (gates of the input) + WORK_FLOOR`` on the gates handed to the nested
    compiles (it depends on the circuits only, not on the machine), and, as a generous safety net only, a wall-clock budget
    ``BUDGET_FACTOR * (time of the nested compile of the input) + BUDGET_FLOOR`` seconds on everything spent so far: no further candidate is generated or compiled once it is exceeded. A compile that has started is not interrupted.
    Global phase: exact for fold candidates (booked analytically), for synth candidates when each region has at most ``pauli.PHASE_MAX_QUBITS``
    qubits; ``self.phase_exact`` is False when a chosen candidate's phase could not be restored (then equal only up to a global phase)."""

    VARIANTS = ("yfold", "gsynth", "ygsynth", "synth", "ysynth")
    MAX_GATES = 60000
    GROWTH = 6
    # Deterministic work limit: a Pauli candidate is generated and compiled only while the gates handed to the nested compiles so far (input, base and
    # the earlier candidates) plus the candidate's gates stay within WORK_FACTOR * (gates of the input) + WORK_FLOOR. It depends on the circuits only,
    # not on the machine load. The wall-clock budget below is kept as a generous safety net only (it can still make a result load-dependent when a
    # compile is extremely slow); set WORK_FACTOR to None to switch the deterministic rule off.
    WORK_FACTOR = 30.0
    WORK_FLOOR = 5000
    BUDGET_FACTOR = 40.0
    BUDGET_FLOOR = 300.0
    MAX_ROTATIONS = 4000
    # Pruning (deterministic: it depends on the circuits and their compiled counts only, never on the clock). PRUNE=False (or the environment variable
    # PARLINE_PAULI_PRUNE=0) restores the unpruned behaviour for comparison. Rules, each recorded in ``self.pruned`` as (candidate, reason):
    #   y-same   the unrolled circuit equals the base circuit (no three-qubit gate was expanded) and the plain twin of a y-variant (gsynth for ygsynth,
    #            synth for ysynth) is in the list before it: it would regenerate the circuit of its twin, so it is not generated (exact: the result is
    #            the same). yfold has no plain twin in the default list, so it always runs;
    #   ysynth   the second Rustiq candidate runs only when the y-family is leading, i.e. ``ygsynth`` compiled strictly cheaper than input, base and yfold;
    #   raw      a candidate whose raw two-qubit count exceeds ``RAW_FACTOR`` times the cheapest compiled count so far is not compiled (None: rule off).
    # The deferred per-region phase of synth candidates (``pauli.finish_phase``) is computed for the kept candidate only (exact, a pure speed-up).
    PRUNE = True
    RAW_FACTOR = None

    def __init__(self, pass_manager_config, optimization_level, variants=None, prune=None, **flags):
        super().__init__(pass_manager_config, optimization_level, **flags)
        if prune is None:
            import os
            prune = self.PRUNE and os.environ.get("PARLINE_PAULI_PRUNE", "1") != "0"
        self.prune = bool(prune)
        self.pruned = []              # [(candidate, reason)] rule-based skips (see PRUNE)
        self.raw = {}                 # candidate -> raw two-qubit gate count (diagnostics)
        if variants is not None:
            self.variants = tuple(variants)
        else:       # PAULI_EXTRA_VARIANTS="gsynth,ygsynth": extra candidates appended (default none: results unchanged)
            import os
            extra = tuple(v.strip() for v in os.environ.get("PAULI_EXTRA_VARIANTS", "").split(",") if v.strip())
            self.variants = self.VARIANTS + extra
        self.candidates = None        # [(name, two-qubit count or None, seconds)]
        self.skipped = []             # [(candidate, reason)]
        self.phase_exact = None
        self.errors = []
        self.stats = {}

    def _unrolled(self, qc):
        """``qc`` after Qiskit's own expansion of three-qubit-and-larger gates (the first two stages of the init stage: UnitarySynthesis and
        HighLevelSynthesis with min_qubits=3, built from the PassManagerConfig like ``generate_unroll_3q`` does). Nothing else of the init stage
        is run: ElidePermutations would move a qubit permutation into the layout, where this circuit-to-circuit step cannot carry it."""
        from qiskit.transpiler.preset_passmanagers.common import generate_unroll_3q
        c = self.cfg
        kw = dict(target=getattr(c, "target", None), basis_gates=getattr(c, "basis_gates", None),
                  approximation_degree=getattr(c, "approximation_degree", 1.0), unitary_synthesis_method=getattr(c, "unitary_synthesis_method", None) or "default",
                  unitary_synthesis_plugin_config=getattr(c, "unitary_synthesis_plugin_config", None), hls_config=getattr(c, "hls_config", None),
                  qubits_initially_zero=getattr(c, "qubits_initially_zero", True), optimization_level=self.level if self.level is not None else 2)
        return generate_unroll_3q(**kw).run(qc)

    def run(self, dag):
        import time
        from . import pauli as _pauli
        qc = dag_to_circuit(dag, copy_operations=False)
        self.nested_seed = None
        self.counts = None
        self.errors, self.skipped, self.pruned, self.raw = [], [], [], {}
        self.phase_exact = True
        t_start = time.time()
        base = optimize(qc, coupling_map=getattr(self.cfg, "coupling_map", None), target=getattr(self.cfg, "target", None), **self.flags)
        t_base = round(time.time() - t_start, 3)
        gen_s = {}                          # diagnostics only: seconds spent generating each candidate (not the nested compile)
        self.chosen = "input"
        pm = self._inner()
        if self.dropped:                    # the nested pipeline would not be the outer one: no honest comparison, so stock
            self.chosen = "declined"
            return dag
        cands = [("input", qc, True, [])]       # (name, circuit, phase exact, pending per-region phases)
        if base != qc:
            cands.append(("base", base, True, []))
        counts = []

        def compile_(name, c):
            t0 = time.time()
            try:
                k = _count_2q(pm.run(c))
            except Exception as ex:
                if name in ("input", "base"):
                    raise
                self.errors.append((name, type(ex).__name__ + ": " + str(ex)[:120]))
                k = None
            counts.append((name, k, round(time.time() - t0, 3)))
            return time.time() - t0
        t_in = compile_("input", qc)
        for name, c, _, _ in cands[1:]:
            compile_(name, c)
        limit = self.BUDGET_FACTOR * t_in + self.BUDGET_FLOOR
        work = len(qc.data) + (len(base.data) if base != qc else 0)      # gates handed to the nested compiles so far
        work_limit = None if self.WORK_FACTOR is None else self.WORK_FACTOR * len(qc.data) + self.WORK_FLOOR
        init = None
        for v in self.variants:
            spent = time.time() - t_start
            if len(base.data) > self.MAX_GATES:
                self.skipped.append((v, f"base circuit has {len(base.data)} gates (limit {self.MAX_GATES})"))
                continue
            if spent > limit:
                self.skipped.append((v, f"time budget: {spent:.1f}s spent, limit {limit:.1f}s"))
                continue
            if self.prune and v == "ysynth" and "ygsynth" in self.variants[:self.variants.index(v)]:
                cd = dict((n, k) for n, k, _ in counts)
                others = [cd[n] for n in ("input", "base", "yfold") if cd.get(n) is not None]
                if cd.get("ygsynth") is None or cd["ygsynth"] >= min(others):
                    self.pruned.append((v, "ygsynth is not strictly cheaper than input, base and yfold" if cd.get("ygsynth") is not None else "no ygsynth candidate"))
                    continue
            try:
                src = base
                if v.startswith("y"):
                    if init is None:
                        init = self._unrolled(base)
                    if self.prune and v[1:] in self.variants[:self.variants.index(v)] and init == base:
                        self.pruned.append((v, "y-same: unrolled circuit equals the base circuit"))
                        continue
                    src = init
                    if len(src.data) > self.MAX_GATES:
                        self.skipped.append((v, f"unrolled circuit has {len(src.data)} gates (limit {self.MAX_GATES})"))
                        continue
                st = {}
                t_g = time.time()
                c = _pauli.rewrite(src, v[1:] if v.startswith("y") else v, stats=st, max_rotations=self.MAX_ROTATIONS, defer_phase=self.prune)
                gen_s[v] = round(time.time() - t_g, 3)
                self.skipped.extend((v, r) for r in st.get("skipped", []))
                if c is src:
                    continue                # nothing changed
                if any(c == o for _, o, _, _ in cands):
                    continue
                if len(c.data) > self.GROWTH * len(src.data) + 500:
                    self.skipped.append((v, f"candidate has {len(c.data)} gates, source {len(src.data)} (growth limit {self.GROWTH}x)"))
                    continue
                if work_limit is not None and work + len(c.data) > work_limit:
                    self.skipped.append((v, f"work limit: {work} + {len(c.data)} gates against {work_limit:.0f}"))
                    continue
                if time.time() - t_start > limit:
                    self.skipped.append((v, f"time budget after generation: {time.time() - t_start:.1f}s, limit {limit:.1f}s"))
                    continue
                self.raw[v] = c.num_nonlocal_gates()
                if self.prune and self.RAW_FACTOR is not None:
                    ks = [k for _, k, _ in counts if k is not None]
                    if ks and self.raw[v] > self.RAW_FACTOR * min(ks):
                        self.pruned.append((v, f"raw: {self.raw[v]} two-qubit gates against best compiled {min(ks)} (factor {self.RAW_FACTOR})"))
                        continue
                cands.append((v, c, bool(st.get("phase_exact", True)), st.get("pending_phase") or []))
                work += len(c.data)
                compile_(v, c)
            except Exception as ex:         # a failed candidate is dropped, never the input or base
                self.errors.append((v, type(ex).__name__ + ": " + str(ex)[:120]))
        self.candidates = counts
        best = 0
        for i, (name, k, _) in enumerate(counts):
            if k is not None and k < counts[best][1]:
                best = i
        name, out, exact, pend = cands[best]
        if pend:
            out, ok = _pauli.finish_phase(out, pend)
            exact = exact and ok
        self.chosen = name
        self.counts = (counts[0][1], counts[best][1])
        self.phase_exact = exact
        self.stats = dict(chosen=name, candidates=counts, skipped=list(self.skipped), errors=list(self.errors), phase_exact=exact,
                          seconds=round(time.time() - t_start, 3), nested_budget=round(limit, 2),
                          t_base=t_base, t_gen=gen_s, pruned=list(self.pruned), raw=dict(self.raw))
        if out is qc:
            return dag
        return circuit_to_dag(out)


class ParlinePauliInitPassManager(ParlineInitPassManager):
    """init_method="parline_pauli": parline_c2pp plus step P (Pauli-rotation regions, ``pauli.py``). The input, the plain parline_c2pp rewrite
    and the Pauli candidates are all compiled with the rest of the pipeline and the strictly cheapest wins (ties go to the earlier one: input,
    then parline_c2pp); with ``seed_transpiler`` set the result is never worse than stock nor than parline_c2pp for this call, see
    ``_PauliGuardedRewrite`` (also for the cost limits). Off by default: the other init methods are unchanged. Exact; the global phase is restored for
    fold candidates always and for synth candidates when each region has at most 16 qubits (``phase_exact`` says), otherwise only up to a global phase."""

    _kwargs = ParlineC2PPInitPassManager._kwargs

    def pass_manager(self, pass_manager_config, optimization_level=None):
        init = _default_init(pass_manager_config, optimization_level)
        head = PassManager([_PauliGuardedRewrite(pass_manager_config, optimization_level, **self._kwargs)])
        return head if init is None else head + init
