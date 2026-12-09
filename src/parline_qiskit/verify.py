"""Exact local verification of rewrites (``verify=True`` mode of ``ParlineToffoliRewrite`` / ``optimize_verified``).

Every rewrite the pass applies replaces a small *window* of the circuit by another list of gates. The checker takes the
window (the gates the rewrite touched, plus every gate that lies on a path between them: the convex hull in the gate
dependency graph, so gates commuted past are included), computes the unitary of the window before and after on ONLY the
qubits the window touches, and requires them to be equal up to a global phase (tolerance 1e-9, entrywise). The phase the
pass books is also compared (``phase_mismatch`` counts windows where it differs, which would be a bookkeeping error, not a
wrong rewrite).

Two exact methods, both with plain numpy and no sampling:
  * ``dense``: the 2^n x 2^n matrix of the window, n <= DENSE_MAX (12) qubits.
  * ``truth_table``: for windows that are *monomial* (every gate maps each basis state to one basis state times a phase:
    permutations, diagonal gates, rccx), the map x -> (phase(x), destination(x)) over all 2^n inputs, n <= MONO_MAX (22).
    Used when a window has more than 12 qubits (chains of Toffolis on up to 20 qubits). Equality of two monomial matrices
    is exactly equality of these two arrays (up to one constant phase), so this is a full proof, not a sample.
A third exact method, ``pairwise``, is used only when a window fits neither: step A (the two cancelled gates g and h multiply to
the identity up to phase and g commutes, exact matrix check on the qubits of g and x, with every gate x between them in the window,
hence g M h = M g h = M) and step C (the replacement pair is ccx.G and its mirror for a diagonal G on the three qubits, and G commutes
with every gate between them that touches those qubits). These prove the rewrite but are not the window unitary; counted apart.
A window that fits none (or a gate without a matrix) is reported as ``unverified`` with the reason.
Step A is stricter: its pairs are searched (see ``Verifier.cancellations``), and a cancellation that no proved pair covers is
DECLINED, not left unverified: the gates stay in the circuit, ``declined`` counts them, and the output of step A is the
proved model. So in verify mode step A can never return a rewrite that was not proved.

After every step the model of the circuit (the program with all verified replacements applied) is compared gate by gate with
the circuit the step actually returned, and the global phase the step booked is compared with the sum of the window phases;
a divergence raises RewriteVerificationError. Then "each window equal" implies "step output equals step input" by
composition.
"""
from __future__ import annotations

import cmath
import math
import time

import numpy as np
from qiskit.quantum_info import Operator

TOL = 1e-9
DENSE_MAX = 12
MONO_MAX = 22

__all__ = ["RewriteVerificationError", "VerifyReport", "Verifier", "verify_window"]


class RewriteVerificationError(AssertionError):
    """A window rewrite is not equal to the window it replaced (or the step output differs from the checked model)."""


# ------------------------------------------------------------------------------------------ gate matrices
_MAT = {}


def _matrix(op):
    try:
        params = tuple(round(float(p), 14) for p in op.params)
    except (TypeError, ValueError):
        params = None
    key = None if params is None else (type(op).__name__, op.name, params, op.num_qubits, getattr(op, "ctrl_state", None))
    if key is not None and key in _MAT:
        return _MAT[key]
    M = np.asarray(Operator(op).data, dtype=complex)
    if key is not None:
        _MAT[key] = M
    return M


def _mono_form(op):
    """(destination index per column, phase per column) if the gate matrix is monomial, else None."""
    M = _matrix(op)
    k = M.shape[0]
    rows = np.argmax(np.abs(M), axis=0)
    vals = M[rows, np.arange(k)]
    ok = np.all(np.abs(np.abs(vals) - 1) < 1e-9) and len(set(rows.tolist())) == k
    if ok:
        R = M.copy()
        R[rows, np.arange(k)] = 0
        ok = np.abs(R).max(initial=0.0) < 1e-9
    return (rows.astype(np.int64), vals) if ok else None


# ------------------------------------------------------------------------------------------ window unitaries
def _dense(ops, qpos, n, cols=None):
    """Matrix of the gate list (op, qubit tuple) on n qubits (local positions qpos), little-endian like Qiskit;
    only the columns ``cols`` (a range) if given (columns are independent, so chunks give the exact same entries)."""
    N = 1 << n
    cols = range(N) if cols is None else cols
    E = np.zeros((N, len(cols)), dtype=complex)
    E[np.arange(cols.start, cols.stop), np.arange(len(cols))] = 1.0
    U = E.reshape((2,) * n + (len(cols),))
    for op, qs in ops:
        G = _matrix(op)
        k = len(qs)
        Gt = G.reshape((2,) * (2 * k))
        axes = [n - 1 - qpos[q] for q in reversed(qs)]
        U = np.tensordot(Gt, U, axes=(list(range(k, 2 * k)), axes))
        U = np.moveaxis(U, list(range(k)), axes)
    return U.reshape(N, len(cols))


def _mono(ops, qpos, n):
    N = 1 << n
    dest = np.arange(N, dtype=np.int64)
    ph = np.ones(N, dtype=complex)
    for op, qs in ops:
        form = _mono_form(op)
        if form is None:
            return None
        dst, g = form
        pq = [qpos[q] for q in qs]
        y = np.zeros(N, dtype=np.int64)
        for j, q in enumerate(pq):
            y |= ((dest >> q) & 1) << j
        ny = dst[y]
        mask = 0
        for q in pq:
            mask |= 1 << q
        d2 = dest & ~mask
        for j, q in enumerate(pq):
            d2 |= ((ny >> j) & 1) << q
        dest, ph = d2, ph * g[y]
    return dest, ph


def verify_window(before, after, delta=0.0, tol=TOL):
    """Compare two gate lists ``[(op, (qubit, ...)), ...]`` (qubits are any hashables) as unitaries on the qubits they
    touch: ``before == exp(i*delta) * after`` up to a global phase.  Returns a dict(ok, phase_exact, method, n, reason)."""
    qs = sorted({q for _, w in list(before) + list(after) for q in w}, key=lambda x: (str(type(x)), x))
    n = len(qs)
    qpos = {q: i for i, q in enumerate(qs)}
    res = dict(ok=None, phase_exact=None, method=None, n=n, reason=None, angle=0.0)
    try:
        if n <= DENSE_MAX:
            A, B = _dense(before, qpos, n), _dense(after, qpos, n)
            k = int(np.argmax(np.abs(B)))
            z = A.flat[k] / B.flat[k]
            ok = abs(abs(z) - 1) < 1e-7 and np.abs(A - z * B).max() < tol
            res.update(method="dense", ok=bool(ok), angle=float(cmath.phase(z)),
                       phase_exact=bool(ok and abs(z - cmath.exp(1j * delta)) < 1e-7))
            return res
        if n <= MONO_MAX:
            a, b = _mono(before, qpos, n), _mono(after, qpos, n)
            if a is None or b is None:
                res.update(reason=f"{n} qubits and the window is not monomial")
                return res
            if not np.array_equal(a[0], b[0]):
                res.update(method="truth_table", ok=False)
                return res
            z = a[1][0] / b[1][0]
            ok = abs(abs(z) - 1) < 1e-7 and np.abs(a[1] - z * b[1]).max() < tol
            res.update(method="truth_table", ok=bool(ok), angle=float(cmath.phase(z)),
                       phase_exact=bool(ok and abs(z - cmath.exp(1j * delta)) < 1e-7))
            return res
        res.update(reason=f"{n} qubits (more than {MONO_MAX})")
    except Exception as e:  # noqa: BLE001 - e.g. a gate without a matrix
        res.update(reason=f"{type(e).__name__}: {str(e)[:80]}")
    return res


# ------------------------------------------------------------------------------------------ report
class VerifyReport:
    """Counts per step: applied (rewrites), exact (dense window check), truth_table (monomial window check over all inputs),
    pairwise (step A, window too large: inverse pair plus commutation with everything in between),
    unverified (could not be checked, with reason in ``unverified_list``), phase_mismatch,
    declined (step A: cancelled gates that could not be proved; they were kept, so the output is still fully proved)."""

    def __init__(self):
        self.steps = {}
        self.unverified_list = []
        self.max_qubits = 0
        self.seconds = 0.0
        self.declined_gates = 0    # gates kept because their cancellation could not be proved
        self.declined_cost = 0     # cz-equivalent cost of the gates of declined rewrites (see _cz_cost)

    def count(self, step):
        return self.steps.setdefault(step, dict(applied=0, exact=0, truth_table=0, pairwise=0, unverified=0, phase_mismatch=0, declined=0))

    def totals(self):
        t = dict(applied=0, exact=0, truth_table=0, pairwise=0, unverified=0, phase_mismatch=0, declined=0)
        for c in self.steps.values():
            for k in t:
                t[k] += c[k]
        return t

    def as_dict(self):
        return dict(steps=self.steps, totals=self.totals(), unverified=self.unverified_list[:50], max_qubits=self.max_qubits,
                    seconds=round(self.seconds, 2), declined_gates=self.declined_gates, declined_cost=self.declined_cost)

    def __repr__(self):
        return f"VerifyReport({self.totals()})"


def _cz_cost(op):
    """Rough cz cost of one gate if it were compiled to cz: used only to size declined rewrites in the report."""
    n = op.num_qubits
    if n == 1:
        return 0
    if n == 2:
        return 3 if op.name == "swap" else 1
    return {3: 6}.get(n, 2 * (2 ** n - n - 1) if n > 3 else 0)


class _Model:
    """Program-order model of one step's input: slots[i] = list of (op, qubit-int tuple) at position i."""

    def __init__(self, qc):
        qidx = {q: i for i, q in enumerate(qc.qubits)}
        self.slots = [[(ci.operation, tuple(qidx[q] for q in ci.qubits))] for ci in qc.data]
        self.qsets = [frozenset(qidx[q] for q in ci.qubits) for ci in qc.data]

    def qubits(self, p):
        return self.qsets[p]

    def hull(self, T):
        """Positions that are on a dependency path between two positions of T (T included)."""
        lo, hi = min(T), max(T)
        fwd, taint = set(), set()
        for p in range(lo, hi + 1):
            if p in T or (self.slots[p] and not taint.isdisjoint(self.qsets[p])):
                fwd.add(p)
                taint |= self.qsets[p]
        bwd, taint = set(), set()
        for p in range(hi, lo - 1, -1):
            if p in T or (self.slots[p] and not taint.isdisjoint(self.qsets[p])):
                bwd.add(p)
                taint |= self.qsets[p]
        return sorted(fwd & bwd)

    def flat(self):
        return [(op.name, qs) for sl in self.slots for op, qs in sl]


class Verifier:
    """Collects window checks for one run of the pass. ``strict`` raises on the first failed window."""

    def __init__(self, strict=True, tol=TOL):
        self.report = VerifyReport()
        self.strict, self.tol = strict, tol

    # -- one window
    def _record(self, step, res, what):
        c = self.report.count(step)
        c["applied"] += 1
        self.report.max_qubits = max(self.report.max_qubits, res["n"])
        if res["ok"] is None:
            c["unverified"] += 1
            self.report.unverified_list.append(dict(step=step, reason=res["reason"], what=what))
            return
        if not res["ok"]:
            c["unverified"] += 1
            self.report.unverified_list.append(dict(step=step, reason="WINDOW NOT EQUAL", what=what))
            if self.strict:
                raise RewriteVerificationError(f"step {step}: window not equal ({what})")
            return
        c[{"dense": "exact", "truth_table": "truth_table", "pairwise": "pairwise"}[res["method"]]] += 1
        if not res["phase_exact"]:
            c["phase_mismatch"] += 1

    def apply(self, step, model, targets, new_slots, delta=0.0, what="", pair=None, moved=False, commit=True,
              convex=False, fallback=None):
        """Check and apply one rewrite to the model. targets: positions whose content changes; new_slots: position -> new
        gate list there (positions of ``targets`` not in new_slots become empty). Window = convex hull of the targets."""
        t0 = time.time()
        T = set(targets)
        H = model.hull(T)
        before = [g for p in H for g in model.slots[p]]
        after = [g for p in H for g in (new_slots[p] if p in new_slots else ([] if p in T else model.slots[p]))]
        unknown_phase = delta is None
        delta = 0.0 if unknown_phase else delta
        res = verify_window(before, after, delta, self.tol)
        if convex and set(H) != T:
            res = dict(res, ok=None, reason="the region is not convex in the original circuit")
        if moved and res["ok"] is not False:
            # the replacement sits at the last gate of the window: every other gate between the window's first and last
            # gate must be on other qubits, else moving the window gates past it is not justified by the window check
            QH = set().union(*[model.qsets[p] for p in H])
            if any(p not in H and model.slots[p] and not QH.isdisjoint(model.qsets[p]) for p in range(min(T), max(T) + 1)):
                res = dict(res, ok=None, reason="a gate between the window gates shares a qubit with the window")
        if res["ok"] is None and pair is not None:
            res = self._pairwise(model, pair, H, delta, res)
        if res["ok"] is None and fallback is not None:
            res = fallback(model, H, res)
        if unknown_phase and res["ok"]:
            # the window's own phase is not known in advance (step A: which gate pairs with which is searched, and a pair such as
            # rz(4 pi) with rz(-2 pi) multiplies to -I); only the SUM over the step is checked, in finish(), against the booked phase
            res = dict(res, phase_exact=True)
        self._record(step, res, what)
        for p in (T if commit else ()):
            model.slots[p] = list(new_slots.get(p, []))
            model.qsets[p] = frozenset(q for _, qs in new_slots.get(p, []) for q in qs)
        self.report.seconds += time.time() - t0
        return res

    def _pairwise(self, model, pair, H, delta, res):
        g, h = pair
        gop, hop = model.slots[g][0], model.slots[h][0]
        inv = verify_window([gop, hop], [], 0.0, self.tol)
        if not inv["ok"]:
            return res
        for p in H:
            if g < p < h:
                for x in model.slots[p]:
                    if not verify_window([gop, x], [x, gop], 0.0, self.tol)["ok"]:
                        return res
        return dict(res, ok=True, method="pairwise", angle=inv["angle"],
                    phase_exact=bool(abs(cmath.exp(1j * inv["angle"]) - cmath.exp(1j * delta)) < 1e-7))

    def relphase_fallback(self, model, H, res, i, k, qs, op1, op2):
        """Step C pair (i, k), window too large for the exact methods. Circuit [op1, M, op2] with op1 = G.ccx (time order ccx, then G),
        op2 = ccx.G^dagger = (time order G^dagger, then ccx) for a diagonal G on the three qubits, and G commuting with every gate of M that
        touches them, equals [ccx, M, ccx]: op2 M op1 = ccx G^+ M G ccx = ccx M ccx. All matrix checks are exact (tolerance 1e-9)."""
        from qiskit.circuit.library import CCXGate, UnitaryGate
        C = np.asarray(Operator(CCXGate()).data, dtype=complex)
        A1, A2 = _matrix(op1), _matrix(op2)
        if A1.shape != C.shape or A2.shape != C.shape or len(qs) != 3:
            return res
        G = A1 @ C.conj().T
        if np.abs(G - np.diag(np.diag(G))).max() > self.tol or np.abs(C @ G.conj().T - A2).max() > self.tol:
            return res
        Gg = UnitaryGate(G)
        for p in H:
            if i < p < k and not set(qs).isdisjoint(model.qsets[p]):
                for x in model.slots[p]:
                    if not verify_window([(Gg, tuple(qs)), x], [x, (Gg, tuple(qs))], 0.0, self.tol)["ok"]:
                        return res
        return dict(res, ok=True, method="pairwise", angle=0.0, phase_exact=True)

    def check_ops(self, step, before, after, delta=0.0, what=""):
        t0 = time.time()
        res = verify_window(before, after, delta, self.tol)
        self._record(step, res, what)
        self.report.seconds += time.time() - t0
        return res

    def finish_regions(self, step, qc, regions, out, phase_delta):
        """Step E: ``regions`` = [(positions in qc, replacement [(op, qubit ints)])], convex and disjoint. The output must have,
        on every wire, the original gates of that wire with the region's gates replaced (as one block) by the replacement's."""
        qidx = {q: i for i, q in enumerate(qc.qubits)}
        data = [(ci.operation.name, tuple(qidx[q] for q in ci.qubits)) for ci in qc.data]
        where = {p: k for k, (reg, _) in enumerate(regions) for p in reg}
        want, seen = {}, set()
        for p, (name, qs) in enumerate(data):
            k = where.get(p)
            for q in qs:
                if k is None:
                    want.setdefault(q, []).append((name, qs))
                elif (k, q) not in seen:
                    seen.add((k, q))
                    want.setdefault(q, []).extend((op.name, w) for op, w in regions[k][1] if q in w)
        got = {}
        for ci in out.data:
            qs = tuple(qidx[q] for q in ci.qubits)
            for q in qs:
                got.setdefault(q, []).append((ci.operation.name, qs))
        if got != want:
            raise RewriteVerificationError(f"step {step}: output differs from the verified model")
        self._phase_residual(step, phase_delta)

    def _phase_residual(self, step, phase_delta):
        if phase_delta is not None:
            d = (phase_delta + math.pi) % (2 * math.pi) - math.pi
            if abs(d) > 1e-7:
                self.report.count(step)["phase_mismatch"] += 1

    def finish(self, step, model, out, phase_delta, ordered=True):
        """The model after all rewrites of the step must be the circuit the step returned, and the phase it booked."""
        qidx = {q: i for i, q in enumerate(out.qubits)}
        got = [(ci.operation.name, tuple(qidx[q] for q in ci.qubits)) for ci in out.data]
        want = model.flat()
        if ordered:
            same = got == want
        else:      # same gates on every wire in the same order = same dependency graph (a topological re-ordering)
            def wires(seq):
                w = {}
                for name, qs in seq:
                    for q in qs:
                        w.setdefault(q, []).append((name, qs))
                return w
            same = wires(got) == wires(want)
        if not same:
            raise RewriteVerificationError(f"step {step}: output differs from the verified model")
        self._phase_residual(step, phase_delta)

    def _pair_proof(self, model, g, h):
        """Cheap exact proof that the gates at positions g < h cancel in the CURRENT model: they multiply to the identity up to
        phase and g commutes with every gate between them (inside the hull) that is still present. Returns the phase angle or None."""
        gop, hop = model.slots[g][0], model.slots[h][0]
        inv = verify_window([gop, hop], [], 0.0, self.tol)
        if not inv["ok"]:
            return None
        for p in model.hull({g, h}):
            if g < p < h:
                for x in model.slots[p]:
                    if not verify_window([gop, x], [x, gop], 0.0, self.tol)["ok"]:
                        return None
        return inv["angle"]

    def cancellations(self, qc, removed, out):
        """Step A removed the gates at the (sorted) positions ``removed`` of ``qc`` and returned ``out``.
        Qiskit's pass does not say which gate cancelled with which, and the nearest inverse on the same qubits is often
        not the partner (t, cx, tdg, cx, tdg: the nearest tdg is wrong). So the pairing is searched, not guessed:
        the candidate pairs (same qubits, inverse matrices) are tried shortest span first, a pair is accepted only when it is proved in the current model
        (``_pair_proof``), accepted pairs are removed from the model, and the search repeats until nothing more is accepted
        (a pair can become provable once the gates between its two members are gone). A removed gate left over that is the identity
        up to phase by itself is a single rewrite.
        Every accepted pair is then checked and recorded by ``apply`` (window first, pairwise if the window is too large).
        A removed gate that no accepted pair covers is DECLINED: it is put back, so the returned circuit is the model (the input
        with only proved removals applied), and counted under ``declined``. Returns None when ``out`` is the proved circuit,
        else the circuit to use instead."""
        model = _Model(qc)
        rem = list(removed)
        strict, self.strict = self.strict, False        # a failed pair may be the pairing, not the rewrite
        total = 0.0
        try:
            left = set(rem)
            cand = []
            for ai, g in enumerate(rem):
                for h in rem[ai + 1:]:
                    if g in left and h in left and model.qsets[h] == model.qsets[g] and \
                            verify_window([model.slots[g][0], model.slots[h][0]], [], 0.0, self.tol)["ok"]:
                        cand.append((h - g, g, h))
            cand.sort()
            progress = True
            while progress and cand:
                progress = False
                for k, (_, g, h) in enumerate(cand):
                    if g not in left or h not in left:
                        continue
                    if self._pair_proof(model, g, h) is None:
                        continue
                    res = self.apply("A", model, (g, h), {}, None, what="inverse pair", pair=(g, h))
                    if res["ok"]:
                        total += res["angle"]
                        left -= {g, h}
                        progress = True
                        break
            for g in sorted(left):                       # what is left and is the identity by itself (up to phase): a single
                if verify_window([model.slots[g][0]], [], 0.0, self.tol)["ok"]:
                    res = self.apply("A", model, (g,), {}, None, what="single gate")
                    if res["ok"]:
                        total += res["angle"]
                        left.discard(g)
        finally:
            self.strict = strict
        if not left:
            self.finish("A", model, out, out.global_phase - qc.global_phase - total, ordered=False)
            return None
        # decline: keep every gate no proved pair covers
        c = self.report.count("A")
        c["declined"] += (len(left) + 1) // 2           # a rewrite is one cancelled pair (or one identity gate)
        self.report.declined_gates += len(left)
        self.report.declined_cost += sum(_cz_cost(_Model(qc).slots[g][0][0]) for g in left)
        res = qc.copy_empty_like()
        res.global_phase = qc.global_phase + total
        for p, sl in enumerate(model.slots):
            if sl:
                res._append(qc.data[p])
        return res
