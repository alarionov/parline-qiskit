"""Step E builds only convex regions; nothing is dropped silently (counted in the pass's stats)."""
import random

import pytest
from qiskit import QuantumCircuit
from qiskit.converters import circuit_to_dag
from qiskit.quantum_info import Operator
from qiskit.transpiler import PassManager

import parline_qiskit.rewrite as rw
from parline_qiskit.rewrite import ParlineToffoliRewrite

C2PP = dict(cancel=True, table=True, relative_phase=True, resynth=True, relphase_chain=True, phase_poly=True)


def _regions(qc, maxq=20):
    data = list(qc.data)
    qidx = {q: i for i, q in enumerate(qc.qubits)}
    qsets = [tuple(qidx[q] for q in ci.qubits) for ci in data]
    kinds = []
    for ci in data:
        k = rw._c2_kind(ci.operation)
        kinds.append(k if k in rw._PP_KINDS else None)
    return rw._pp_regions(kinds, qsets, maxq)


def _all_convex(qc, regs):
    dag = circuit_to_dag(qc)
    nodes = sorted(dag.op_nodes(), key=lambda n: n._node_id)
    for reg in regs:
        d = circuit_to_dag(qc)
        ns = sorted(d.op_nodes(), key=lambda n: n._node_id)
        qs = sorted({qc.find_bit(q).index for i in reg for q in qc.data[i].qubits})
        wmap = {qc.qubits[q]: j for j, q in enumerate(qs)}
        d.replace_block_with_op([ns[i] for i in reg], QuantumCircuit(len(qs)).to_instruction(), wmap, cycle_check=True)
    return True


def _blocked_circuit():
    """h on q0 between two cx(0,1) groups: the old pass joined the later gates to the region through q1 (non-convex)."""
    qc = QuantumCircuit(3)
    for _ in range(3):
        qc.cx(0, 1)
        qc.t(1)
    qc.h(0)
    qc.cx(0, 1)
    qc.t(1)
    qc.cx(1, 2)
    return qc


def test_region_does_not_rejoin_through_a_blocked_qubit():
    qc = _blocked_circuit()
    regs = _regions(qc)
    h_idx = [i for i, ci in enumerate(qc.data) if ci.operation.name == "h"][0]
    for r in regs:
        assert not (min(r) < h_idx < max(r) and any(set(qc.find_bit(q).index for q in qc.data[i].qubits) & {0} for i in r if i > h_idx))
    assert _all_convex(qc, regs)


@pytest.mark.parametrize("seed", range(60))
def test_random_circuits_give_convex_regions_only(seed):
    r = random.Random(seed)
    n = r.randint(3, 6)
    qc = QuantumCircuit(n)
    for _ in range(r.randint(10, 40)):
        k = r.random()
        if k < 0.35:
            a, b = r.sample(range(n), 2)
            qc.cx(a, b)
        elif k < 0.55:
            qc.rz(r.uniform(0.1, 3), r.randrange(n))
        elif k < 0.7:
            qc.h(r.randrange(n))
        elif k < 0.8:
            a, b = r.sample(range(n), 2)
            qc.cz(a, b)
        elif k < 0.9:
            a, b = r.sample(range(n), 2)
            qc.swap(a, b)
        else:
            a, b, c = r.sample(range(n), 3)
            qc.ccx(a, b, c)
    regs = _regions(qc)
    assert sorted(i for reg in regs for i in reg) == sorted(set(i for reg in regs for i in reg))     # disjoint
    assert _all_convex(qc, regs)


def test_step_pp_counts_instead_of_swallowing_and_stays_exact():
    qc = _blocked_circuit()
    for _ in range(2):
        qc.cx(2, 0)
        qc.rz(0.3, 0)
        qc.cx(2, 0)
    st = {}
    out = rw._step_pp(qc, stats=st)
    assert st["pp_nonconvex"] == 0 and st["pp_synth_errors"] == 0 and st["pp_regions"] >= 1
    assert Operator(out).equiv(Operator(qc))


def test_pass_reports_pp_stats_and_verifies_every_region():
    qc = _blocked_circuit()
    for _ in range(3):
        qc.cx(0, 1)
        qc.cx(1, 2)
        qc.t(2)
        qc.cx(1, 2)
        qc.cx(0, 1)
    p = ParlineToffoliRewrite(verify=True, **C2PP)
    out = PassManager([p]).run(qc)
    assert {"pp_regions", "pp_replaced", "pp_synth_errors", "pp_nonconvex"} <= set(p.stats)
    assert p.stats["pp_nonconvex"] == 0
    assert Operator(out).equiv(Operator(qc))
    assert p.report.as_dict()["unverified"] == []
