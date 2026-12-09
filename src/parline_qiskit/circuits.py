"""Load the bundled snapshot and turn gate lists into Qiskit circuits.

The data is JSON only. Gate names are looked up in a fixed table; nothing is exec'd or eval'd.
No network access.
"""
from __future__ import annotations

import hashlib
import json
from functools import lru_cache
from importlib import resources

from qiskit.circuit import QuantumCircuit


def gates_sha256(gates) -> str:
    """SHA-256 of the canonical JSON text of a gate list (an integrity check of the bundled file)."""
    return hashlib.sha256(json.dumps(gates, separators=(",", ":")).encode()).hexdigest()


@lru_cache(maxsize=1)
def load_snapshot() -> dict:
    with resources.files("parline_qiskit").joinpath("data/snapshot.json").open("r", encoding="utf-8") as f:
        snap = json.load(f)
    for c in snap["circuits"]:
        if gates_sha256(c["gates"]) != c["gates_sha256"]:
            raise ValueError(f"parline_qiskit: gate list of {c['id']} does not match its recorded hash")
    return snap


def snapshot_circuit(entry_id: str, helpers: int = 0) -> dict | None:
    """The snapshot record for a dictionary entry and helper count, or None."""
    for c in load_snapshot()["circuits"]:
        if c["id"] == entry_id and c["helpers"] == helpers:
            return c
    return None


def build_circuit(c: dict) -> QuantumCircuit:
    """Build snapshot circuit `c` on its own wires, as an exact drop-in for the Qiskit gate.

    Data qubit i starts on wire i. If the dictionary circuit leaves data qubit i on wire
    placement_out[i] != i, swaps appended at the end move it back (3 cz each). Qiskit's
    ElidePermutations pass (optimization level 2 and above) removes such swaps again.
    The global phase is set so that the circuit equals Qiskit's gate exactly.
    """
    n, n_data = c["qubits"], c["n_data"]
    if list(c["placement"]) != list(range(n_data)):
        raise ValueError("non-identity input placement is not supported")
    qc = QuantumCircuit(n, global_phase=float(c["global_phase"]))
    for g in c["gates"]:
        name = g[0]
        if name == "rz":
            qc.rz(float(g[2]), int(g[1]))
        elif name == "sx":
            qc.sx(int(g[1]))
        elif name == "x":
            qc.x(int(g[1]))
        elif name == "cz":
            qc.cz(int(g[1]), int(g[2]))
        else:
            raise ValueError(f"unsupported gate {name!r} in snapshot")
    cur = {i: w for i, w in enumerate(c["placement_out"][:n_data])}  # data qubit -> wire
    holds = {w: i for i, w in cur.items()}                          # wire -> data qubit
    for i in range(n_data):
        w = cur[i]
        if w != i:
            qc.swap(w, i)
            other = holds.get(i)
            holds[i], holds[w] = i, other
            cur[i] = i
            if other is not None:
                cur[other] = w
    return qc
