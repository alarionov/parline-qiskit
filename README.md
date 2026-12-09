# parline-qiskit

Qiskit synthesis plugins that swap in small circuits from the Parline dictionary (https://parline.kmgn.ai/dictionary).
Two plugins, both in the `qiskit.synthesis` entry-point group:

- `mcx.parline`: X with 4 or 5 controls, when the gate has no spare qubit.
- `ModularAdder.parline`: modular adders on 1, 2 and 4 bits (3 bits on request).

The plugins do nothing unless you name them in an `HLSConfig`. They never make a circuit wider than the gate.
When they do not apply they return `None`, and Qiskit runs the next method in your list.

## Install

```
pip install git+https://github.com/alarionov/parline-qiskit
```

Once the package is on PyPI: `pip install parline-qiskit`.

Needs Python 3.10 or newer and Qiskit 2.6 or newer (below 3). Tested with Qiskit 2.6.3 only.

## Usage

```python
from qiskit import QuantumCircuit, transpile
from qiskit.transpiler.passes.synthesis.high_level_synthesis import HLSConfig

qc = QuantumCircuit(6)
qc.mcx([0, 1, 2, 3, 4], 5)  # 5 controls, no spare qubit
kw = dict(basis_gates=["rz", "sx", "x", "cz"], optimization_level=3, seed_transpiler=0)
stock = transpile(qc, **kw)
cfg = HLSConfig(mcx=["parline", "default"])
plugin = transpile(qc, hls_config=cfg, **kw)
print("cz without plugin:", stock.count_ops()["cz"])
print("cz with plugin:   ", plugin.count_ops()["cz"])
```

Output (Qiskit 2.6.3):

```
cz without plugin: 80
cz with plugin:    55
```

For adders use `HLSConfig(ModularAdder=["parline", "default"])`. Name `"default"` after `"parline"` so Qiskit falls back when the plugin declines.

The 3-bit adder is a numerical fit that differs from the exact gate by about 1e-8. It is off by default. Pass the option as a
`(name, options)` tuple:

```python
cfg = HLSConfig(ModularAdder=[("parline", {"allow_approximate": True}), "default"])
```

With it, a 3-bit adder on 6 qubits went from 21 to 15 cz in the test above.

## When it helps and when it does not

Measured with Qiskit 2.6.3, basis `rz, sx, x, cz`, optimization level 3, best of 10 seeds. cz counts, stock then with plugin.
The full table is in `RESULTS.md`.

| circuit | all-to-all | 19-qubit heavy-hex |
|---|---|---|
| MCX, 4 controls, no spare qubit | 36 to 26 | 49 to 43 |
| MCX, 5 controls, no spare qubit | 80 to 55 | 132 to 118 |
| Grover, 5 search qubits, no spare qubit | 144 to 104 | 249 to 189 |
| adder, 2 bits | 10 to 6 | 13 to 7 |
| adder, 4 bits | 40 to 26 | 70 to 46 |
| adder, 3 bits, default | 21 to 21 | 33 to 33 |
| adder, 3 bits, `allow_approximate=True` | 21 to 15 | 33 to 28 |
| MCX with a spare qubit, MCX with 3 controls, 1-bit adder | no change | no change |
| incrementer cascades, random MCX sequences | no change | no change |

It helps when an MCX with 4 or 5 controls has no clean or dirty ancilla to use, and for the small adders. Qiskit's default
already reaches the dictionary's count when a clean ancilla is free, so there is nothing to gain there. The plugin then declines.

Qiskit reports every idle qubit as an ancilla, clean or dirty. If any exists, `mcx.parline` declines. So inside wider circuits
the plugin rarely fires.

## What it does not do

- No network access, at install time or at run time. The circuits are in a JSON file inside the package. There is no update command.
- No incrementers or other gates: Qiskit 2.6.3 has no plugin point for them.
- MCX with 4 or 5 controls only, all controls on 1. With 3 controls the dictionary's best circuit needs a helper, so the plugin declines.
- Adders without carry-out only (`ModularAdder`). `HalfAdder` and `FullAdder` are not touched.
- It cannot see neighbouring gates. Stock constructions can cancel against what comes before and after; a dictionary circuit is a fixed block.
  A chain of gates can therefore come out worse than stock. The prototype saw this (up to +26% cz on incrementer cascades). It does not appear in the
  22 benchmark rows of v0.1, because there the plugin declines, but check your own circuit.
- To turn it off for one gate type, leave `"parline"` out of that type's list in `HLSConfig`, for example `HLSConfig(mcx=["default"])`
  or just do not pass `mcx` at all. Each gate type is configured on its own.
- Some circuits end with data qubits on other wires. The plugin appends swaps so the circuit is an exact drop-in (mcx5: 55 cz plus 3 for one swap; adder 4:
  26 cz plus 3). Qiskit's `ElidePermutations` pass removes these swaps at optimization level 2 and above. At level 0 or 1 you pay for them.

## How the circuits were checked, and where they come from

The circuits come from the Parline dictionary, logical form, best circuit with 0 helpers:
`https://parline.kmgn.ai/dictionary/<id>/logical/best-<helpers>`. Snapshot date: see `snapshot_date` in
`src/parline_qiskit/data/snapshot.json` (2026-12-09 for 0.1.0).

Per circuit the snapshot records the dictionary entry id, form, helper count, cz count, the gate list, and the SHA-256 of the OpenQASM text as the site
serves it. That hash is the one on the circuit's page and in the site's manifest. It lets you check that the file in the package is the file the site listed.

The snapshot is built by a script in the Parline project (not in this repository). That script checks every circuit against Qiskit's own gate:
operator equality including global phase, and once more as a 1-controlled gate. It refuses to write if one fails. A global phase is stored with each
circuit so that the returned circuit equals Qiskit's gate exactly and stays correct when controlled. The tests repeat these checks and recompute the hashes.

All checks are numerical (exact simulation to about 1e-13). They are not proofs.

## Versioning

New circuits arrive with new package releases. Nothing is fetched at run time. Pin the package version to pin the circuits.

## Limits and status

- Version 0.1.0. Small, tested with Qiskit 2.6.3 only, 53 tests (6 of them need the Parline project and are skipped here).
- The circuits are verified numerically and are not proved optimal. Better ones may appear in the dictionary later.
- The 3-bit adder is approximate (deviation about 1e-8) and off by default.
- Only cz counts were measured. No noise model, no hardware.
- Benchmarks are small (at most 10 qubits, at most about 1000 cz).

## Licence and author

Apache License 2.0, for the code and for the circuit data in the snapshot. See `LICENSE`.

Author: Artem Larionov. The circuits come from Parline (https://parline.kmgn.ai); questions to parline@kmgn.ai.
