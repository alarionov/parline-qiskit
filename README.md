# parline-qiskit

Qiskit plugins from Parline (https://parline.kmgn.ai). Two parts:

1. **A Toffoli rewrite stage** (new in 0.2). It runs at the start of `transpile`, before Qiskit expands Toffolis, and applies exact
   rewrites. Choose it with `init_method=...`. On 186 circuits that were not used to build it, it removed 5.8% of the two-qubit gates
   in total on an all-to-all target, up to 25% on some arithmetic families, and made no circuit worse. On routed hardware use the guarded method.
2. **Synthesis plugins** (since 0.1) that swap in small circuits from the Parline dictionary: `mcx.parline` for X with 4 or 5 controls
   and no spare qubit, and `ModularAdder.parline` for small modular adders.

Nothing runs unless you name it: an `init_method` for the rewrite stage, an `HLSConfig` for the synthesis plugins.

## Install

```
pip install git+https://github.com/alarionov/parline-qiskit
```

Once the package is on PyPI: `pip install parline-qiskit`.

Needs Python 3.10 or newer (only 3.12 was tested) and Qiskit 2.6 or newer, below 3 (only 2.6.3 was tested).

## Toffoli rewrite pass (init-stage methods)

**What to expect.** On a held-out set of 186 circuits that were not used to build or tune the pass, `parline_c2pp` cut the
`cz` count by **5.8%** in total on an all-to-all target (75 circuits better, 111 equal, 0 worse; Qiskit 2.6.3, level 3, seed 0).
The gain sits in few families: seven of the 22 families gained nothing. The pass was tuned on 41 development circuits,
where it saved 29%. That figure is from circuits the pass was tuned on and is not what to expect on new circuits.
On a routed target (27-qubit heavy-hex) the held-out saving is 3.1% for `parline_c2pp`, with 24 of 183 circuits worse at the best of three seeds,
and 3.4% with no circuit worse for `parline_guard` when `seed_transpiler` is set; use `parline_guard` on routed targets.

Qiskit expands each Toffoli (`ccx`) on its own at the start of `transpile`. This package adds a rewrite step
that runs before that expansion and sees the Toffolis as they are. Every rewrite is exact: the unitary stays
the same, and the global phase is tracked. The steps use the options below.

Pick a method with `init_method`:

```python
from qiskit import transpile

tc = transpile(qc, basis_gates=["cz", "rz", "sx", "x"], optimization_level=3,
               seed_transpiler=0, init_method="parline_c2pp")
```

### What the methods do

| `init_method` | steps | notes |
|---|---|---|
| `parline` | A, B | cancel inverse pairs; replace known Toffoli patterns from a table |
| `parline_relphase` | A, B, C | adds relative-phase Toffolis |
| `parline_full` | A, B, C, D | adds a table of small 3- and 4-qubit blocks |
| `parline_c2pp` | A, B, C, D, C2, E | adds relative-phase chains and phase-polynomial regions. The recommended unguarded method |
| `parline_guard` | as `parline_c2pp` | keeps the rewrite only if the full compilation for this target and seed has fewer two-qubit gates. Costs two extra compilations |
| `parline_max` | as `parline_c2pp`, plus Toffoli expansion before E | kept for compatibility. Not recommended: its total was worse than `parline_c2pp` in every layout we measured |

The steps:

- **A, cancel.** Removes pairs of mutually inverse gates (`ccx`, `ccz`, `cswap`, multi-controlled X, and
  single-qubit self-inverse pairs) across gates that commute with them. This is Qiskit's own
  `CommutativeInverseCancellation`, run before the Toffolis are expanded. If you only want this step, you can run that pass yourself.
- **B, table.** Replaces a known sequence of Toffolis and neighbouring Clifford gates with a stored circuit that has fewer `cz`.
  The table is `data/rewrite_table.json`. Each entry is checked when the table is loaded.
- **C, relative-phase pair.** `ccx(a,b,t) M ccx(a,b,t)` becomes `rccx M rccx^dagger` (3 `cz` each instead of 6) when the gates
  in `M` use the three qubits only as controls or as diagonal gates. The relative-phase Toffoli
  identity is textbook; see Maslov, arXiv:1508.03273.
- **C2, relative-phase chain.** The same identity applied to longer stretches of Toffolis, chosen by an exact search over the stretch.
- **D, block table.** Replaces a 3- or 4-qubit block found in `data/block_table.json` when the stored circuit has fewer `cz`
  than stock level 3 needs for that block.
- **E, phase polynomial.** Finds regions made only of `cx`, `x`, and diagonal gates and re-synthesises them with Qiskit's own
  GraySynth. The region is kept only if it compiles cheaper on an all-to-all test compile.

### Guarantees

Each guarantee below is stated as exactly as it is established.

- **Exactness of a rewrite.** Every rewrite replaces a set of gates by gates on the same qubits with the same unitary. With
  `verify=True` this is checked for each rewrite (see "Verify mode").
- **All-to-all, `parline_c2pp`.** On the 41 circuits of the development suite, the result was never worse than stock level 3
  (seeds 0 to 4). On a separate held-out set of 186 distinct circuits, it was never worse at seed 0. These are measurements, not a
  theorem. Stock level 3 is not monotone in its input, so a circuit outside these sets can come out worse.
- **Routed targets, `parline_c2pp`.** No guarantee. In total it was better, but single circuits were worse (numbers below).
- **`parline_guard`.** With `seed_transpiler` set: for the target, optimization level and seed of that one `transpile` call, the result has at
  most as many two-qubit gates as stock. This holds because the guard runs the same deterministic pipeline on both versions and
  keeps the cheaper one (a tie keeps the original). It does not cover another seed, level or target. It does not compare depth.
  The nested compilations take every `PassManagerConfig` field the installed `generate_preset_pass_manager` accepts (target, initial layout, layout,
  routing and translation methods, approximation degree, unitary-synthesis and HLS settings, `qubits_initially_zero`, optimization-stage plugin)
  and the same optimization level; scheduling is left out because it does not change two-qubit counts.
  Without `seed_transpiler` the guard draws one seed and uses it for both nested compilations, so the comparison is fair, but the outer
  compilation that follows draws its own seed. The guarantee is then only "fewer two-qubit gates on the seed that was drawn". Set `seed_transpiler` if you want the guarantee.
  Measured through the real `transpile()` call: 0 worse of 183 held-out circuits at each of seeds 0, 1, 2 (549 runs) and 0 of 41 development circuits (123 runs).
  The guarantee is strict only when `seed_transpiler` is set: the result is then exactly the stock result or the better rewrite. Without a seed the two
  nested compilations are independent random runs of the same pipeline, so the guarantee does not hold strictly.
  If the guard cannot pass an essential argument (target, coupling map, basis gates, seed, layout, routing or translation method, or HLS config) on to its inner compiles, it
  declines: it falls back to the stock pipeline and returns the input unchanged. A wrapper around `generate_preset_pass_manager` that takes `**kwargs` counts as accepting every argument.
  Measured on heavy-hex through `transpile()` with a seed: worse than stock on 0 of 1002 circuit-seed runs (453 on a second set of 151 unseen circuits, 549 on 183 circuits of the first set).

### Verify mode

```python
from parline_qiskit import optimize_verified
out, report = optimize_verified(qc, relative_phase=True, resynth=True,
                                relphase_chain=True, phase_poly=True)
print(report.totals())   # applied, exact, truth_table, pairwise, unverified, phase_mismatch, declined
```

For every rewrite the pass takes the window (the replaced gates and the gates on a dependency path between them), computes its
unitary before and after on only the qubits it touches, and requires equality up to one global phase at tolerance 1e-9.
Windows of more than 12 qubits that hold only permutation, diagonal and `rccx` gates are checked by their full truth table.
A few windows have no such method; for those the pass checks that a cancelled pair multiplies to the identity and commutes with the gates between them.
Step A is Qiskit's own cancellation pass, which does not say which gates it paired, so the checker searches for a pairing that it can prove.
If it cannot prove a cancellation, verify mode keeps those gates in the circuit and counts them as `declined`, so the circuit that comes out of verify mode
is always fully proved. On the 186 held-out and the 41 development circuits nothing was declined and nothing was unverified (numbers below).
The mode costs up to about ten times the pass time. It is meant for tests and audits, not for production compiles.

### Measured results

All numbers are `cz` counts, basis `cz, rz, sx, x`, optimization level 3, Qiskit 2.6.3, and each circuit goes through the same
`transpile` call with and without the init method. Heavy-hex is a 27-qubit map; the value used is the minimum over seeds 0, 1, 2.

**Held-out set: 186 distinct circuits that were not used to build or tune the pass.** They come from Qiskit's circuit library and standard
constructions (adders, multipliers, comparators, weighted sums, rotation functions, Grover operators, multi-controlled X in several
synthesis modes, AND/OR, lookup tables, incrementers, random Clifford plus Toffoli circuits, compute/uncompute patterns, and
families with no Toffoli structure). Gate-level circuits were produced once by Qiskit's own synthesis, and that fixed circuit
is the input to both sides.

| target | stock total | `parline_c2pp` saving | better / equal / worse | `parline_guard` saving | better / equal / worse |
|---|---|---|---|---|---|
| all-to-all (seed 0) | 62752 | 3627 (5.8%) | 75 / 111 / 0 | 3627 (5.8%) | 75 / 111 / 0 |
| heavy-hex (min of 3 seeds; 183 circuits fit the map) | 118962 | 3668 (3.1%) | 55 / 104 / 24 | 4085 (3.4%) | 55 / 128 / 0 |

Verify mode on these 186 circuits: 3567 rewrites, 3562 exact window checks, 3 by truth table, 2 pairwise, 0 unverified, 0 declined, 0 phase mismatches.

The gain is not uniform. It is large on circuits built from Toffolis and multi-controlled X (about 14 to 25% of `cz` on
several families) and zero on others. Families with no gain at all in the held-out set: modular adders, Draper/QFT adders,
quantum volume, QFT, inner product, permutation gates and unitary permutations, and exact reciprocal.

**Development suite: 41 circuits from public benchmark sets. The pass was tuned on these circuits, so these numbers are optimistic and are not
a prediction for new circuits.**

| target | stock total | `parline_c2pp` total | better / equal / worse | `parline_guard` total | better / equal / worse |
|---|---|---|---|---|---|
| all-to-all (seeds 0 to 4 for `parline_c2pp`; seed 0 for the guard) | 14120 | 10030 (-29%) | 33 / 8 / 0 | 10030 | 33 / 8 / 0 |
| heavy-hex (min of 3 seeds) | 33017 | 27251 (-17.5%) | 31 / 8 / 2 | 27233 | 31 / 10 / 0 |
| line (min of 3 seeds) | 39944 | 33226 (-16.8%) | 33 / 8 / 0 | 33226 | 33 / 8 / 0 |

Verify mode on these 41 circuits: 5299 rewrites, 5275 exact window checks, 6 by truth table, 18 pairwise, 0 unverified, 0 declined.

**Why the unguarded method can lose on a routed target.** Of the held-out heavy-hex circuits that are worse at some seed (35 names, 24 at the minimum over seeds), 14 depend on step A.
Step A alone is not the cause. For 6 of the 14 the loss is systematic and comes from step A and step E (phase polynomial) together:
cancelling `h` pairs lets E find larger regions that it accepts on an all-to-all test compile and that cost more after routing (E alone and A alone both equal stock on those circuits).
Another 6 are seed noise (the cz distributions over 30 seeds overlap) and 2 are better with A.
Skipping E on routed targets (`routed_pp="skip"`) or testing it on the real map (`routed_pp="local"`) removes the loss on those circuits, but `"skip"` lowers the
saving (development suite 17.5% to 16.8%, held-out 3.1% to 1.6%) and `"local"` lowers it on the development suite (to 16.0%) while raising it slightly on the held-out set (3.3%), so neither is the default.
`parline_guard` is the supported answer on routed targets.

### Limits

- Verification is floating-point equality at 1e-9. It is not symbolic. It trusts Qiskit's own gate matrices and Qiskit's
  `CommutativeInverseCancellation`: only the result of that pass is checked, not its reasoning. It does not check that a
  rewrite was a good choice, only that it is correct.
- Verify mode declines, and does not apply, a step-A cancellation that it cannot prove. None was declined on the circuits above, so the cost of declining
  is not measured; the code path is covered by tests only.
- Compile time. The pass itself took a median of 0.15 s and at most about 5 s on the held-out circuits. Through `transpile`, the whole
  call took a median of about 38 times the stock time on all-to-all, because stock level 3 is fast on small circuits. `parline_guard` adds
  two nested compilations (a median of about 13 times stock on heavy-hex). Verify mode adds more.
- On a routed target the unguarded `parline_c2pp` can be worse than stock on single circuits (24 of 183 held-out circuits at
  the minimum over three seeds; see above for the mechanism in the step A cases). Use `parline_guard`, or compare the two results yourself.
- Depth is not part of any guarantee. In a few cases `cz` count fell while `cz` depth rose.
- No gain on circuits without Toffoli structure or phase-polynomial regions, and none on gates that Qiskit synthesises as one
  library object before the pass sees it (for example `ModularAdderGate` kept as a gate).
- Tested with Qiskit 2.6.3 only.

### Credit

- The relative-phase Toffoli identity is textbook (Maslov, arXiv:1508.03273).
- Phase-polynomial synthesis is Qiskit's own GraySynth.
- Inverse cancellation is Qiskit's own `CommutativeInverseCancellation`, run earlier than Qiskit runs it.
- The tables in `data/` come from small circuits found by a search over unitaries and checked at load time.

## Pauli-rotation step (`parline_pauli`, since 0.3)

```python
from qiskit import transpile
out = transpile(circuit, backend, optimization_level=3, init_method="parline_pauli", seed_transpiler=0)
```

`parline_pauli` does what `parline_c2pp` does and then looks at regions made of Clifford gates and rotations (rz, rx, ry, p, t, rzz, cp and
similar). In such a region every rotation is a rotation about a Pauli string. The step

- merges rotations about the same Pauli string when everything between them commutes with it,
- re-synthesises the remaining rotations as a Pauli network, once with Qiskit's Rustiq synthesis and once with a greedy synthesiser of its
  own (`parline_qiskit/greedy.py`),
- does the same after Qiskit's expansion of three-qubit gates, so that Toffoli gates take part as Clifford+T.

Each candidate, the plain `parline_c2pp` rewrite and the unchanged input are compiled with the rest of the pipeline for the target, level
and seed of the call. The one with the fewest two-qubit gates is handed on; a candidate replaces an earlier one only if it is strictly
cheaper.

- **Guarantee.** The same as for `parline_guard`, under the same condition: with `seed_transpiler` set, the result for that call has at
  most as many two-qubit gates as stock and as `parline_c2pp`. Without a seed it is not strict.
- **Exactness.** Merged-rotation candidates keep the global phase. Re-synthesised candidates keep it when each region has at most 16
  qubits; above that the result is equal up to a global phase only.
- **Cost.** It is slower to compile than 0.2.1: every candidate costs one more compilation, so expect several times the compile time of
  `parline_guard`. Limits on circuit size and on the work handed to the nested compilations are deterministic; above them a candidate is
  skipped and the result falls back to a cheaper method's output, never to something worse than the input.
- **Status.** New in this release and off unless asked for. The other init methods are unchanged.

### Measured results for `parline_pauli`

149 circuits that were generated and frozen before the greedy synthesiser was written and compiled once after its options were fixed
(8 families: reversible arithmetic, QFT arithmetic and phase estimation, UCC chemistry, Hamiltonian simulation, Clifford+T with rotations,
state preparation, walks and Grover, QAOA). Qiskit 2.6.3, level 3, basis `cz, rz, sx, x`, `seed_transpiler` set, two-qubit gates counted.
Version 0.3.0 as released.

| all-to-all, 149 circuits | stock | `parline_c2pp` | `parline_pauli` | tket, best of 6 |
|---|---|---|---|---|
| two-qubit gates | 31,838 | 29,629 | 23,246 | 22,290 |
| below stock | | 6.9% | 27.0% | 30.0% |
| better / equal / worse than stock | | 44 / 104 / 1 | 108 / 41 / 0 | |

| heavy-hex, 149 circuits, 3 seeds | stock | `parline_c2pp` | `parline_pauli` |
|---|---|---|---|
| two-qubit gates, sum over seeds | 168,003 | 163,252 | 144,274 |
| below stock | | 2.8% | 14.1% |
| better / equal / worse than stock (447 runs) | | 99 / 297 / 51 | 292 / 155 / 0 |

- "tket, best of 6" is the smallest result of six pytket pipelines (among them `FullPeepholeOptimise`, `CliffordSimp`, `GreedyPauliSimp`
  and `PauliSquash`), each followed by the same Qiskit level 3 compile. It is a reference, not part of this package. Against it
  `parline_pauli` is better on 46 circuits, equal on 43 and worse on 60. It is ahead in total on five of the eight families and clearly
  behind on QFT arithmetic and phase estimation (5,410 against 4,108) and on UCC (1,248 against 1,120). tket was not run on heavy-hex.
- Every output was checked against its input (exact unitary where the size allows, random states otherwise); none failed. Two
  all-to-all outputs are equal up to a global phase only.
- Compile time on these circuits, same process: the whole step took 110 s for the 149 all-to-all circuits. Stock level 3 is fast on small
  circuits, so the ratio to stock is large (tens of times); see Cost above.
- The options of the step were chosen on other circuits (337 tuning circuits), not on these.

## Synthesis plugins (since 0.1)

- `mcx.parline`: X with 4 or 5 controls, when the gate has no spare qubit.
- `ModularAdder.parline`: modular adders on 1, 2 and 4 bits (3 bits on request).

The plugins never make a circuit wider than the gate. When they do not apply they return `None`, and Qiskit runs the next method in your list.

### Usage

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

### When it helps and when it does not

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

### What it does not do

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

### How the circuits were checked, and where they come from

The circuits come from the Parline dictionary, logical form, best circuit with 0 helpers:
`https://parline.kmgn.ai/dictionary/<id>/logical/best-<helpers>`. Snapshot date: see `snapshot_date` in
`src/parline_qiskit/data/snapshot.json` (2026-12-09 for 0.1.0).

Per circuit the snapshot records the dictionary entry id, form, helper count, cz count, the gate list, and the SHA-256 of the OpenQASM text as the site
serves it. That hash is the one on the circuit's page and in the site's manifest. It lets you check that the file in the package is the file the site listed.

The snapshot is built by a script in the Parline project (not in this repository). That script checks every circuit against Qiskit's own gate:
operator equality including global phase, and once more as a 1-controlled gate. It refuses to write if one fails. A global phase is stored with each
circuit so that the returned circuit equals Qiskit's gate exactly and stays correct when controlled. The tests repeat these checks and recompute the hashes.

All checks are numerical (exact simulation to about 1e-13). They are not proofs.

### Versioning

New circuits arrive with new package releases. Nothing is fetched at run time. Pin the package version to pin the circuits.

## Limits and status

- Version 0.3.0. Alpha. Tested with Qiskit 2.6.3 and Python 3.12 only. 658 tests (6 of them need the Parline project and are skipped here).
  The full suite takes about four minutes.
- The rewrite stage is checked numerically (1e-9) per rewrite in verify mode. The dictionary circuits are checked numerically (about 1e-13).
  Neither is a symbolic proof, and no circuit is proved optimal.
- The 3-bit adder is approximate (deviation about 1e-8) and off by default.
- Only two-qubit gate counts were measured. No noise model, no hardware.
- The numbers for the rewrite stage come from two circuit sets described above. Check your own circuits.

## Licence and author

Apache License 2.0, for the code and for the circuit data. See `LICENSE`.

Author: Artem Larionov. The circuits come from Parline (https://parline.kmgn.ai); questions to parline@kmgn.ai.
