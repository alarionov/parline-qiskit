# Changelog

## 0.3.0 (10 December 2026)

Added
- Init-stage method `parline_pauli`: `parline_c2pp` followed by a step on Pauli-rotation regions (modules `pauli.py` and `greedy.py`).
  Rotations about the same Pauli string are merged; the rest is re-synthesised as a Pauli network, by Qiskit's Rustiq synthesis and by a
  greedy synthesiser of our own. The input, the `parline_c2pp` rewrite and each candidate are compiled with the rest of the pipeline and the
  strictly cheapest is kept, so with `seed_transpiler` set the result is never worse than stock or `parline_c2pp` for that call.
- Deterministic limits on the work of the nested compilations; a candidate over the limit is skipped.

Notes
- `parline_pauli` is slower to compile than the methods of 0.2.1.
- The other init methods and the synthesis plugins are unchanged.

Measured (Qiskit 2.6.3, level 3, two-qubit gates, 149 circuits not used for tuning)
- All-to-all: 27.0% fewer than stock in total (`parline_c2pp`: 6.9%); 108 better, 41 equal, 0 worse.
- Heavy-hex, 3 seeds: 14.1% fewer in total; 292 better, 155 equal, 0 worse of 447 runs.

## 0.2.1 (10 December 2026)

Fixed
- `parline_guard` treats a `generate_preset_pass_manager` wrapper with a `**kwargs` signature as accepting every argument. Before, such
  a wrapper made the guard drop the target and the seed from its inner compiles, and the result could be worse than stock.
- `parline_guard` declines (returns the input unchanged, `chosen="declined"`) when an essential argument cannot be forwarded to its
  inner compiles. It records the two-qubit counts it compared (`counts`) and the arguments it could not forward (`dropped`).

Documentation
- The guarantee of `parline_guard` is stated with its condition: it is strict when `seed_transpiler` is set, and not strict without a seed.
- Measured on heavy-hex through `transpile()` with a seed: worse than stock on 0 of 1002 circuit-seed runs (453 on a second set of 151
  unseen circuits, 549 on 183 circuits of the first set).

## 0.2.0 (9 December 2026)

Added
- A rewrite stage for the init stage of `transpile`, in the `qiskit.transpiler.init` entry-point group. Methods: `parline`,
  `parline_relphase`, `parline_full`, `parline_c2pp`, `parline_guard`, `parline_max`. Steps: cancel inverse multi-qubit pairs before
  synthesis (Qiskit's own `CommutativeInverseCancellation`, run earlier), table rewrites of Toffoli patterns, relative-phase Toffoli
  pairs and chains, a table of small 3- and 4-qubit blocks, and phase-polynomial regions re-synthesised with Qiskit's GraySynth.
- `parline_guard`: compiles the original and the rewritten circuit and keeps the one with fewer two-qubit gates.
- Verify mode: `optimize_verified(...)` or `verify=True` checks every applied rewrite on its own window.
- Functions `optimize`, `optimize_safe`, `optimize_verified`; class `ParlineToffoliRewrite`.
- Data files `rewrite_table.json` and `block_table.json`.

Measured (Qiskit 2.6.3, level 3, two-qubit gates)
- 186 held-out circuits, all-to-all: 5.8% fewer in total; 75 better, 111 equal, 0 worse.
- 183 held-out circuits on heavy-hex: guarded 3.4% fewer, none worse; unguarded 3.1% fewer with 24 worse.
- 41 development circuits (the pass was tuned on these): 29% fewer on all-to-all.

Changed
- `numpy` is now a declared dependency.
- Python classifiers list 3.12 only, the version that was tested.

## 0.1.0 (9 December 2026)

- Synthesis plugins `mcx.parline` (X with 4 or 5 controls, no spare qubit) and `ModularAdder.parline` (1, 2 and 4 bits; 3 bits on request).
