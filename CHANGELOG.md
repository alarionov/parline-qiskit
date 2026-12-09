# Changelog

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
