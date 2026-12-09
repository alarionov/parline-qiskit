# Results for the synthesis plugins: stock Qiskit against `parline-qiskit` 0.1.0

This file covers the synthesis plugins only and is unchanged since 0.1.0. Results for the rewrite stage added in 0.2.0 are in `README.md`.

Qiskit 2.6.3, Python 3.12.3, numpy 2.5.5. The run took about 3.5 minutes on 8 workers.

Setup. Basis `rz, sx, x, cz`. `transpile(..., optimization_level=3, seed_transpiler=s)` for s = 0..9 (10 seeds); the best seed is the one
with the fewest cz. Topologies: all-to-all, and `CouplingMap.from_heavy_hex(3)`, which has 19 qubits.
"stock" is no `hls_config`. "plugin" is `HLSConfig(mcx=["parline", "default"], ModularAdder=["parline", "default"])`, the v0.1
defaults. The extra adder3 row passes `allow_approximate=True`.

Benchmarks (fixed before the first run of the prototype, not tuned): `mcx{k}_s{s}` is one MCX with k controls and s idle spare qubits;
`grover{n}_s{s}` is Grover on n search qubits, 2 iterations, with one `mcx` of n-1 controls in the oracle and one in the diffusion;
`adder{n}` is one `ModularAdderGate(n)`; `incr8_s0` and `incr6_s2` are incrementers built as a cascade of MCX gates with no spare and with 2 spare
qubits; `randmcx_s{s}` is 8 data qubits, an H layer, then 8 random MCX gates with 3 or 4 controls (numpy seed 7).

"verified equal": the best-seed output of both configurations equals the ideal circuit on the data qubits up to global phase
(all-to-all by full unitary through the final layout, heavy-hex by two random input states), worst deviation below 1e-6.
All 22 rows are at most 10 qubits, so all were checked. The approximate adder3 row deviates by about 1e-8.

## Table (cz after transpile)

| benchmark | all-to-all stock cz | plugin cz | change | heavy-hex stock cz | plugin cz | change | verified equal |
|---|---|---|---|---|---|---|---|
| mcx3_s0 | 14 | 14 | +0 | 16 | 16 | +0 | yes |
| mcx3_s1 | 12 | 12 | +0 | 15 | 15 | +0 | yes |
| mcx3_s2 | 12 | 12 | +0 | 15 | 15 | +0 | yes |
| mcx4_s0 | 36 | 26 | -10 (-28%) | 49 | 43 | -6 (-12%) | yes |
| mcx4_s1 | 18 | 18 | +0 | 25 | 25 | +0 | yes |
| mcx4_s2 | 18 | 18 | +0 | 25 | 25 | +0 | yes |
| mcx5_s0 | 80 | 55 | -25 (-31%) | 132 | 118 | -14 (-11%) | yes |
| mcx5_s1 | 24 | 24 | +0 | 38 | 38 | +0 | yes |
| mcx5_s2 | 24 | 24 | +0 | 38 | 38 | +0 | yes |
| grover4_s0 | 56 | 56 | +0 | 73 | 73 | +0 | yes |
| grover4_s1 | 45 | 45 | +0 | 60 | 60 | +0 | yes |
| grover5_s0 | 144 | 104 | -40 (-28%) | 249 | 189 | -60 (-24%) | yes |
| grover5_s1 | 69 | 69 | +0 | 106 | 106 | +0 | yes |
| adder1 | 1 | 1 | +0 | 1 | 1 | +0 | yes |
| adder2 | 10 | 6 | -4 (-40%) | 13 | 7 | -6 (-46%) | yes |
| adder3 | 21 | 21 | +0 | 33 | 33 | +0 | yes |
| adder3 with allow_approximate=True | 21 | 15 | -6 (-29%) | 33 | 28 | -5 (-15%) | yes |
| adder4 | 40 | 26 | -14 (-35%) | 70 | 46 | -24 (-34%) | yes |
| incr8_s0 | 289 | 289 | +0 | 593 | 593 | +0 | yes |
| incr6_s2 | 47 | 47 | +0 | 92 | 92 | +0 | yes |
| randmcx_s0 | 134 | 134 | +0 | 257 | 257 | +0 | yes |
| randmcx_s2 | 118 | 118 | +0 | 247 | 247 | +0 | yes |

## Reading

- The plugin helps where the gate has no spare qubit: mcx4 and mcx5 without ancillas, Grover on 5 qubits with no spare, and the adders on 2 and 4 bits.
- In every other row the plugin declines and the result equals stock. This includes adder3 without the option, the incrementer cascades and the random MCX
  sequences. In those circuits the MCX gates have idle or busy qubits next to them, which Qiskit reports as clean or dirty ancillas, so v0.1 returns None.
- No row is worse than stock in this run. The prototype was worse on the incrementer cascades and random MCX sequences (up to +26%) because it also
  substituted circuits where ancillas existed. v0.1 does not.
- Heavy-hex numbers vary with the seed; the best of 10 seeds is shown.
- This counts cz only. Depth was recorded too and is not always lower. There is no noise model and no hardware run.
- mcx5 (55 cz) and adder4 (26 cz) end with data qubits on other wires. The plugin appends swaps so the gate is an exact drop-in. At optimization level 2 and
  above `ElidePermutations` removes them, and the table counts that case. At level 0 or 1 each swap stays and costs 3 cz.
- Circuits with an MCX whose neighbouring gates could cancel against stock's construction can still get worse than stock; none of the 22 rows shows this,
  but the benchmark set is small. Turn the plugin off per gate type with the configuration shown in the README.

## Reproduce

The benchmark script is not in this repository yet. The setup above is complete enough to repeat any row: build the circuit, transpile it with and
without the `HLSConfig` shown, and count cz.
