"""High-level-synthesis plugins: ``mcx.parline`` and ``ModularAdder.parline``.

Both return None when they do not apply, so the next configured method (usually ``default``) runs.
"""
from __future__ import annotations

from qiskit.circuit.library import MCXGate, ModularAdderGate
from qiskit.transpiler.passes.synthesis.plugin import HighLevelSynthesisPlugin

from .circuits import build_circuit, snapshot_circuit


class ParlineMCX(HighLevelSynthesisPlugin):
    """X with 4 or 5 controls, without helper qubits.

    Substitutes a dictionary circuit only when the options report no clean and no dirty ancilla qubits
    and the gate is a plain all-ones-controlled MCX. Otherwise returns None (Qiskit's default is as good
    or better when it can use ancillas). The returned circuit is never wider than the gate.
    3 controls: the dictionary's best circuit needs a helper, so the plugin always declines.
    """

    def run(self, high_level_object, coupling_map=None, target=None, qubits=None, **options):
        g = high_level_object
        if not isinstance(g, MCXGate) or g.name != "mcx":
            return None
        k = g.num_ctrl_qubits
        if k not in (4, 5) or g.ctrl_state != (1 << k) - 1:
            return None
        if options.get("num_clean_ancillas") != 0 or options.get("num_dirty_ancillas") != 0:
            return None
        c = snapshot_circuit(f"mcx-{k}", 0)
        return None if c is None else build_circuit(c)


class ParlineModularAdder(HighLevelSynthesisPlugin):
    """|a>|b> -> |a>|a+b mod 2^n> for n = 1, 2, 4 (and 3 with ``allow_approximate=True``).

    The 3-bit circuit is a numerical fit that differs from the exact gate by about 1e-8, so it is used
    only on request:  ``HLSConfig(ModularAdder=[("parline", {"allow_approximate": True}), "default"])``.
    Larger sizes return None.
    """

    def run(self, high_level_object, coupling_map=None, target=None, qubits=None, **options):
        g = high_level_object
        if not isinstance(g, ModularAdderGate):
            return None
        n = g.num_state_qubits
        c = snapshot_circuit(f"adder-{n}", 0)
        if c is None:
            return None
        if c.get("approximate") and options.get("allow_approximate") is not True:
            return None
        return build_circuit(c)
