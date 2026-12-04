"""Fixture for dotted threshold bubbles of unequal masses, p^2 = (m_a + m_b)^2.

Writes crates/iregi-rust/tests/fixtures/onia-unequal-threshold-bubbles.json:
scalar integrals (rank 0) of the bubble at threshold with raised powers, and
of a triangle containing it with each line doubled, from original IREGI's
quad scalar API with powers (ONIA_QUAD, as run.py), in IREGI's native
convention, mu = 3. Two bound states of unequal constituents (a B_c pair)
put heavy-quark pairs of unequal masses at this threshold. The thresholds
are exact in binary64: masses^2 9 and 1 with p = (4, 0, 0, 0), and 4 and 25
(lighter line first) with p = (25, 0, 0, 24).
"""
import json
import os
import pathlib
import subprocess

ROOT = pathlib.Path(__file__).resolve().parents[2]
QUAD = pathlib.Path(
    os.environ.get("ONIA_QUAD", ROOT / "target/quad-iregi-source-audit/build-v6-001/iregi-reference-quad")
)
CONFIGS = [
    {"shifts": [[0, 0, 0, 0], [4, 0, 0, 0], [3, 1, -1, 2]], "masses_squared": [9, 1, 1]},
    {"shifts": [[0, 0, 0, 0], [25, 0, 0, 24], [3, 1, -1, 2]], "masses_squared": [4, 25, 1]},
]
CASES = [[2, 1], [1, 2], [3, 1], [1, 3], [2, 2], [4, 1], [2, 1, 1], [1, 2, 1], [1, 1, 2]]


def main():
    text = ""
    for c, config in enumerate(CONFIGS):
        for k, powers in enumerate(CASES):
            n = len(powers)
            text += f"EVAL g{c}c{k} scalar 0 {n} 0 0 3 1 1e-12\n"
            for i in range(n):
                shift = " ".join(repr(float(x)) for x in config["shifts"][i])
                text += f"{shift} {float(config['masses_squared'][i])!r} 0.0 {powers[i]}\n"
    run = subprocess.run([str(QUAD)], input=text + "QUIT\n", capture_output=True, text=True, timeout=600, check=True)
    results = {json.loads(l[7:])["id"]: json.loads(l[7:]) for l in run.stdout.splitlines() if l.startswith("RESULT ")}
    configs = []
    for c, config in enumerate(CONFIGS):
        cases = []
        for k, powers in enumerate(CASES):
            r = results[f"g{c}c{k}"]
            assert r["stable"], f"quad IREGI reports configuration {c} case {k} unstable"
            cases.append({"powers": powers, "reference": [[a.strip(), b.strip()] for a, b in r["moments"][0]]})
        configs.append({**config, "cases": cases})
    out = ROOT / "crates/iregi-rust/tests/fixtures/onia-unequal-threshold-bubbles.json"
    out.write_text(json.dumps({"mu": 3, "configs": configs}, indent=1) + "\n")
    print(f"wrote {out} ({sum(len(c['cases']) for c in configs)} cases)")


if __name__ == "__main__":
    main()
