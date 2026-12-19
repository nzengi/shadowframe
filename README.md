# shadowframe

Reference code and paper for *Two-Time Shadows over Finite Fields: the Frame Syndrome
Problem and Isometry-Masked Zero-Knowledge Proofs*.

Preprint: https://doi.org/10.5281/zenodo.25401660

    python3 -m venv .venv && .venv/bin/pip install numpy
    .venv/bin/python experiments/test_protocol.py     # signature: completeness / tamper tests
    .venv/bin/python experiments/e1_structure.py      # Witt fibres, counting, sampler, Casimir
    .venv/bin/python experiments/e2_reduction.py      # MQ -> FSP reduction
    .venv/bin/python -u experiments/e3_regularity.py  # Hilbert functions (several minutes)
    .venv/bin/python experiments/e4_rowfix_attack.py  # row-fixing attack on a toy instance
    .venv/bin/python experiments/e5_estimator.py      # attack estimates and sizes
    cd experiments && ../.venv/bin/python -u e6_specialisation.py   # semi-regularity after guessing

`sf/` is the library (pure Python, not constant time, proof of concept only).
`paper/main.tex` is the paper; fill in `paper/author.tex` before building.
Parameters are illustrative. Do not deploy.
