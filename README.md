# shadowframe

Reference code and paper for *Two-Time Shadows over Finite Fields: the Frame Syndrome
Problem and Isometry-Masked Zero-Knowledge Proofs*.

Preprint (all versions): https://doi.org/10.5281/zenodo.25401659

    python3 -m venv .venv && .venv/bin/pip install numpy
    .venv/bin/python experiments/test_protocol.py     # signature: completeness / tamper tests
    .venv/bin/python experiments/e1_structure.py      # Witt fibres, counting, sampler, Casimir
    .venv/bin/python experiments/e2_reduction.py      # MQ -> FSP reduction
    .venv/bin/python -u experiments/e3_regularity.py  # Hilbert functions (several minutes)
    .venv/bin/python experiments/e4_rowfix_attack.py  # row-fixing attack on a toy instance
    .venv/bin/python experiments/e5_estimator.py      # attack estimates and sizes
    cd experiments && ../.venv/bin/python -u e6_specialisation.py   # semi-regularity after guessing
    cd experiments && ../.venv/bin/python -u e7_lagrangian_guess.py # Lagrangian-guess attack (about 8 minutes)
    cd experiments && ../.venv/bin/python e8_shared_isometry_sizes.py   # sizes of the shared-isometry signature
    .venv/bin/python experiments/e9_structured_syndrome.py   # row-wise syndromes are easy
    .venv/bin/python experiments/test_mpcith.py       # shared-isometry signature: tests
    .venv/bin/python experiments/e10_collisions.py    # polynomial-time collisions of the syndrome map
    cd experiments && ../.venv/bin/python e11_rowfix_regularity.py  # semi-regularity after row fixing

`sf/` is the library (pure Python, not constant time, proof of concept only):
`sf/protocol.py` is the five-pass isometry-masked scheme, `sf/mpcith.py` the shared-isometry scheme (version 3 of the paper).
`paper/main.tex` is the paper; fill in `paper/author.tex` before building.
Parameters are illustrative. Do not deploy.
