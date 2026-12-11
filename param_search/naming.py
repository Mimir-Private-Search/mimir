"""
naming.py

Shared folder-naming logic for the parameter-search pipeline.

Deliberately dependency-free: this module is imported both by
run_pipeline.py (which runs under the project venv, and needs
pandas/matplotlib/openpyxl) and by find_precise_q.py
(which run under `sage -python`, and need sage/lattice_estimator).
Neither interpreter has the other's dependencies, so anything shared
between them must import nothing at all.
"""


def config_dir_name(l: int, rho: int, c) -> str:
    c_str = "None" if c is None else str(c)
    return f"l={l}_rho={rho}_c={c_str}"