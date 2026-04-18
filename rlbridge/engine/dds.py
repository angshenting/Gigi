"""Module-level DDSolver singleton, shared across reward computation and search."""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'src'))

_solver = None


def get_solver():
    """Get or create the module-level DDSolver singleton (dds_mode=1)."""
    global _solver
    if _solver is None:
        from ddsolver.ddsolver import DDSolver
        _solver = DDSolver(dds_mode=1, verbose=False)
    return _solver
