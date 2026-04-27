"""Wrapper for the SMM (Skew Mixture Model) package.

The original UniCAD code uses `from smm import SMM`, which relies on the
`smm` pip package. This wrapper provides a clean import path and patches
numpy 2.0+ incompatibility (np.infty -> np.inf).
"""

import numpy as np

# smm 0.1.5 uses np.infty which was removed in NumPy 2.0.
# Patch it before importing so the module doesn't crash at runtime.
if not hasattr(np, "infty"):
    np.infty = np.inf

from smm import SMM

__all__ = ["SMM"]
