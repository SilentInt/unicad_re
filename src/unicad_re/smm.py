"""Wrapper for the SMM (Skew Mixture Model) package.

The original UniCAD code uses `from smm import SMM`, which relies on the
`smm` pip package. This wrapper provides a clean import path.
"""

from smm import SMM

__all__ = ["SMM"]
