"""Deterministic English clinical engine for MedThread.

Design rule: dates, medication state and conflict detection are computed by
code, never by a language model. The model only narrates results.
"""

from .engine import analyze

__all__ = ["analyze"]
