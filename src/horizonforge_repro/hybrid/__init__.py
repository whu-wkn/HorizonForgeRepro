"""
Hybrid rendering module for CounterPhys

This module provides mesh-to-gaussian conversion and hybrid rendering capabilities.
"""

from .mesh_to_gaussian import MeshToGaussianConverter
from .gaussian_renderer import GaussianRenderer

__all__ = ['MeshToGaussianConverter', 'GaussianRenderer']
