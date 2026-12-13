"""Model-native RGB localization for the H2 robot harness."""

from .geometry import Camera, Triangulation, triangulate
from .h2 import bind_h2

__all__ = ["Camera", "Triangulation", "bind_h2", "triangulate"]
