"""cernscope: a signal reader and an oscilloscope-style signal viewer for photon pairs in the CERN open data."""
from .reader import Signal, load_bundled, read_tables, BUNDLED
__version__ = "0.1.0"
__all__ = ["Signal", "load_bundled", "read_tables", "BUNDLED"]
