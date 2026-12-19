"""assay-lab: spot-check certificates for sparse attention (toy simulation)."""
from .core import (THETAS, Stream, make_stream, calibrate_theta, topk_curve,
                   run_stream, run_adversarial, run_tenants, CERTS)

__all__ = ["THETAS", "Stream", "make_stream", "calibrate_theta", "topk_curve",
           "run_stream", "run_adversarial", "run_tenants", "CERTS"]
__version__ = "0.1.0"
