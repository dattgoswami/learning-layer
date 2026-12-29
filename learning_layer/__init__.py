"""learning-layer: the improvement loop as a product.

Episode capture -> replay -> skill distillation -> eval-gated promotion,
for coding agents that are deployed and stateless today.

Every promotion decision is recorded as a signed, hash-chained receipt over
RFC 8785 canonical JSON, so a run can be verified and re-executed by anyone.

Zero runtime dependencies: everything below is Python standard library.
"""

__version__ = "0.1.0"

# Identifies the harness that produced a receipt. Bump on any change to the
# gate rule or receipt schema, because receipts cite it.
HARNESS = f"learning-layer/{__version__}"
