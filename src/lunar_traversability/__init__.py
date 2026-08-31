"""Lunar-Traversability — reliability-aware lunar traversability from cross-resolution orbital data.

Modules:
    data         PRADAN access, PDS4/XML parsing, TMC<->OHRC pairing & alignment
    geo          great-circle distance, coordinate/pixel transforms
    superres     super-resolution baselines + uncertainty (PyTorch)
    reliability  conformal hazard-reliability kernel (the novel contribution)
    hazard       hazard mapping; measured-vs-hallucinated maps
    navigation   risk-aware A* path planning
    metrics      SR fidelity, hallucination, hazard detection, path metrics
    viz          figures
"""

__version__ = "0.0.1"
