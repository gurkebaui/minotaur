"""Minotaur-3B Produktions-Paket für Modell A (External Allowed) & Modell B (100% From Scratch)."""

from minotaur_models.configs import (
    BaseMinotaurConfig,
    HardwareProfile,
    ModelAConfig,
    ModelBConfig,
    Run2Config,
)
from minotaur_models.model_a import MinotaurModelA
from minotaur_models.model_b import MinotaurModelB
from minotaur_models.run2 import MinotaurRun2
from minotaur_models.optim import (
    LOMOFusedHookController,
    ModelEMA,
    Muon8BitOptimizer,
    WSDScheduler,
    build_optimizer,
)

__all__ = [
    "BaseMinotaurConfig",
    "HardwareProfile",
    "ModelAConfig",
    "ModelBConfig",
    "Run2Config",
    "MinotaurModelA",
    "MinotaurModelB",
    "MinotaurRun2",
    "Muon8BitOptimizer",
    "LOMOFusedHookController",
    "WSDScheduler",
    "ModelEMA",
    "build_optimizer",
]
