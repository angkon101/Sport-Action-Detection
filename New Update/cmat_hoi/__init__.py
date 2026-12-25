"""CMAT-HOI: Cross-Modal Attention Transformer for Human-Object Interaction
sports action recognition (reproducible re-implementation, v2).

Sub-packages
------------
features    Frame sampling, FP32 detection, raw-detection caching, feature derivation.
data        Class taxonomy, leakage-free group splits, feature dataset + normalisation.
models      CMAT-HOI and baseline models (HOI-BiLSTM, temporal mean-pool MLP).
training    Losses, feature-space augmentation, training engine.
evaluation  Metrics, bootstrap confidence intervals, modality masking, XAI.
viz         Publication figures.
"""

__version__ = "2.0.0"

STREAMS = ("visual", "pose", "object", "hoi")
STREAM_DIMS = {"visual": 2048, "pose": 85, "object": 7, "hoi": 16}
NUM_FRAMES = 16
