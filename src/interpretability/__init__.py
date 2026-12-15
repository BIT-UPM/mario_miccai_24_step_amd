"""Two-level interpretability suite for MARIO Task 1 and Task 2 models.

Level A (Slice & Cross-Visit):
    - Task 1: Bidirectional cross-attention matrices across consecutive OCT visits.
    - Task 2: MIL slice attention weights across 25-slice OCT volumes.

Level B (Spatial):
    - Gradient-weighted attention rollout aggregated over the deepest ViT blocks (18–23),
      with dual predicted/true-class backpropagation on misclassified cases and
      Retina-vs-Background anatomical concentration metrics.
"""

from .anatomical import compute_retina_attention_metrics, segment_oct_retina_band
from .case_selection import select_task1_curated_cases, select_task2_curated_volumes
from .level_a import (
    analyze_task1_level_a,
    analyze_task2_level_a,
    extract_task1_cross_attention,
)
from .rollout import (
    RolloutConfig,
    extract_task1_level_b_rollout,
    extract_task2_level_b_rollout,
)

__all__ = [
    "RolloutConfig",
    "analyze_task1_level_a",
    "analyze_task2_level_a",
    "compute_retina_attention_metrics",
    "extract_task1_cross_attention",
    "extract_task1_level_b_rollout",
    "extract_task2_level_b_rollout",
    "segment_oct_retina_band",
    "select_task1_curated_cases",
    "select_task2_curated_volumes",
]
