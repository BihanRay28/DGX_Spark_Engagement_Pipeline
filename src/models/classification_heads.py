"""Four independent DAiSEE classification heads.

The crop architecture ends with one attention-pooled clip representation and
four independent prediction tasks.  This module deliberately contains only
the final task heads; it does not contain a loss function, labels, a CNN, or
any temporal pooling.  Keeping this boundary narrow prevents the most common
mistake in multi-task code: silently mixing the task axis with the class axis.

The fixed output contract is::

    clip features [B, D] -> logits [B, 4, 4]

Dimension 1 follows ``TARGET_ORDER`` exactly:
``(Engagement, Boredom, Confusion, Frustration)``.  Dimension 2 contains the
four DAiSEE levels ``0, 1, 2, 3``.  The future training engine can therefore
calculate the initial objective without guessing any ordering::

    F.cross_entropy(output.logits.reshape(-1, 4), targets.reshape(-1))

where ``targets`` is the loader's ``torch.int64 [B, 4]`` tensor in the same
task order.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final

import torch
from torch import Tensor, nn

from src.data.daisee_dataset import TARGET_ORDER
from .temporal_attention import TemporalAttentionOutput


_SUPPORTED_CLIP_DTYPES: Final[tuple[torch.dtype, ...]] = (
    torch.float32,
    torch.float16,
    torch.bfloat16,
)
NUM_DAISEE_TASKS: Final[int] = len(TARGET_ORDER)
NUM_DAISEE_LEVELS: Final[int] = 4


@dataclass(frozen=True)
class ClassificationHeadsOutput:
    """Ordered four-task logits produced from one clip representation.

    Attributes:
        logits: Raw, unnormalized class scores of shape ``[B, 4, 4]``.  The
            axes are ``[batch, task, class]``; do not apply softmax before
            cross-entropy loss.
        task_order: Immutable names aligned with ``logits[:, task_index, :]``.
    """

    logits: Tensor
    task_order: tuple[str, ...]

    def logits_for(self, task_name: str) -> Tensor:
        """Return the ``[B, 4]`` logits for one named DAiSEE task.

        This helper is mainly for readable evaluator code.  Training should
        normally keep the full ordered tensor so all four losses are computed
        consistently.
        """
        if not isinstance(task_name, str):
            raise TypeError(
                "task_name must be a string from "
                f"{self.task_order}, received {type(task_name).__name__}."
            )
        try:
            task_index = self.task_order.index(task_name)
        except ValueError as error:
            raise ValueError(
                f"Unknown DAiSEE task {task_name!r}; expected one of {self.task_order}."
            ) from error
        return self.logits[:, task_index, :]


class FourTaskClassificationHeads(nn.Module):
    """Map a shared clip representation to four independent DAiSEE heads.

    ``input_dim`` is deliberately explicit because the two model families use
    different clip widths:

    - baseline ``b1``: DenseNet temporal pool output, ``input_dim=1024``;
    - crop ``a1/a2/a3``: BiLSTM temporal pool output, ``input_dim=256``.

    Each task owns its own ``nn.Linear`` layer.  There is no shared final
    classifier and no hidden label conversion in this module.
    """

    DEFAULT_INPUT_DIM: Final[int] = 256

    def __init__(
        self,
        *,
        input_dim: int = DEFAULT_INPUT_DIM,
        num_classes: int = NUM_DAISEE_LEVELS,
    ) -> None:
        """Create the four fixed DAiSEE prediction heads.

        Args:
            input_dim: Width of the incoming attention-pooled clip vector.
            num_classes: Must remain four for DAiSEE intensity levels 0--3.
        """
        super().__init__()
        self.input_dim = self._require_positive_int("input_dim", input_dim)
        if not isinstance(num_classes, int) or isinstance(num_classes, bool):
            raise TypeError(f"num_classes must be the integer 4, got {num_classes!r}.")
        if num_classes != NUM_DAISEE_LEVELS:
            raise ValueError(
                "DAiSEEClassificationHeads uses exactly four classes per task "
                f"for levels 0--3, received num_classes={num_classes}."
            )
        self.num_classes = num_classes
        self.task_order = tuple(TARGET_ORDER)

        # ModuleDict registration makes all four heads visible to optimizers,
        # checkpoints, and state_dict while explicit task_order below prevents
        # reliance on insertion order at any public boundary.
        self.heads = nn.ModuleDict(
            {
                task_name: nn.Linear(self.input_dim, self.num_classes)
                for task_name in self.task_order
            }
        )

    @staticmethod
    def _require_positive_int(name: str, value: int) -> int:
        if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
            raise ValueError(f"{name} must be a positive integer, got {value!r}.")
        return value

    @property
    def output_shape_per_clip(self) -> tuple[int, int]:
        """Return the non-batch logits shape ``(num_tasks, num_classes)``."""
        return NUM_DAISEE_TASKS, self.num_classes

    def _resolve_clip_features(
        self, clip_features: Tensor | TemporalAttentionOutput
    ) -> Tensor:
        """Accept a raw clip vector or the typed temporal-pooling result."""
        if isinstance(clip_features, TemporalAttentionOutput):
            clip_features = clip_features.clip_features
        if not isinstance(clip_features, Tensor):
            raise TypeError(
                "FourTaskClassificationHeads expects either a torch.Tensor "
                f"[B, {self.input_dim}] or TemporalAttentionOutput, received "
                f"{type(clip_features).__name__}."
            )
        if clip_features.ndim != 2:
            raise ValueError(
                "FourTaskClassificationHeads expects attention-pooled clip "
                f"features with shape [B, {self.input_dim}], received "
                f"{tuple(clip_features.shape)}."
            )
        if clip_features.shape[0] <= 0:
            raise ValueError("FourTaskClassificationHeads received an empty clip batch.")
        if clip_features.shape[1] != self.input_dim:
            raise ValueError(
                "FourTaskClassificationHeads received clip feature width "
                f"{clip_features.shape[1]}, expected {self.input_dim}."
            )
        if clip_features.dtype not in _SUPPORTED_CLIP_DTYPES:
            allowed = ", ".join(str(dtype) for dtype in _SUPPORTED_CLIP_DTYPES)
            raise TypeError(
                "FourTaskClassificationHeads expects AMP-compatible floating "
                f"clip features ({allowed}), received {clip_features.dtype}."
            )
        expected_device = self.heads[self.task_order[0]].weight.device
        if clip_features.device != expected_device:
            raise RuntimeError(
                "FourTaskClassificationHeads device mismatch: clip features are "
                f"on {clip_features.device}, but the heads are on {expected_device}."
            )
        return clip_features

    def forward(
        self, clip_features: Tensor | TemporalAttentionOutput
    ) -> ClassificationHeadsOutput:
        """Return raw logits in fixed ``[B, task, class]`` order.

        An upstream autocast context may provide FP16/BF16 clip features.  The
        deliberate cast below happens only at the linear-layer boundary, which
        prevents a direct non-autocast call from producing a low-level mixed
        dtype error while still rejecting raw uint8 and float64 values.
        """
        resolved_features = self._resolve_clip_features(clip_features)
        parameter_dtype = self.heads[self.task_order[0]].weight.dtype
        head_input = resolved_features.to(dtype=parameter_dtype)
        ordered_logits = [self.heads[task_name](head_input) for task_name in self.task_order]
        return ClassificationHeadsOutput(
            logits=torch.stack(ordered_logits, dim=1),
            task_order=self.task_order,
        )

    def extra_repr(self) -> str:
        return (
            f"input_dim={self.input_dim}, num_tasks={NUM_DAISEE_TASKS}, "
            f"num_classes={self.num_classes}"
        )


__all__ = [
    "ClassificationHeadsOutput",
    "FourTaskClassificationHeads",
    "NUM_DAISEE_LEVELS",
    "NUM_DAISEE_TASKS",
]
