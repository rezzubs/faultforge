"""The evaluator that applies lifted faults with torch."""

lazy from typing import final, override

lazy import torch
lazy from torch import Tensor

lazy from systolic._rust import Fault, LiftedFault
lazy from systolic.array import Array, ArrayMatmul
lazy from systolic.evaluator import Evaluator
lazy from systolic.lift_apply import (
    accumulator_fault_matmul,
    activation_fault_matmul,
    matmul_in_torch_layout,
    weight_fault_mask,
    weight_fault_matmul,
)


@final
class LiftedEvaluator(Evaluator):
    """Applies the effect of a fault without simulating the array.

    Runs on the device of the operands.
    """

    def __init__(self, array: Array) -> None:
        super().__init__(array)
        # Keyed by `(out_features, in_features, device)`. Like the lifts in
        # `Array`, only the masks of one fault are kept.
        self._weight_masks: dict[tuple[int, int, torch.device], Tensor] = {}
        # The fault that `_weight_masks` belongs to.
        self._weight_masks_fault: Fault | None = None

    @override
    def evaluate(self, matmul: ArrayMatmul, fault: Fault | None) -> Tensor:
        if fault is None:
            return matmul_in_torch_layout(matmul.weights, matmul.activations)

        lifted = self.array.lift(matmul, fault)
        # `lift` only accepts register faults.
        assert isinstance(fault, Fault.Register)
        if isinstance(lifted, LiftedFault.Weight):
            mask = self._weight_mask(matmul, fault, lifted)
            return weight_fault_matmul(matmul.weights, matmul.activations, fault, mask)
        elif isinstance(lifted, LiftedFault.Activation):
            return activation_fault_matmul(
                matmul.weights, matmul.activations, fault, lifted
            )
        elif isinstance(lifted, LiftedFault.Accumulator):
            return accumulator_fault_matmul(
                matmul.weights, matmul.activations, fault, lifted
            )
        else:
            raise TypeError(f"unsupported lifted fault kind: {type(lifted)!r}")

    def _weight_mask(
        self, matmul: ArrayMatmul, fault: Fault, lifted: LiftedFault.Weight
    ) -> Tensor:
        """The cached `weight_fault_mask` of `lifted`, on the device of `matmul`."""
        if fault != self._weight_masks_fault:
            self._weight_masks.clear()
            self._weight_masks_fault = fault

        key = (matmul.out_features, matmul.in_features, matmul.weights.device)
        mask = self._weight_masks.get(key)
        if mask is None:
            mask = weight_fault_mask(lifted, *key)
            self._weight_masks[key] = mask
        return mask
