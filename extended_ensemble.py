"""
Confidence & Uncertainty-Aware Dynamic Ensemble for Lung Disease Classification (CUA-DELC)

Clean implementation that extends the base ensemble with:
1. Confidence Extraction - max probability from softmax
2. Uncertainty Estimation - entropy of probability distribution
3. Dynamic Weight Computation - Weight = Confidence / Uncertainty
4. Smart Voting - VGG19 + MobileNetV2 agreement overrides InceptionV3
"""

import torch
import torch.nn as nn
import numpy as np
from typing import Tuple, List, Dict


class ConfidenceUncertaintyEnsemble:
    """
    Extended Ensemble with Confidence & Uncertainty-Aware Dynamic Weighting
    """

    def __init__(
        self,
        models: List[nn.Module],
        model_names: List[str],
        device: torch.device,
        num_classes: int = 4,
        confidence_threshold: float = 0.6,
        uncertainty_threshold: float = 1.0
    ):
        """
        Initialize CUA-DELC ensemble

        Args:
            models: List of PyTorch models
            model_names: Names of models
            device: Computation device
            num_classes: Number of output classes
            confidence_threshold: Threshold for hard-case detection
            uncertainty_threshold: Threshold for hard-case detection
        """
        self.models = models
        self.model_names = model_names
        self.device = device
        self.num_classes = num_classes
        self.confidence_threshold = confidence_threshold
        self.uncertainty_threshold = uncertainty_threshold

        # Ensure all models are in eval mode
        for model in self.models:
            model.eval()

    def predict_with_confidence_uncertainty(
        self,
        image_tensors: Dict[str, torch.Tensor]
    ) -> Tuple:
        """
        Make prediction with confidence and uncertainty

        Args:
            image_tensors: Dict mapping model names to their preprocessed tensors

        Returns:
            Tuple of (prediction, individual_preds, confidence, uncertainty, weights, detailed_metrics)
        """
        model_outputs = []

        # Step 1: Get predictions from each model
        for idx, model in enumerate(self.models):
            model_name = self.model_names[idx]

            # Get the correct tensor for this model
            image_tensor = image_tensors.get(model_name)
            if image_tensor is None:
                # Fallback to first available tensor
                image_tensor = list(image_tensors.values())[0]

            # Get prediction
            with torch.no_grad():
                output = model(image_tensor.to(self.device))

                # Handle InceptionV3 tuple output
                if isinstance(output, tuple):
                    output = output[0]

                probs = torch.softmax(output, dim=1)
                probs_np = probs.cpu().numpy()[0]

            # Calculate confidence (max probability)
            confidence = float(np.max(probs_np))

            # Calculate uncertainty (entropy)
            epsilon = 1e-10
            entropy = -np.sum(probs_np * np.log(probs_np + epsilon))

            # Get predicted class
            pred_class = int(np.argmax(probs_np))

            model_outputs.append({
                'prediction': pred_class,
                'confidence': confidence,
                'uncertainty': entropy,
                'probabilities': probs_np
            })

        # Step 2: Compute dynamic weights
        weights = self._compute_weights(model_outputs)

        # Step 3: Apply smart voting with weighted fusion
        ensemble_pred, weighted_probs = self._smart_weighted_voting(model_outputs, weights)

        # Step 4: Calculate overall metrics
        overall_confidence = sum(w * o['confidence'] for w, o in zip(weights, model_outputs))
        overall_uncertainty = sum(w * o['uncertainty'] for w, o in zip(weights, model_outputs))

        # Step 5: Detect hard cases
        is_hard_case = (overall_confidence < self.confidence_threshold or
                        overall_uncertainty > self.uncertainty_threshold)

        individual_preds = np.array([o['prediction'] for o in model_outputs])

        detailed_metrics = {
            'model_outputs': model_outputs,
            'weighted_probabilities': weighted_probs,
            'is_hard_case': is_hard_case,
            'overall_confidence': overall_confidence,
            'overall_uncertainty': overall_uncertainty,
            'weights': weights
        }

        return (
            ensemble_pred,
            individual_preds,
            overall_confidence,
            overall_uncertainty,
            weights,
            detailed_metrics
        )

    def _compute_weights(self, model_outputs: List[Dict]) -> np.ndarray:
        """
        Compute dynamic weights based on confidence and uncertainty

        Weight_i = Confidence_i / (Uncertainty_i + epsilon)
        """
        epsilon = 0.1  # Larger epsilon to prevent extreme weights
        raw_weights = []

        for output in model_outputs:
            conf = output['confidence']
            unc = output['uncertainty']

            # Weight formula: high confidence + low uncertainty = high weight
            weight = conf / (unc + epsilon)
            raw_weights.append(weight)

        # Normalize to sum to 1
        raw_weights = np.array(raw_weights)
        weights = raw_weights / np.sum(raw_weights)

        return weights

    def _smart_weighted_voting(
        self,
        model_outputs: List[Dict],
        weights: np.ndarray
    ) -> Tuple[int, np.ndarray]:
        """
        Smart weighted voting with VGG19+MobileNetV2 override

        If VGG19 and MobileNetV2 agree, use their prediction
        (because InceptionV3 tends to overpredict COVID)
        """
        # Find VGG19 and MobileNetV2 indices
        vgg_idx = None
        mobilenet_idx = None

        for idx, name in enumerate(self.model_names):
            name_lower = name.lower()
            if "vgg" in name_lower:
                vgg_idx = idx
            elif "mobilenet" in name_lower:
                mobilenet_idx = idx

        # Smart voting: If VGG19 and MobileNetV2 agree, trust them
        if vgg_idx is not None and mobilenet_idx is not None:
            vgg_pred = model_outputs[vgg_idx]['prediction']
            mobilenet_pred = model_outputs[mobilenet_idx]['prediction']

            if vgg_pred == mobilenet_pred:
                # They agree - use their averaged probabilities
                weighted_probs = (
                    model_outputs[vgg_idx]['probabilities'] +
                    model_outputs[mobilenet_idx]['probabilities']
                ) / 2.0
                return vgg_pred, weighted_probs

        # Fallback: Standard weighted voting
        weighted_probs = np.zeros(self.num_classes)
        for weight, output in zip(weights, model_outputs):
            weighted_probs += weight * output['probabilities']

        ensemble_pred = int(np.argmax(weighted_probs))
        return ensemble_pred, weighted_probs


class HardCaseRefiner:
    """Optional module for refining hard/uncertain cases"""

    def __init__(self, ensemble: ConfidenceUncertaintyEnsemble):
        self.ensemble = ensemble

    def refine_prediction(self, image_tensors: Dict, initial_metrics: Dict) -> Dict:
        """Refine prediction for hard cases"""
        if not initial_metrics['is_hard_case']:
            return {'refinement_applied': False}

        return {
            'refinement_applied': True,
            'recommendation': 'Flag for clinical review due to high uncertainty'
        }
