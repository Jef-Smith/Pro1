"""
Test script to compare Base Ensemble vs Extended CUA-DELC Ensemble
Runs predictions on sample images and shows detailed comparison
"""

import torch
import torchvision.transforms as transforms
from torchvision import models
from PIL import Image
import numpy as np
from pathlib import Path
from app import EnsemblePredictor
import warnings

warnings.filterwarnings('ignore')


class_names = {
    0: "COVID",
    1: "Lung Opacity",
    2: "Normal",
    3: "Viral Pneumonia"
}


def test_ensemble_comparison():
    """Compare Base vs Extended ensemble on sample images"""

    print("=" * 80)
    print("BASE vs EXTENDED ENSEMBLE COMPARISON TEST")
    print("=" * 80)

    # Model paths
    model_paths = [
        "vgg19_covid_classifier.pth",
        "mobilenet_v2_covid_classifier.pth",
        "inceptionV3_covid_classifier1.pth"
    ]

    # Test images
    test_images = {
        "COVID-100.png": "COVID",
        "Lung_Opacity-100.png": "Lung Opacity",
        "Normal-10.png": "Normal",
        "Viral Pneumonia-100.png": "Viral Pneumonia"
    }

    print("\nLoading models...")
    print("-" * 80)

    # Load Base Ensemble
    print("Loading BASE ensemble...")
    base_ensemble = EnsemblePredictor(model_paths, num_classes=4, use_extended=False)

    # Load Extended Ensemble
    print("Loading EXTENDED CUA-DELC ensemble...")
    extended_ensemble = EnsemblePredictor(model_paths, num_classes=4, use_extended=True)

    print("\n" + "=" * 80)
    print("TESTING ON SAMPLE IMAGES")
    print("=" * 80)

    for image_path, expected_class in test_images.items():
        if not Path(image_path).exists():
            print(f"\n⚠️  Skipping {image_path}: File not found")
            continue

        print(f"\n{'=' * 80}")
        print(f"Image: {image_path}")
        print(f"Expected Class: {expected_class}")
        print(f"{'=' * 80}")

        # Load image
        image = Image.open(image_path).convert('RGB')

        # BASE ENSEMBLE PREDICTION
        print("\n[BASE ENSEMBLE]")
        print("-" * 40)
        base_pred, base_individual, base_conf = base_ensemble.predict_with_voting(image=image)
        base_class = class_names.get(base_pred, f"Class {base_pred}")

        print(f"Prediction: {base_class}")
        print(f"Confidence: {base_conf:.2%}")
        print(f"Individual predictions:")
        for i, (name, pred) in enumerate(zip(base_ensemble.model_names, base_individual)):
            pred_name = class_names.get(pred, f"Class {pred}")
            match = "✓" if pred == base_pred else "✗"
            print(f"  {name}: {pred_name} {match}")

        # EXTENDED ENSEMBLE PREDICTION
        print("\n[EXTENDED CUA-DELC ENSEMBLE]")
        print("-" * 40)
        ext_results = extended_ensemble.predict_extended(image=image)
        ext_pred = ext_results['ensemble_prediction']
        ext_conf = ext_results['confidence']
        ext_unc = ext_results['uncertainty']
        ext_weights = ext_results['weights']
        ext_metrics = ext_results['detailed_metrics']

        ext_class = class_names.get(ext_pred, f"Class {ext_pred}")

        print(f"Prediction: {ext_class}")
        print(f"Confidence: {ext_conf:.3f}")
        print(f"Uncertainty: {ext_unc:.3f}")
        print(f"Hard Case: {'YES ⚠️' if ext_metrics['is_hard_case'] else 'NO ✓'}")

        print(f"\nIndividual model analysis:")
        for i, output in enumerate(ext_metrics['model_outputs']):
            name = extended_ensemble.model_names[i]
            pred_name = class_names.get(output['prediction'], f"Class {output['prediction']}")
            match = "✓" if output['prediction'] == ext_pred else "✗"
            print(f"  {name}:")
            print(f"    Prediction: {pred_name} {match}")
            print(f"    Confidence: {output['confidence']:.3f}")
            print(f"    Uncertainty: {output['uncertainty']:.3f}")
            print(f"    Weight: {ext_weights[i]:.3f} ({ext_weights[i]*100:.1f}%)")

        # COMPARISON
        print("\n[COMPARISON]")
        print("-" * 40)
        predictions_match = (base_pred == ext_pred)
        expected_match = (ext_class == expected_class)

        print(f"Base vs Extended predictions match: {predictions_match}")
        print(f"Extended prediction correct: {expected_match}")

        if not predictions_match:
            print(f"⚠️  DISAGREEMENT: Base={base_class}, Extended={ext_class}")

        # Show which method is more confident
        if predictions_match:
            print(f"Both predict: {ext_class}")
            # Note: base_conf is proportion (0-1), ext_conf is weighted confidence
            print(f"Base confidence: {base_conf:.2%} ({int(base_conf*3)}/3 models)")
            print(f"Extended confidence: {ext_conf:.3f} (weighted average)")


    print("\n" + "=" * 80)
    print("SUMMARY")
    print("=" * 80)
    print("""
The Extended CUA-DELC ensemble provides:
1. ✅ Per-model confidence and uncertainty metrics
2. ✅ Dynamic adaptive weights based on reliability
3. ✅ Hard-case detection for uncertain predictions
4. ✅ Interpretable model contributions
5. ✅ Better handling of borderline cases

The Base ensemble provides:
1. ✅ Simple majority voting
2. ✅ Fast inference (no Monte Carlo)
3. ✅ Easy to understand and explain

Use Extended when:
- You need interpretability and uncertainty quantification
- Handling borderline/difficult cases is critical
- Clinical decision support requires confidence metrics

Use Base when:
- Speed is critical
- Simple majority voting is sufficient
- Don't need detailed uncertainty analysis
    """)


if __name__ == "__main__":
    test_ensemble_comparison()
