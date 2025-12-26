"""
Test script to verify extended ensemble fix with TTA
Tests specifically on Normal lung image that was predicting as COVID
"""

import torch
from PIL import Image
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

def test_extended_ensemble_fix():
    """Test extended ensemble on Normal image"""

    print("="*70)
    print("TESTING EXTENDED ENSEMBLE FIX (with TTA)")
    print("="*70)

    # Model paths
    model_paths = [
        "vgg19_covid_classifier.pth",
        "mobilenet_v2_covid_classifier.pth",
        "inceptionV3_covid_classifier1.pth"
    ]

    # Test images
    test_images = {
        "Normal-10.png": "Normal",
        "COVID-100.png": "COVID",
        "Lung_Opacity-100.png": "Lung Opacity",
        "Viral Pneumonia-100.png": "Viral Pneumonia"
    }

    print("\nLoading Extended Ensemble...")
    extended_ensemble = EnsemblePredictor(
        model_paths,
        num_classes=4,
        use_extended=True
    )
    print("[OK] Extended ensemble loaded with TTA\n")

    print("="*70)
    print("TESTING PREDICTIONS")
    print("="*70)

    results_summary = []

    for image_path, expected_class in test_images.items():
        if not Path(image_path).exists():
            print(f"\n[SKIP] {image_path}: File not found")
            continue

        print(f"\n{'-'*70}")
        print(f"Image: {image_path}")
        print(f"Expected: {expected_class}")
        print(f"{'-'*70}")

        # Load image
        image = Image.open(image_path).convert('RGB')

        # Extended prediction
        results = extended_ensemble.predict_extended(image=image)

        pred = results['ensemble_prediction']
        conf = results['confidence']
        unc = results['uncertainty']
        weights = results['weights']
        metrics = results['detailed_metrics']

        pred_class = class_names[pred]
        is_correct = (pred_class == expected_class)

        print(f"Prediction: {pred_class} {'[CORRECT]' if is_correct else '[WRONG]'}")
        print(f"Confidence: {conf:.3f}")
        print(f"Uncertainty: {unc:.3f}")
        print(f"Hard Case: {'YES' if metrics['is_hard_case'] else 'NO'}")

        print(f"\nModel contributions:")
        for i, output in enumerate(metrics['model_outputs']):
            name = extended_ensemble.model_names[i] if i < len(extended_ensemble.model_names) else f"Model {i}"
            model_pred = class_names[output['prediction']]
            print(f"  {name:30s}: {model_pred:15s} (weight: {weights[i]:.3f}, conf: {output['confidence']:.3f}, unc: {output['uncertainty']:.3f})")

        results_summary.append({
            'image': image_path,
            'expected': expected_class,
            'predicted': pred_class,
            'correct': is_correct,
            'confidence': conf,
            'uncertainty': unc
        })

    # Summary
    print(f"\n{'='*70}")
    print("SUMMARY")
    print(f"{'='*70}")

    correct_count = sum(1 for r in results_summary if r['correct'])
    total_count = len(results_summary)

    print(f"\nAccuracy: {correct_count}/{total_count} ({100*correct_count/total_count:.1f}%)")
    print(f"\nDetailed Results:")
    for r in results_summary:
        status = "[PASS]" if r['correct'] else "[FAIL]"
        print(f"  {status} {r['image']:30s} -> {r['predicted']:15s} (expected: {r['expected']:15s})")

    print(f"\n{'='*70}")

    if correct_count == total_count:
        print("[SUCCESS] All predictions correct!")
    else:
        print(f"[ISSUE] {total_count - correct_count} prediction(s) incorrect")
        print("\nIf Normal is still predicted as COVID, check:")
        print("1. InceptionV3 model training/weights")
        print("2. Class mapping alignment")
        print("3. Preprocessing consistency")

    print(f"{'='*70}")

if __name__ == "__main__":
    test_extended_ensemble_fix()
