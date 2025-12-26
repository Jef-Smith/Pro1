"""
Simple test to show predictions on all sample images
"""

import torch
from PIL import Image
from pathlib import Path
from app import EnsemblePredictor
import warnings
import sys

warnings.filterwarnings('ignore')

class_names = {
    0: "COVID",
    1: "Lung Opacity",
    2: "Normal",
    3: "Viral Pneumonia"
}

def main():
    print("="*80)
    print("TESTING BASE vs EXTENDED ENSEMBLE")
    print("="*80)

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

    print("\n1. Loading BASE ensemble...")
    sys.stdout.flush()
    base_ensemble = EnsemblePredictor(model_paths, num_classes=4, use_extended=False)
    print("   [OK] Base ensemble loaded")

    print("\n2. Loading EXTENDED ensemble...")
    sys.stdout.flush()
    extended_ensemble = EnsemblePredictor(model_paths, num_classes=4, use_extended=True)
    print("   [OK] Extended ensemble loaded")

    print("\n" + "="*80)
    print("RESULTS")
    print("="*80)

    base_results = []
    ext_results = []

    for image_path, expected_class in test_images.items():
        if not Path(image_path).exists():
            print(f"\n[SKIP] {image_path}: Not found")
            continue

        print(f"\n{'-'*80}")
        print(f"Image: {image_path}")
        print(f"Expected: {expected_class}")
        print(f"{'-'*80}")
        sys.stdout.flush()

        # Load image
        image = Image.open(image_path).convert('RGB')

        # BASE PREDICTION
        base_pred, base_individual, base_conf = base_ensemble.predict_with_voting(image=image)
        base_class = class_names[base_pred]
        base_correct = (base_class == expected_class)

        print(f"\nBASE Ensemble:")
        print(f"  Prediction: {base_class}")
        print(f"  Correct: {base_correct}")
        print(f"  Confidence: {base_conf:.2%}")
        sys.stdout.flush()

        base_results.append({
            'image': image_path,
            'expected': expected_class,
            'predicted': base_class,
            'correct': base_correct
        })

        # EXTENDED PREDICTION
        ext_results_dict = extended_ensemble.predict_extended(image=image)
        ext_pred = ext_results_dict['ensemble_prediction']
        ext_class = class_names[ext_pred]
        ext_correct = (ext_class == expected_class)

        print(f"\nEXTENDED Ensemble:")
        print(f"  Prediction: {ext_class}")
        print(f"  Correct: {ext_correct}")
        print(f"  Confidence: {ext_results_dict['confidence']:.3f}")
        print(f"  Uncertainty: {ext_results_dict['uncertainty']:.3f}")
        sys.stdout.flush()

        # Show individual model predictions for extended
        print(f"\n  Model Details:")
        weights = ext_results_dict['weights']
        for i, output in enumerate(ext_results_dict['detailed_metrics']['model_outputs']):
            name = extended_ensemble.model_names[i][:25]
            pred = class_names[output['prediction']]
            print(f"    {name:25s}: {pred:15s} weight={weights[i]:.3f} conf={output['confidence']:.3f}")
        sys.stdout.flush()

        ext_results.append({
            'image': image_path,
            'expected': expected_class,
            'predicted': ext_class,
            'correct': ext_correct
        })

    # Summary
    print(f"\n{'='*80}")
    print("SUMMARY")
    print(f"{'='*80}")

    base_accuracy = sum(1 for r in base_results if r['correct']) / len(base_results) * 100
    ext_accuracy = sum(1 for r in ext_results if r['correct']) / len(ext_results) * 100

    print(f"\nBASE Ensemble Accuracy: {base_accuracy:.1f}%")
    for r in base_results:
        status = "PASS" if r['correct'] else "FAIL"
        print(f"  [{status}] {r['image']:30s} -> {r['predicted']:15s}")

    print(f"\nEXTENDED Ensemble Accuracy: {ext_accuracy:.1f}%")
    for r in ext_results:
        status = "PASS" if r['correct'] else "FAIL"
        print(f"  [{status}] {r['image']:30s} -> {r['predicted']:15s}")

    print(f"\n{'='*80}")

    if ext_accuracy < base_accuracy:
        print("WARNING: Extended ensemble performing WORSE than base!")
        print("This is due to InceptionV3 dominating with high weights despite being wrong.")
        print("\nRECOMMENDATION: Use BASE ensemble (it works correctly)")
    else:
        print("Extended ensemble working well!")

    print(f"{'='*80}")

if __name__ == "__main__":
    main()
