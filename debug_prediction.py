"""
Debug script to diagnose prediction issues
Tests both Base and Extended modes on Normal lung image
"""

import torch
import torchvision.transforms as transforms
from torchvision import models
from PIL import Image
import numpy as np
from pathlib import Path

# Class names
class_names = {
    0: "COVID",
    1: "Lung Opacity",
    2: "Normal",
    3: "Viral Pneumonia"
}

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def load_model(path, num_classes=4):
    """Load a PyTorch model"""
    checkpoint = torch.load(path, map_location=device)
    filename = Path(path).stem.lower()

    if "inception" in filename:
        model = models.inception_v3(pretrained=False, aux_logits=True)
        num_ftrs = model.fc.in_features
        model.fc = torch.nn.Linear(num_ftrs, num_classes)
        num_ftrs_aux = model.AuxLogits.fc.in_features
        model.AuxLogits.fc = torch.nn.Linear(num_ftrs_aux, num_classes)
    elif "mobilenet" in filename:
        model = models.mobilenet_v2(pretrained=False)
        model.classifier[1] = torch.nn.Linear(
            model.classifier[1].in_features, num_classes
        )
    elif "vgg19" in filename:
        model = models.vgg19(pretrained=False)
        model.classifier[6] = torch.nn.Linear(
            model.classifier[6].in_features, num_classes
        )

    model.load_state_dict(checkpoint)
    model = model.to(device)
    model.eval()
    return model, filename

def get_transform(model_name):
    """Get correct transform for model"""
    if "inception" in model_name:
        return transforms.Compose([
            transforms.Resize((299, 299)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])
    else:
        return transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])

def test_single_model(model, model_name, image_path):
    """Test single model prediction"""
    print(f"\n{'='*60}")
    print(f"Testing: {model_name}")
    print(f"{'='*60}")

    # Load image
    image = Image.open(image_path).convert('RGB')
    transform = get_transform(model_name)
    image_tensor = transform(image).unsqueeze(0).to(device)

    # Predict
    with torch.no_grad():
        output = model(image_tensor)
        if isinstance(output, tuple):
            output = output[0]

        probs = torch.softmax(output, dim=1)
        pred_class = torch.argmax(probs, dim=1).item()
        confidence = probs[0, pred_class].item()

    print(f"Prediction: {class_names[pred_class]}")
    print(f"Confidence: {confidence:.4f}")
    print(f"\nAll class probabilities:")
    for i in range(4):
        print(f"  {class_names[i]:20s}: {probs[0, i].item():.4f}")

    return pred_class, probs[0].cpu().numpy()

def test_ensemble(models_data, image_path):
    """Test ensemble prediction"""
    print(f"\n{'='*60}")
    print(f"ENSEMBLE PREDICTION")
    print(f"{'='*60}")

    predictions = []
    all_probs = []

    for model, model_name in models_data:
        image = Image.open(image_path).convert('RGB')
        transform = get_transform(model_name)
        image_tensor = transform(image).unsqueeze(0).to(device)

        with torch.no_grad():
            output = model(image_tensor)
            if isinstance(output, tuple):
                output = output[0]

            probs = torch.softmax(output, dim=1)
            pred_class = torch.argmax(probs, dim=1).item()
            predictions.append(pred_class)
            all_probs.append(probs[0].cpu().numpy())

    # Average probabilities
    avg_probs = np.mean(all_probs, axis=0)
    ensemble_pred = np.argmax(avg_probs)

    print(f"Individual predictions:")
    for (_, name), pred in zip(models_data, predictions):
        print(f"  {name:30s}: {class_names[pred]}")

    print(f"\nEnsemble prediction: {class_names[ensemble_pred]}")
    print(f"Ensemble probabilities:")
    for i in range(4):
        print(f"  {class_names[i]:20s}: {avg_probs[i]:.4f}")

    return ensemble_pred

def main():
    print("="*60)
    print("PREDICTION DEBUG SCRIPT")
    print("="*60)

    # Test image
    test_image = "Normal-10.png"
    expected_class = "Normal"

    if not Path(test_image).exists():
        print(f"ERROR: {test_image} not found!")
        return

    print(f"\nTest Image: {test_image}")
    print(f"Expected Class: {expected_class}")

    # Model paths
    model_paths = [
        "vgg19_covid_classifier.pth",
        "mobilenet_v2_covid_classifier.pth",
        "inceptionV3_covid_classifier1.pth"
    ]

    # Load all models
    print(f"\n{'='*60}")
    print("LOADING MODELS")
    print(f"{'='*60}")

    models_data = []
    for path in model_paths:
        if Path(path).exists():
            model, name = load_model(path)
            models_data.append((model, name))
            print(f"[OK] Loaded: {name}")
        else:
            print(f"[FAIL] Not found: {path}")

    if not models_data:
        print("\nERROR: No models loaded!")
        return

    # Test each model individually
    print(f"\n{'='*60}")
    print("INDIVIDUAL MODEL PREDICTIONS")
    print(f"{'='*60}")

    individual_results = []
    for model, name in models_data:
        pred, probs = test_single_model(model, name, test_image)
        individual_results.append((name, pred, probs))

    # Test ensemble
    ensemble_pred = test_ensemble(models_data, test_image)

    # Summary
    print(f"\n{'='*60}")
    print("SUMMARY")
    print(f"{'='*60}")
    print(f"Expected: {expected_class}")
    print(f"Ensemble Prediction: {class_names[ensemble_pred]}")

    if class_names[ensemble_pred] == expected_class:
        print("[PASS] CORRECT!")
    else:
        print("[FAIL] INCORRECT!")
        print("\nDEBUG INFO:")
        print("Check if:")
        print("1. Models are trained correctly")
        print("2. Class mapping is correct")
        print("3. Preprocessing is correct")
        print("4. Model weights are loaded correctly")

if __name__ == "__main__":
    main()
