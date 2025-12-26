"""
Debug script to verify correct class mapping
Tests models on known images to identify correct class order
"""

import torch
import torchvision.models as models
from torchvision import transforms
from PIL import Image
import os

# Setup
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load InceptionV3
print("Loading InceptionV3...")
model_inception = models.inception_v3(pretrained=False, aux_logits=True)
num_ftrs = model_inception.fc.in_features
model_inception.fc = torch.nn.Linear(num_ftrs, 4)
num_ftrs_aux = model_inception.AuxLogits.fc.in_features
model_inception.AuxLogits.fc = torch.nn.Linear(num_ftrs_aux, 4)
model_inception.load_state_dict(torch.load("inceptionV3_covid_classifier1.pth", map_location=device))
model_inception = model_inception.to(device)
model_inception.eval()

# Preprocessing for InceptionV3
transform_299 = transforms.Compose([
    transforms.Resize((299, 299)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

print("\n" + "="*60)
print("TESTING ON SAMPLE IMAGES")
print("="*60)

# You should manually select one image from each class folder and test
# For example: /path/to/COVID, /path/to/Normal, /path/to/Viral Pneumonia, /path/to/Lung_Opacity

test_images = {
    "COVID": r"C:\last\COVID-100.png",           # Replace with actual path
    "Normal": r"C:\last\Normal-10.png",         # Replace with actual path
    "Viral Pneumonia": r"C:\last\Viral Pneumonia-100.png", # Replace with actual path
    "Lung Opacity": r"C:\last\Lung_Opacity-100.png"   # Replace with actual path
}

for class_name, image_path in test_images.items():
    if not os.path.exists(image_path):
        print(f"\n⚠️  Skipping {class_name}: {image_path} not found")
        continue

    print(f"\n📷 Testing {class_name} image...")
    print(f"   Path: {image_path}")

    try:
        image = Image.open(image_path).convert('RGB')
        image_tensor = transform_299(image).unsqueeze(0).to(device)

        with torch.no_grad():
            output = model_inception(image_tensor)
            # Handle tuple output from InceptionV3
            if isinstance(output, tuple):
                output = output[0]

            # Get probabilities
            probs = torch.softmax(output, dim=1)
            predicted_class = torch.argmax(probs, dim=1).item()
            confidence = probs[0, predicted_class].item()

            print(f"   Predicted class index: {predicted_class}")
            print(f"   Confidence: {confidence:.2%}")
            print(f"   All probabilities:")
            for i, prob in enumerate(probs[0]):
                print(f"      Class {i}: {prob.item():.2%}")

    except Exception as e:
        print(f"   ❌ Error: {e}")

print("\n" + "="*60)
print("ANALYSIS")
print("="*60)
print("""
If the predictions don't match the class names, then the mapping is wrong.
For example:
- If "Viral Pneumonia" image predicts class 3, then class 3 = Viral Pneumonia
- If "COVID" image predicts class 0, then class 0 = COVID

Update the class_names in app.py based on these results!
""")
