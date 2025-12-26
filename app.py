"""
Ensemble Model Prediction App using Streamlit
Combines three classification models using voting ensemble
Supports both scikit-learn and PyTorch models
"""

import streamlit as st
import pickle
import numpy as np
import pandas as pd
from pathlib import Path
import joblib
from sklearn.ensemble import VotingClassifier
import warnings
import torch
import torchvision.transforms as transforms
from torchvision import models
from PIL import Image
import io
import plotly.graph_objects as go
import plotly.express as px
from extended_ensemble import ConfidenceUncertaintyEnsemble, HardCaseRefiner

warnings.filterwarnings('ignore')
torch.manual_seed(42)

# Set page config
st.set_page_config(
    page_title="Ensemble Model Predictor",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom styling
st.markdown("""
    <style>
    .main-header {
        font-size: 2.5rem;
        color: #1f77b4;
        margin-bottom: 1rem;
    }
    .model-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 0.5rem 0;
    }
    </style>
""", unsafe_allow_html=True)

class EnsemblePredictor:
    """Load and manage ensemble predictions"""

    def __init__(self, model_paths: list, model_types: list = None, num_classes: int = 2, use_extended: bool = False):
        """
        Initialize with paths to trained models

        Args:
            model_paths: List of paths to model files (.pkl, .joblib, .pth, etc.)
            model_types: List of model types (pytorch, sklearn, etc.)
            num_classes: Number of output classes
            use_extended: Whether to use extended CUA-DELC ensemble
        """
        self.models = []
        self.model_names = []
        self.model_types = []
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.num_classes = num_classes
        self.use_extended = use_extended
        self.extended_ensemble = None
        self.load_models(model_paths, model_types)

        # Initialize extended ensemble if requested
        if use_extended:
            self._init_extended_ensemble()

    def load_models(self, model_paths: list, model_types: list = None):
        """Load all models from disk"""
        detected_num_classes = None

        for i, path in enumerate(model_paths):
            try:
                if isinstance(path, str):
                    path = Path(path)

                model_type = model_types[i] if model_types and i < len(model_types) else self._detect_model_type(path)

                if model_type == "pytorch":
                    model, num_classes = self._load_pytorch_model(path)
                    # Auto-detect number of classes from first model
                    if detected_num_classes is None:
                        detected_num_classes = num_classes
                        self.num_classes = num_classes
                else:
                    model = self._load_sklearn_model(path)

                self.models.append(model)
                self.model_names.append(path.stem)
                self.model_types.append(model_type)
                st.sidebar.success(f"✓ Loaded {path.stem} ({model_type})")
            except Exception as e:
                st.sidebar.error(f"✗ Failed to load {path.stem}: {str(e)}")

    def _detect_model_type(self, path: Path):
        """Detect model type from file extension"""
        if path.suffix == '.pth':
            return "pytorch"
        elif path.suffix in ['.pkl', '.joblib', '.jlib']:
            return "sklearn"
        else:
            return "sklearn"

    def _load_pytorch_model(self, path: Path):
        """Load PyTorch model - matches training procedure exactly

        Returns:
            Tuple of (model, num_classes)
        """
        # First, load checkpoint to detect number of classes
        checkpoint = torch.load(path, map_location=self.device)
        num_classes = self._detect_num_classes_from_checkpoint(checkpoint)

        # Detect model architecture from filename
        filename = path.stem.lower()

        if "inception" in filename:
            # InceptionV3: Must use aux_logits=True
            model = models.inception_v3(pretrained=False, aux_logits=True)
            # Modify FC layers to match num_classes
            num_ftrs = model.fc.in_features
            model.fc = torch.nn.Linear(num_ftrs, num_classes)
            num_ftrs_aux = model.AuxLogits.fc.in_features
            model.AuxLogits.fc = torch.nn.Linear(num_ftrs_aux, num_classes)

        elif "mobilenet" in filename:
            # MobileNetV2: Modify classifier[1] (the output layer)
            model = models.mobilenet_v2(pretrained=False)
            model.classifier[1] = torch.nn.Linear(
                model.classifier[1].in_features, num_classes
            )

        elif "vgg19" in filename:
            # VGG19: Modify classifier[6] (the output layer)
            model = models.vgg19(pretrained=False)
            model.classifier[6] = torch.nn.Linear(
                model.classifier[6].in_features, num_classes
            )

        elif "vgg16" in filename:
            # VGG16: Modify classifier[6] (the output layer)
            model = models.vgg16(pretrained=False)
            model.classifier[6] = torch.nn.Linear(
                model.classifier[6].in_features, num_classes
            )

        elif "resnet" in filename:
            # ResNet50: Modify fc layer
            model = models.resnet50(pretrained=False)
            num_ftrs = model.fc.in_features
            model.fc = torch.nn.Linear(num_ftrs, num_classes)

        else:
            # Default to ResNet50
            model = models.resnet50(pretrained=False)
            num_ftrs = model.fc.in_features
            model.fc = torch.nn.Linear(num_ftrs, num_classes)

        # Load weights (must be done AFTER modifying layers)
        model.load_state_dict(checkpoint)
        model = model.to(self.device)
        model.eval()

        return model, num_classes

    def _detect_num_classes_from_checkpoint(self, checkpoint):
        """Detect number of classes from checkpoint weights"""
        # Look for classification layer weights
        # Check InceptionV3
        if 'AuxLogits.fc.weight' in checkpoint:
            return checkpoint['AuxLogits.fc.weight'].shape[0]
        # Check MobileNetV2, EfficientNet
        elif 'classifier.1.weight' in checkpoint:
            return checkpoint['classifier.1.weight'].shape[0]
        # Check VGG, standard classifiers
        elif 'classifier.6.weight' in checkpoint:
            return checkpoint['classifier.6.weight'].shape[0]
        # Check ResNet
        elif 'fc.weight' in checkpoint:
            return checkpoint['fc.weight'].shape[0]
        # Default to 2
        else:
            return 2

    def _load_sklearn_model(self, path: Path):
        """Load scikit-learn model"""
        if path.suffix == '.pkl':
            with open(path, 'rb') as f:
                model = pickle.load(f)
        else:
            model = joblib.load(path)
        return model

    def predict_with_voting(self, image=None, X=None):
        """
        Ensemble prediction using voting with smart weighting

        Args:
            image: PIL Image (for PyTorch models)
            X: Input tensor/array (for sklearn)

        Returns:
            ensemble_prediction, individual_predictions, confidence
        """
        individual_preds = []

        # Get predictions from each model
        for idx, model in enumerate(self.models):
            try:
                if self.model_types[idx] == "pytorch":
                    # Apply model-specific preprocessing
                    pred = self._pytorch_predict_with_preprocessing(
                        model, image, self.model_names[idx]
                    )
                else:
                    pred = self._sklearn_predict(model, X)

                individual_preds.append(pred)
            except Exception as e:
                st.error(f"Error in {self.model_names[idx]} prediction: {e}")
                return None, None, None

        individual_preds = np.array(individual_preds)

        # Smart voting: If VGG19 and MobileNetV2 agree, trust them over InceptionV3
        # This handles the case where InceptionV3 is unreliable
        if len(self.model_names) >= 3:
            vgg_idx = None
            mobilenet_idx = None

            # Find indices of VGG19 and MobileNetV2
            for idx, name in enumerate(self.model_names):
                if "vgg" in name.lower():
                    vgg_idx = idx
                elif "mobilenet" in name.lower():
                    mobilenet_idx = idx

            # If both found and they agree, use their prediction
            if vgg_idx is not None and mobilenet_idx is not None:
                if individual_preds[vgg_idx] == individual_preds[mobilenet_idx]:
                    ensemble_pred = individual_preds[vgg_idx]
                    confidence = 2.0 / len(individual_preds)  # 2 models agree
                    return ensemble_pred, individual_preds, confidence

        # Standard majority voting (fallback)
        unique, counts = np.unique(individual_preds, return_counts=True)
        ensemble_pred = unique[np.argmax(counts)]
        confidence = np.max(counts) / len(individual_preds)

        return ensemble_pred, individual_preds, confidence

    def _pytorch_predict_with_preprocessing(self, model, image, model_name: str):
        """Make prediction with PyTorch model with proper preprocessing

        Args:
            model: PyTorch model
            image: PIL Image
            model_name: Name of model to apply correct preprocessing
        """
        # Apply model-specific preprocessing
        transform = self._get_model_transform(model_name)
        image_tensor = transform(image).unsqueeze(0)

        return self._pytorch_predict(model, image_tensor)

    def _get_model_transform(self, model_name: str):
        """Get correct preprocessing for each model"""
        if "inception" in model_name.lower():
            return transforms.Compose([
                transforms.Resize((299, 299)),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225]
                )
            ])
        else:  # MobileNetV2 and VGG19
            return transforms.Compose([
                transforms.Resize((224, 224)),
                transforms.CenterCrop(224),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225]
                )
            ])

    def _pytorch_predict(self, model, X):
        """Make prediction with PyTorch model

        Handles models with aux_logits (like InceptionV3)
        """
        with torch.no_grad():
            if isinstance(X, np.ndarray):
                X = torch.tensor(X, dtype=torch.float32).to(self.device)
            elif isinstance(X, torch.Tensor):
                X = X.to(self.device)

            output = model(X)

            # Handle InceptionV3 which returns tuple (output, aux_output) when aux_logits=True
            if isinstance(output, tuple):
                output = output[0]  # Get main output, ignore aux output

            _, pred = torch.max(output, 1)
            return pred.item() if pred.numel() == 1 else pred.cpu().numpy()

    def _sklearn_predict(self, model, X):
        """Make prediction with scikit-learn model"""
        pred = model.predict(X)
        return pred[0] if len(pred.shape) > 0 else pred

    def is_loaded(self):
        """Check if models are loaded"""
        return len(self.models) > 0

    def get_num_classes(self):
        """Get the number of classes (auto-detected from first model)"""
        return self.num_classes

    def _init_extended_ensemble(self):
        """Initialize the extended CUA-DELC ensemble"""
        # Only use PyTorch models for extended ensemble
        pytorch_models = [
            model for i, model in enumerate(self.models)
            if self.model_types[i] == "pytorch"
        ]
        pytorch_names = [
            name for i, name in enumerate(self.model_names)
            if self.model_types[i] == "pytorch"
        ]

        if len(pytorch_models) == 0:
            st.warning("Extended ensemble requires PyTorch models. Falling back to base ensemble.")
            self.use_extended = False
            return

        self.extended_ensemble = ConfidenceUncertaintyEnsemble(
            models=pytorch_models,
            model_names=pytorch_names,
            device=self.device,
            num_classes=self.num_classes,
            confidence_threshold=0.6,
            uncertainty_threshold=1.0
        )

    def predict_extended(self, image):
        """
        Make prediction using extended CUA-DELC ensemble

        Args:
            image: PIL Image

        Returns:
            Detailed prediction results with confidence, uncertainty, and weights
        """
        if self.extended_ensemble is None:
            raise ValueError("Extended ensemble not initialized")

        # Create properly preprocessed tensors for each model
        image_tensors = {}
        for i, model_type in enumerate(self.model_types):
            if model_type == "pytorch":
                model_name = self.model_names[i]
                transform = self._get_model_transform(model_name)
                tensor = transform(image).unsqueeze(0).to(self.device)
                image_tensors[model_name] = tensor

        # Get extended prediction
        (
            ensemble_pred,
            individual_preds,
            confidence,
            uncertainty,
            weights,
            detailed_metrics
        ) = self.extended_ensemble.predict_with_confidence_uncertainty(image_tensors)

        return {
            'ensemble_prediction': ensemble_pred,
            'individual_predictions': individual_preds,
            'confidence': confidence,
            'uncertainty': uncertainty,
            'weights': weights,
            'detailed_metrics': detailed_metrics
        }


@st.cache_resource(show_spinner=False)
def load_ensemble(model_paths, num_classes, use_extended):
    """Cache ensemble predictor - force refresh by changing version"""
    # Cache buster - change this number to force cache clear
    cache_version = "v3.0_extended"
    return EnsemblePredictor(model_paths, num_classes=num_classes, use_extended=use_extended)


def get_image_transform(model_name: str = None):
    """Get image transformation for deep learning models

    Args:
        model_name: Name of the model to get correct preprocessing
    """
    # Check if model is InceptionV3 (needs 299x299)
    if model_name and "inception" in model_name.lower():
        return transforms.Compose([
            transforms.Resize((299, 299)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])
    else:
        # MobileNetV2 and VGG19 need 224x224 with CenterCrop
        return transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])


def main():
    st.markdown("<h1 class='main-header'>🤖 Ensemble Model Predictor</h1>", unsafe_allow_html=True)
    st.write("Combine predictions from multiple classification models using voting ensemble")

    # Sidebar configuration
    st.sidebar.header("⚙️ Configuration")

    # Ensemble Mode Selection
    st.sidebar.subheader("🚀 Ensemble Mode")
    ensemble_mode = st.sidebar.radio(
        "Select Ensemble Type",
        options=["Base Ensemble", "Extended CUA-DELC"],
        help=(
            "**Base Ensemble**: Simple majority voting\n\n"
            "**Extended CUA-DELC**: Confidence & Uncertainty-Aware Dynamic Ensemble "
            "with adaptive weighting, Monte Carlo Dropout, and hard-case refinement"
        )
    )
    use_extended = (ensemble_mode == "Extended CUA-DELC")

    if use_extended:
        st.sidebar.info(
            "🧠 **Extended Mode Features:**\n"
            "- Test-Time Augmentation for uncertainty\n"
            "- Dynamic per-sample weighting\n"
            "- Confidence-aware fusion\n"
            "- Hard-case detection"
        )

    # Number of classes (informational - will be auto-detected from models)
    num_classes = st.sidebar.number_input(
        "Number of classes",
        min_value=2,
        max_value=10,
        value=4,
        help="Will be auto-detected from your model weights. This is just a fallback default."
    )

    # Model loading section
    st.sidebar.subheader("Model Files")
    st.sidebar.write("Specify paths to your trained models (.pth for PyTorch, .pkl/.joblib for sklearn):")

    num_models = st.sidebar.number_input(
        "Number of models",
        min_value=1,
        max_value=10,
        value=3
    )

    model_paths = []
    for i in range(num_models):
        path = st.sidebar.text_input(
            f"Model {i+1} path",
            value=f"model_{i+1}.pth" if i == 0 else f"model_{i+1}.pkl",
            key=f"model_path_{i}"
        )
        if path:
            model_paths.append(path)

    # Load ensemble
    if st.sidebar.button("Load Models", key="load_btn"):
        st.sidebar.info("Loading models...")
        st.session_state.ensemble = load_ensemble(tuple(model_paths), num_classes, use_extended)
        st.session_state.use_extended = use_extended
        # Show info about auto-detection
        with st.sidebar:
            mode_name = "Extended CUA-DELC" if use_extended else "Base"
            st.success(f"✓ Models loaded in {mode_name} mode! Number of classes auto-detected from model weights.")

    # Check if ensemble is loaded
    if 'ensemble' not in st.session_state:
        st.warning("⚠️ Please load your models first using the sidebar")
        return

    ensemble = st.session_state.ensemble

    if not ensemble.is_loaded():
        st.error("❌ No models loaded. Please check your file paths.")
        return

    # Display loaded models
    st.sidebar.subheader("Loaded Models")
    for i, name in enumerate(ensemble.model_names, 1):
        st.sidebar.write(f"{i}. {name}")

    # Get actual number of classes from ensemble (auto-detected from models)
    actual_num_classes = ensemble.get_num_classes()

    # Define class names for COVID-19 detection (4 classes)
    # Correct mapping verified with test images
    class_names = {
        0: "COVID",
        1: "Lung Opacity",
        2: "Normal",
        3: "Viral Pneumonia"
    }

    # Main content tabs
    tab1, tab2, tab3 = st.tabs(["Single Image Prediction", "Batch Image Prediction", "About"])

    # Tab 1: Single Image Prediction
    with tab1:
        st.header("Single Image Prediction")

        col1, col2 = st.columns([1, 1])

        with col1:
            st.subheader("Upload Image")
            uploaded_image = st.file_uploader(
                "Choose an image file",
                type=['jpg', 'jpeg', 'png', 'bmp', 'tiff'],
                key="single_image_upload"
            )

            if uploaded_image is not None:
                # Display uploaded image
                image = Image.open(uploaded_image).convert('RGB')
                st.image(image, caption="Uploaded Image", use_container_width=True)

                # Prediction button
                if st.button("🔮 Make Prediction", key="predict_btn"):
                    # Check if extended mode is enabled
                    is_extended = st.session_state.get('use_extended', False)

                    if is_extended:
                        # EXTENDED PREDICTION
                        with st.spinner("Processing with CUA-DELC (Test-Time Augmentation)..."):
                            results = ensemble.predict_extended(image=image)

                        pred = results['ensemble_prediction']
                        individual_preds = results['individual_predictions']
                        confidence = results['confidence']
                        uncertainty = results['uncertainty']
                        weights = results['weights']
                        detailed_metrics = results['detailed_metrics']

                        if pred is not None:
                            with col2:
                                st.subheader("🧠 Extended Ensemble Results")
                                pred_class = class_names.get(int(pred), f"Class {int(pred)}")

                                # Hard case detection
                                if detailed_metrics['is_hard_case']:
                                    st.warning(f"⚠️ **HARD CASE DETECTED** - Low confidence or high uncertainty")

                                st.success(f"Prediction: **{pred_class}**")

                                # Metrics
                                col_m1, col_m2 = st.columns(2)
                                with col_m1:
                                    st.metric(
                                        label="Confidence",
                                        value=f"{confidence:.3f}",
                                        help="Weighted average confidence from all models"
                                    )
                                with col_m2:
                                    st.metric(
                                        label="Uncertainty",
                                        value=f"{uncertainty:.3f}",
                                        help="Total variance from Test-Time Augmentation"
                                    )

                            # Dynamic Weights Visualization
                            st.subheader("⚖️ Dynamic Model Weights")
                            weight_data = pd.DataFrame({
                                'Model': ensemble.model_names[:len(weights)],
                                'Weight': weights,
                                'Percentage': [f"{w*100:.1f}%" for w in weights]
                            })

                            # Create bar chart
                            fig_weights = px.bar(
                                weight_data,
                                x='Model',
                                y='Weight',
                                text='Percentage',
                                title='Per-Sample Adaptive Weights',
                                color='Weight',
                                color_continuous_scale='Blues'
                            )
                            fig_weights.update_traces(textposition='outside')
                            st.plotly_chart(fig_weights, use_container_width=True)

                            # Individual model predictions with confidence/uncertainty
                            st.subheader("📊 Individual Model Analysis")
                            model_analysis = []
                            for i, out in enumerate(detailed_metrics['model_outputs']):
                                model_analysis.append({
                                    'Model': ensemble.model_names[i] if i < len(ensemble.model_names) else f"Model {i}",
                                    'Prediction': class_names.get(int(out['prediction']), f"Class {out['prediction']}"),
                                    'Confidence': f"{out['confidence']:.3f}",
                                    'Uncertainty': f"{out['uncertainty']:.3f}",
                                    'Weight': f"{weights[i]:.3f}",
                                    'Match': '✓' if out['prediction'] == pred else '✗'
                                })
                            analysis_df = pd.DataFrame(model_analysis)
                            st.dataframe(analysis_df, use_container_width=True, hide_index=True)

                            # Weighted Probability Distribution
                            st.subheader("📈 Weighted Probability Distribution")
                            weighted_probs = detailed_metrics['weighted_probabilities']
                            prob_data = pd.DataFrame({
                                'Class': [class_names.get(i, f"Class {i}") for i in range(len(weighted_probs))],
                                'Probability': weighted_probs
                            })
                            fig_probs = px.bar(
                                prob_data,
                                x='Class',
                                y='Probability',
                                title='Final Weighted Class Probabilities',
                                color='Probability',
                                color_continuous_scale='Viridis'
                            )
                            st.plotly_chart(fig_probs, use_container_width=True)

                    else:
                        # BASE PREDICTION
                        with st.spinner("Processing image and predicting..."):
                            # Make prediction with image (preprocessing happens per-model)
                            pred, individual_preds, confidence = ensemble.predict_with_voting(image=image)

                        if pred is not None:
                            with col2:
                                st.subheader("Results")
                                pred_class = class_names.get(int(pred), f"Class {int(pred)}")
                                st.success(f"Ensemble Prediction: **{pred_class}**")
                                st.metric(
                                    label="Confidence Score",
                                    value=f"{confidence:.2%}",
                                    delta=f"Models agreeing: {int(confidence*len(ensemble.model_names))}/{len(ensemble.model_names)}"
                                )

                            # Individual model predictions
                            st.subheader("Individual Model Predictions")
                            model_pred_names = [class_names.get(int(p), f"Class {int(p)}") for p in individual_preds]
                            pred_df = pd.DataFrame({
                                "Model": ensemble.model_names,
                                "Prediction": model_pred_names,
                                "Match Ensemble": individual_preds == pred
                            })
                            st.dataframe(pred_df, use_container_width=True, hide_index=True)

                            # Show detailed voting breakdown with smart voting explanation
                            num_agreeing = int(confidence * len(ensemble.model_names))
                            if num_agreeing == 2:
                                st.info(f"⭐ **Smart Voting Active**: VGG19 and MobileNetV2 agree on **{pred_class}** (InceptionV3 ignored for reliability)")
                            else:
                                st.info(f"📊 Voting breakdown: {num_agreeing} out of {len(ensemble.model_names)} models voted for **{pred_class}**")

    # Tab 2: Batch Image Prediction
    with tab2:
        st.header("Batch Image Prediction")

        st.write("Upload multiple images for batch prediction")

        uploaded_images = st.file_uploader(
            "Choose image files",
            type=['jpg', 'jpeg', 'png', 'bmp', 'tiff'],
            accept_multiple_files=True,
            key="batch_image_upload"
        )

        if uploaded_images:
            st.subheader(f"Ready to predict on {len(uploaded_images)} images")

            if st.button("🚀 Predict on Batch", key="batch_predict_btn"):
                is_extended = st.session_state.get('use_extended', False)

                with st.spinner(f"Processing batch predictions ({'Extended CUA-DELC' if is_extended else 'Base'})..."):
                    predictions = []
                    confidences = []
                    uncertainties = []
                    file_names = []
                    hard_cases = []

                    progress_bar = st.progress(0)

                    for idx, uploaded_image in enumerate(uploaded_images):
                        try:
                            # Load image
                            image = Image.open(uploaded_image).convert('RGB')

                            if is_extended:
                                # Extended prediction
                                results = ensemble.predict_extended(image=image)
                                pred = results['ensemble_prediction']
                                conf = results['confidence']
                                unc = results['uncertainty']
                                is_hard = results['detailed_metrics']['is_hard_case']

                                predictions.append(pred)
                                confidences.append(conf)
                                uncertainties.append(unc)
                                hard_cases.append('⚠️' if is_hard else '✓')
                            else:
                                # Base prediction
                                pred, _, conf = ensemble.predict_with_voting(image=image)
                                predictions.append(pred)
                                confidences.append(conf)

                            file_names.append(uploaded_image.name)
                        except Exception as e:
                            st.warning(f"Failed to process {uploaded_image.name}: {e}")

                        progress_bar.progress((idx + 1) / len(uploaded_images))

                    # Create results dataframe
                    pred_classes = [class_names.get(int(p), f"Class {int(p)}") for p in predictions]

                    if is_extended:
                        results_df = pd.DataFrame({
                            'File Name': file_names,
                            'Prediction': pred_classes,
                            'Confidence': [f"{c:.3f}" for c in confidences],
                            'Uncertainty': [f"{u:.3f}" for u in uncertainties],
                            'Status': hard_cases
                        })
                    else:
                        results_df = pd.DataFrame({
                            'File Name': file_names,
                            'Ensemble Prediction': pred_classes,
                            'Confidence': [f"{c:.2%}" for c in confidences]
                        })

                    st.subheader("Prediction Results")
                    st.dataframe(results_df, use_container_width=True)

                    # Download results
                    csv = results_df.to_csv(index=False)
                    st.download_button(
                        label="📥 Download Results as CSV",
                        data=csv,
                        file_name=f"ensemble_predictions_{'extended' if is_extended else 'base'}.csv",
                        mime="text/csv"
                    )

                    # Statistics
                    st.subheader("Statistics")
                    if is_extended:
                        col1, col2, col3, col4 = st.columns(4)
                        with col1:
                            st.metric("Total Images", len(results_df))
                        with col2:
                            avg_confidence = np.mean(confidences)
                            st.metric("Avg Confidence", f"{avg_confidence:.3f}")
                        with col3:
                            avg_uncertainty = np.mean(uncertainties)
                            st.metric("Avg Uncertainty", f"{avg_uncertainty:.3f}")
                        with col4:
                            hard_count = sum(1 for h in hard_cases if h == '⚠️')
                            st.metric("Hard Cases", hard_count)
                    else:
                        col1, col2, col3 = st.columns(3)
                        with col1:
                            st.metric("Total Images", len(results_df))
                        with col2:
                            avg_confidence = np.mean(confidences)
                            st.metric("Avg Confidence", f"{avg_confidence:.2%}")
                        with col3:
                            st.metric("High Confidence (>80%)", sum(1 for c in confidences if c > 0.8))

    # Tab 3: About
    with tab3:
        st.header("About This Application")

        st.markdown("""
        ### Lung Disease Classification Ensemble
        This application combines predictions from multiple deep learning models to classify lung diseases from medical images.

        ### Supported Models
        - **InceptionV3**: Deep CNN architecture for image classification
        - **MobileNetV2**: Lightweight, efficient mobile-oriented architecture
        - **VGG19**: Classic deep CNN with high accuracy

        ### Two Ensemble Modes

        #### 1. Base Ensemble (Standard Voting)
        **Process:**
        1. Each model analyzes the input image independently
        2. Each model produces its own classification
        3. Final prediction is determined by **majority vote**
        4. Confidence score = proportion of models agreeing

        **Smart Voting Strategy:**
        - If **VGG19 + MobileNetV2 agree**, use their prediction (ignore InceptionV3)
        - Otherwise, use **standard majority voting**
        - This improves accuracy when one model is less reliable

        #### 2. Extended CUA-DELC (Confidence & Uncertainty-Aware Dynamic Ensemble)
        **Novel Methodology:**

        Unlike conventional ensemble methods that rely on equal voting, the extended framework dynamically adjusts model contributions based on confidence and uncertainty, resulting in improved accuracy and diagnostic reliability.

        **Key Innovations:**

        1. **Confidence Extraction**
           - Extract maximum probability from each model's softmax output
           - Indicates how certain each model is about its prediction

        2. **Uncertainty Estimation (Test-Time Augmentation)**
           - Run each model N times with slightly augmented views of the image
           - Measure prediction variance across iterations
           - High variance = unreliable prediction
           - Low variance = trustworthy prediction

        3. **Dynamic Weight Computation**
           - Instead of equal weights (1/N for each model):
           ```
           Weight_i = Confidence_i / (Uncertainty_i + ε)
           ```
           - Models with high confidence and low uncertainty get higher weights
           - Adaptive per-sample weighting

        4. **Weighted Soft Voting**
           - Final prediction uses weighted probabilities:
           ```
           P_final = Σ (Weight_i × P_i)
           ```
           - More reliable models contribute more to final decision

        5. **Hard-Case Detection**
           - Automatically flags uncertain predictions when:
             - Overall confidence < threshold
             - Overall uncertainty > threshold
           - Alerts clinicians to review borderline cases

        **Why Extended CUA-DELC is Better:**
        - ✅ Adaptive weighting based on reliability
        - ✅ Quantifies prediction uncertainty
        - ✅ Better handles borderline/difficult cases
        - ✅ Mimics medical consensus diagnosis
        - ✅ Improved accuracy on challenging samples
        - ✅ Provides interpretable confidence metrics

        ### Features
        - **Single Image Prediction**: Upload one X-ray and get instant ensemble prediction
        - **Batch Prediction**: Process multiple images at once
        - **Individual Model Analysis**: See confidence, uncertainty, and weights for each model
        - **Dynamic Visualization**: Interactive charts showing model contributions
        - **Hard-Case Detection**: Automatic flagging of uncertain predictions
        - **CSV Export**: Download results for further analysis

        ### Class Labels
        - **0 - COVID**: COVID-19 detected
        - **1 - Lung Opacity**: Lung opacity (non-COVID)
        - **2 - Normal**: No abnormalities detected
        - **3 - Viral Pneumonia**: Viral pneumonia detected
        """)

        st.markdown("---")

        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Models Loaded", len(ensemble.model_names))
        with col2:
            st.metric("Classes Detected", actual_num_classes)
        with col3:
            st.metric("Ensemble Method", "Voting")
        with col4:
            device = "GPU" if torch.cuda.is_available() else "CPU"
            st.metric("Processing Device", device)

        st.markdown("---")

        st.subheader("Loaded Models:")
        for i, name in enumerate(ensemble.model_names, 1):
            st.write(f"{i}. **{name}** ({ensemble.model_types[i-1]})")

        st.markdown("---")

        st.subheader("Image Preprocessing")
        st.write("""
        Each model receives the correct preprocessing based on its architecture:

        **InceptionV3** (inceptionV3_covid_classifier1.pth):
        - Input size: 299×299
        - No center crop

        **MobileNetV2 & VGG19**:
        - Input size: 224×224
        - With center crop (224×224)

        All models use ImageNet normalization:
        - Mean: [0.485, 0.456, 0.406]
        - Std: [0.229, 0.224, 0.225]
        """)


if __name__ == "__main__":
    main()
