# Quick Start Guide - Extended CUA-DELC Ensemble

This guide helps you quickly get started with the extended Confidence & Uncertainty-Aware Dynamic Ensemble.

---

## Installation

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

**New dependency added:** `plotly>=5.14.0` for interactive visualizations

---

## Running the Application

### Option 1: Streamlit Web App (Recommended)

```bash
streamlit run app.py
```

The app will open at `http://localhost:8501`

### Option 2: Test Script (Command Line)

```bash
python test_comparison.py
```

This runs a comparison between Base and Extended ensemble on sample images.

---

## Using the Web App

### Step 1: Load Models

1. In the **sidebar**, select **Ensemble Mode**:
   - **Base Ensemble**: Simple majority voting (fast)
   - **Extended CUA-DELC**: Confidence/uncertainty-aware (recommended)

2. Set **Number of models** to `3`

3. Enter model paths (or use defaults):
   - Model 1: `vgg19_covid_classifier.pth`
   - Model 2: `mobilenet_v2_covid_classifier.pth`
   - Model 3: `inceptionV3_covid_classifier1.pth`

4. Click **"Load Models"**

### Step 2: Make Predictions

#### Single Image Prediction

1. Go to **"Single Image Prediction"** tab
2. Upload a chest X-ray image (PNG, JPG, etc.)
3. Click **"🔮 Make Prediction"**

**Base Mode Output:**
- Ensemble prediction
- Confidence score (model agreement %)
- Individual model predictions

**Extended Mode Output:**
- Ensemble prediction with uncertainty
- Confidence and Uncertainty metrics
- Dynamic model weights (bar chart)
- Individual model analysis (confidence, uncertainty, weights)
- Weighted probability distribution (bar chart)
- Hard-case detection warning (if applicable)

#### Batch Prediction

1. Go to **"Batch Image Prediction"** tab
2. Upload multiple images
3. Click **"🚀 Predict on Batch"**
4. Download results as CSV

---

## Understanding the Outputs

### Base Ensemble

| Output | Meaning |
|--------|---------|
| **Ensemble Prediction** | Class chosen by majority vote |
| **Confidence** | % of models agreeing (e.g., 66.7% = 2/3 models) |
| **Individual Predictions** | What each model predicted |

### Extended CUA-DELC

| Output | Meaning | Interpretation |
|--------|---------|---------------|
| **Prediction** | Class chosen by weighted voting | Final diagnosis |
| **Confidence** | Weighted average confidence (0-1) | Higher = more certain |
| **Uncertainty** | Total variance from MC Dropout (0-∞) | Lower = more reliable |
| **Dynamic Weights** | Per-model contribution (%) | Shows which models were most trusted |
| **Hard Case** | Warning flag | Case needs clinical review |

### Model Analysis Table

Each model shows:
- **Prediction**: What class this model chose
- **Confidence**: Max probability (how certain)
- **Uncertainty**: Variance from MC Dropout (how reliable)
- **Weight**: Contribution to final decision (higher = more trusted)
- **Match**: ✓ if agrees with ensemble, ✗ if disagrees

---

## Interpreting Results

### Example 1: High Confidence, Low Uncertainty

```
Prediction: COVID
Confidence: 0.947
Uncertainty: 0.023
Hard Case: NO ✓
```

**Interpretation:** Very confident diagnosis, all models agree, low uncertainty → **Trust this prediction**

### Example 2: Low Confidence, High Uncertainty

```
Prediction: Viral Pneumonia
Confidence: 0.524
Uncertainty: 0.387
Hard Case: YES ⚠️
```

**Interpretation:** Borderline case, high variance in predictions → **Flag for clinical review**

### Example 3: Dynamic Weights Visualization

```
VGG19:        48% ████████████
MobileNetV2:  18% ████
InceptionV3:  34% ████████
```

**Interpretation:**
- VGG19 had highest confidence and lowest uncertainty → most trusted
- MobileNetV2 was uncertain → downweighted
- Weights adapt per-sample (not fixed)

---

## Comparing Base vs Extended

### When to Use Base Ensemble

✅ Need fast predictions (3x faster)
✅ Simple majority voting is sufficient
✅ Don't need uncertainty quantification
✅ Straightforward cases

### When to Use Extended CUA-DELC

✅ Need interpretable confidence metrics
✅ Handling borderline/difficult cases
✅ Clinical decision support requires uncertainty
✅ Want to know which models are most reliable
✅ Need hard-case detection

---

## Testing on Sample Images

The project includes 4 sample images:

```
COVID-100.png            → Expected: COVID
Lung_Opacity-100.png     → Expected: Lung Opacity
Normal-10.png            → Expected: Normal
Viral Pneumonia-100.png  → Expected: Viral Pneumonia
```

### Run Comparison Test

```bash
python test_comparison.py
```

This will:
1. Load both Base and Extended ensembles
2. Run predictions on all sample images
3. Show side-by-side comparison
4. Display confidence, uncertainty, and weights

---

## Performance Notes

### Inference Speed

| Mode | Time per Image | Relative Speed |
|------|---------------|---------------|
| Base | ~0.5s | 1x (baseline) |
| Extended (N=10) | ~5s | 10x slower |

**Why slower?** Monte Carlo Dropout runs each model 10 times instead of once.

**Mitigation:**
- Use GPU for faster inference
- Reduce `mc_iterations` to 5 for faster (slightly less accurate) results
- Use Base mode for batch screening, Extended for detailed analysis

### GPU Acceleration

```python
# Check if GPU is available
import torch
print(f"GPU available: {torch.cuda.is_available()}")
print(f"GPU name: {torch.cuda.get_device_name(0)}")
```

With GPU, Extended mode is much faster (~1-2s per image with N=10).

---

## Customizing Extended Ensemble

### Adjust Hyperparameters

Edit `extended_ensemble.py` to modify:

```python
# In ConfidenceUncertaintyEnsemble.__init__

mc_iterations=10           # Default: 10 (try 5-20)
dropout_rate=0.2           # Default: 0.2 (try 0.1-0.3)
confidence_threshold=0.6   # Default: 0.6 (try 0.5-0.7)
uncertainty_threshold=0.3  # Default: 0.3 (try 0.2-0.5)
```

**Effect:**
- ↑ `mc_iterations` → More accurate uncertainty, slower
- ↑ `confidence_threshold` → Fewer hard cases flagged
- ↓ `uncertainty_threshold` → More hard cases flagged

---

## Troubleshooting

### Issue: "Extended ensemble requires PyTorch models"

**Solution:** Extended mode only works with `.pth` models. If you have sklearn models, use Base mode.

### Issue: Predictions are very slow

**Solution:**
1. Check if GPU is available (`torch.cuda.is_available()`)
2. Reduce `mc_iterations` from 10 to 5
3. Use Base mode for batch processing

### Issue: All predictions marked as hard cases

**Solution:** Thresholds might be too strict. Lower `confidence_threshold` or increase `uncertainty_threshold`.

### Issue: Dynamic weights are always equal

**Solution:** Models might have similar confidence/uncertainty. This is expected for easy cases. Check on borderline images.

---

## Next Steps

1. **Read Methodology**: See `METHODOLOGY.md` for detailed explanation
2. **Run Tests**: Use `test_comparison.py` to compare modes
3. **Try Your Own Images**: Upload real chest X-rays
4. **Tune Hyperparameters**: Adjust MC iterations and thresholds
5. **Analyze Results**: Compare Base vs Extended on your dataset

---

## Citation

If you use this extended ensemble in research or publication:

```bibtex
@misc{cua-delc2024,
  title={CUA-DELC: Confidence and Uncertainty-Aware Dynamic Ensemble for Lung Disease Classification},
  author={Your Name},
  year={2024},
  note={Extended ensemble methodology with Monte Carlo Dropout uncertainty estimation}
}
```

---

## Support

For questions or issues:
- Check `METHODOLOGY.md` for detailed explanations
- Review `test_comparison.py` for usage examples
- Examine `extended_ensemble.py` for implementation details

---

**Happy Ensembling! 🚀**
