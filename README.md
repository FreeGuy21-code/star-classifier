# ⭐ Star Type Classification — Feedforward Neural Network

A feedforward neural network built with **TensorFlow/Keras** that classifies stars into 6 types based on their physical properties.

## Star Types

| Code | Type           | Description                          |
|------|----------------|--------------------------------------|
| 0    | Red Dwarf      | Small, cool, low-luminosity stars    |
| 1    | Brown Dwarf    | Sub-stellar objects, too small to fuse hydrogen |
| 2    | White Dwarf    | Dense remnants of medium-sized stars |
| 3    | Main Sequence  | Stars in hydrogen-burning phase (like our Sun) |
| 4    | Super Giant    | Massive, highly luminous evolved stars |
| 5    | Hyper Giant    | The largest and most luminous stars known |

## Dataset

- **Source:** [Star Type Classification (Kaggle/GitHub)](https://raw.githubusercontent.com/YBIFoundation/Dataset/main/Stars.csv)
- **Samples:** 240 stars (40 per class, perfectly balanced)
- **Features:**
  - Temperature (K) — surface temperature
  - Luminosity (L/Lo) — relative to the Sun
  - Radius (R/Ro) — relative to the Sun
  - Absolute Magnitude (Mv) — intrinsic brightness
  - Star Color — observed color category
  - Spectral Class — O, B, A, F, G, K, M

## Model Architecture

```
Input (6 features)
    ↓
Dense(128, ReLU) → BatchNorm → Dropout(0.3)
    ↓
Dense(64,  ReLU) → BatchNorm → Dropout(0.3)
    ↓
Dense(32,  ReLU) → BatchNorm → Dropout(0.2)
    ↓
Dense(6, Softmax) → Output (6 classes)
```

**Key design choices:**
- **He Normal initialization** for ReLU layers
- **Batch Normalization** for training stability
- **Dropout** for regularization
- **Adam optimizer** (lr=0.001) with ReduceLROnPlateau
- **Early stopping** (patience=25) to prevent overfitting

## Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Train the Model

```bash
python train.py
```

The script will:
1. Download the dataset (cached locally after first run)
2. Explore and visualize the data
3. Preprocess features (scaling + encoding)
4. Build and train the neural network
5. Evaluate on the test set
6. Save the model, plots, and preprocessing artifacts

### 3. Output

After training, you'll find:

```
models/
  star_classifier.keras    # Trained Keras model
  preprocessing.pkl        # Scaler + label encoders (for inference)

plots/
  hr_diagram.png           # Hertzsprung–Russell diagram
  feature_distributions.png # Feature histograms by star type
  training_history.png     # Loss & accuracy curves
  confusion_matrix.png     # Test set confusion matrix
```

## Generated Visualizations

### Hertzsprung–Russell Diagram
The classic astrophysics plot showing Temperature vs Luminosity — the foundation of stellar classification theory.

### Confusion Matrix
Per-class prediction accuracy on the held-out test set.

### Training History
Loss and accuracy curves over training epochs.

## Expected Performance

This dataset is well-separated in feature space, so the model typically achieves **>90% test accuracy** even with the small sample size.

## License

Dataset sourced from Kaggle. Code is provided as-is for educational purposes.
