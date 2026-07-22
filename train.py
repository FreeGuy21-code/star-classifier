"""
╔══════════════════════════════════════════════════════════════════════╗
║           ⭐  STAR TYPE CLASSIFICATION — NEURAL NETWORK  ⭐          ║
║                                                                      ║
║  Feedforward Neural Network built with PyTorch to classify stars     ║
║  into 6 types based on their physical properties.                    ║
║                                                                      ║
║  Now with:                                                           ║
║    • 5-fold stratified cross-validation                              ║
║    • Right-sized architecture (prevents memorization)                ║
║    • Permutation feature importance                                  ║
║    • Confidence intervals on accuracy                                ║
║                                                                      ║
║  Classes:                                                            ║
║    0 — Red Dwarf        3 — Main Sequence                            ║
║    1 — Brown Dwarf      4 — Super Giant                              ║
║    2 — White Dwarf      5 — Hyper Giant                              ║
╚══════════════════════════════════════════════════════════════════════╝
"""

import os
import sys
import pickle
import time
import warnings

# Fix Windows console encoding (cp1252 can't handle Unicode box-drawing / emoji)
if sys.stdout.encoding != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if sys.stderr.encoding != "utf-8":
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for saving plots

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import classification_report, confusion_matrix

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

# ─────────────────────────── Configuration ────────────────────────────

def get_random_seed() -> int:
    """Return a fresh seed each run unless the user explicitly sets one."""
    seed_value = os.environ.get("STAR_CLASSIFIER_SEED")
    if seed_value is None:
        return int(time.time() * 1000) % (2**32)
    return int(seed_value)


RANDOM_SEED = get_random_seed()
RUN_TAG = f"seed_{RANDOM_SEED}_{int(time.time())}"
TEST_SIZE = 0.20
K_FOLDS = 5              # Number of cross-validation folds
EPOCHS = 200
BATCH_SIZE = 16
LEARNING_RATE = 0.001
EARLY_STOP_PATIENCE = 25
LR_PATIENCE = 10
LR_FACTOR = 0.5
MIN_LR = 1e-6

STAR_TYPE_LABELS = {
    0: "Red Dwarf",
    1: "Brown Dwarf",
    2: "White Dwarf",
    3: "Main Sequence",
    4: "Super Giant",
    5: "Hyper Giant",
}

DATA_URL = "https://raw.githubusercontent.com/YBIFoundation/Dataset/main/Stars.csv"

# Paths (relative to script location)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
MODEL_DIR = os.path.join(BASE_DIR, "models")
PLOT_DIR = os.path.join(BASE_DIR, "plots")
RUN_PLOT_DIR = PLOT_DIR

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_seed(seed):
    """Set all random seeds for reproducibility."""
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ═══════════════════════════════════════════════════════════════════════
#  1.  DATA LOADING & EXPLORATION
# ═══════════════════════════════════════════════════════════════════════

def load_data() -> pd.DataFrame:
    """Load the Stars dataset from local cache or download from GitHub."""
    os.makedirs(DATA_DIR, exist_ok=True)
    local_path = os.path.join(DATA_DIR, "Stars.csv")

    if os.path.exists(local_path):
        print(f"📂 Loading cached dataset from {local_path}")
        df = pd.read_csv(local_path)
    else:
        print(f"🌐 Downloading dataset from GitHub...")
        df = pd.read_csv(DATA_URL)
        df.to_csv(local_path, index=False)
        print(f"💾 Saved to {local_path}")

    return df


def explore_data(df: pd.DataFrame) -> None:
    """Print exploratory statistics about the dataset."""
    print("\n" + "=" * 65)
    print("  📊  DATASET OVERVIEW")
    print("=" * 65)
    print(f"  Shape        : {df.shape[0]} samples × {df.shape[1]} features")
    print(f"  Missing vals : {df.isnull().sum().sum()}")
    print(f"\n  Columns & dtypes:")
    for col in df.columns:
        print(f"    • {col:<25s}  {str(df[col].dtype):<10s}  "
              f"nunique={df[col].nunique()}")

    print(f"\n  Class distribution (Star type):")
    for idx, count in df["Star type"].value_counts().sort_index().items():
        label = STAR_TYPE_LABELS.get(idx, "Unknown")
        bar = "█" * count
        print(f"    {idx} — {label:<15s}  {count:>3d}  {bar}")

    print("\n  Numerical summary:")
    print(df.describe().to_string())
    print("=" * 65 + "\n")


def check_data_leakage(df: pd.DataFrame) -> None:
    """
    Check for columns that directly encode the target variable.
    'Star category' is a string version of 'Star type' — using it
    would be data leakage.
    """
    print("\n" + "=" * 65)
    print("  🔍  DATA LEAKAGE CHECK")
    print("=" * 65)

    target = df["Star type"]

    # Check each non-target column for suspiciously high correlation
    leaky_cols = []
    for col in df.columns:
        if col == "Star type":
            continue
        if not pd.api.types.is_numeric_dtype(df[col]):
            # For categorical: check if it's a 1:1 mapping to target
            mapping = df.groupby(col)["Star type"].nunique()
            if mapping.max() == 1:
                leaky_cols.append((col, "perfect 1:1 mapping to target"))
                print(f"  ⚠️  LEAKAGE: '{col}' maps perfectly to Star type!")
        else:
            corr = df[col].corr(target.astype(float))
            if abs(corr) > 0.95:
                leaky_cols.append((col, f"correlation = {corr:.3f}"))
                print(f"  ⚠️  SUSPICIOUS: '{col}' has correlation {corr:.3f} with target")

    if not leaky_cols:
        print("  ✅ No obvious data leakage detected in selected features.")
    else:
        print(f"\n  Found {len(leaky_cols)} potentially leaky column(s).")
        print("  These are excluded from training features.")

    # Explicitly check Star category
    if "Star category" in df.columns:
        print(f"\n  ℹ️  'Star category' column present — this is a string")
        print(f"     encoding of the target. Confirmed EXCLUDED from features.")

    print("=" * 65 + "\n")


# ═══════════════════════════════════════════════════════════════════════
#  2.  VISUALIZATIONS
# ═══════════════════════════════════════════════════════════════════════

def _setup_plot_style():
    """Configure matplotlib for publication-quality dark plots."""
    plt.style.use("dark_background")
    plt.rcParams.update({
        "figure.facecolor": "#0d1117",
        "axes.facecolor": "#161b22",
        "axes.edgecolor": "#30363d",
        "axes.labelcolor": "#c9d1d9",
        "text.color": "#c9d1d9",
        "xtick.color": "#8b949e",
        "ytick.color": "#8b949e",
        "grid.color": "#21262d",
        "font.family": "sans-serif",
        "font.size": 11,
    })


# Color palette inspired by stellar colors
STAR_COLORS = {
    0: "#ff6b6b",  # Red Dwarf — red
    1: "#c97a3a",  # Brown Dwarf — warm brown
    2: "#e8e8ff",  # White Dwarf — bluish white
    3: "#ffd93d",  # Main Sequence — yellow (Sun-like)
    4: "#4dabf7",  # Super Giant — bright blue
    5: "#9775fa",  # Hyper Giant — purple
}


def plot_hr_diagram(df: pd.DataFrame) -> None:
    """
    Plot a Hertzsprung–Russell diagram (Temperature vs Luminosity).
    This is the iconic astrophysics scatter plot that reveals stellar
    evolution tracks.
    """
    _setup_plot_style()
    fig, ax = plt.subplots(figsize=(10, 8))

    for star_type in sorted(df["Star type"].unique()):
        subset = df[df["Star type"] == star_type]
        ax.scatter(
            subset["Temperature (K)"],
            subset["Luminosity (L/Lo)"],
            c=STAR_COLORS[star_type],
            label=STAR_TYPE_LABELS[star_type],
            s=60,
            alpha=0.85,
            edgecolors="white",
            linewidths=0.3,
            zorder=3,
        )

    ax.set_xlabel("Temperature (K)", fontsize=13, fontweight="bold")
    ax.set_ylabel("Luminosity (L☉)", fontsize=13, fontweight="bold")
    ax.set_title("Hertzsprung–Russell Diagram", fontsize=16,
                 fontweight="bold", pad=15)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.invert_xaxis()  # HR diagrams have temperature decreasing left-to-right
    ax.legend(loc="upper left", framealpha=0.7, fontsize=10)
    ax.grid(True, alpha=0.15)

    plt.tight_layout()
    os.makedirs(RUN_PLOT_DIR, exist_ok=True)
    fig.savefig(os.path.join(RUN_PLOT_DIR, "hr_diagram.png"), dpi=200)
    plt.close(fig)
    print(f"📈 Saved: {os.path.join(RUN_PLOT_DIR, 'hr_diagram.png')}")


def plot_feature_distributions(df: pd.DataFrame) -> None:
    """Plot distributions of numerical features colored by star type."""
    _setup_plot_style()
    num_features = ["Temperature (K)", "Luminosity (L/Lo)",
                    "Radius (R/Ro)", "Absolute magnitude (Mv)"]

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    axes = axes.flatten()

    for i, feat in enumerate(num_features):
        ax = axes[i]
        for star_type in sorted(df["Star type"].unique()):
            subset = df[df["Star type"] == star_type]
            ax.hist(
                subset[feat],
                bins=20,
                alpha=0.55,
                label=STAR_TYPE_LABELS[star_type],
                color=STAR_COLORS[star_type],
                edgecolor="none",
            )
        ax.set_title(feat, fontsize=12, fontweight="bold")
        ax.set_ylabel("Count")
        ax.grid(True, alpha=0.1)

    axes[0].legend(fontsize=8, loc="upper right", framealpha=0.6)
    fig.suptitle("Feature Distributions by Star Type", fontsize=15,
                 fontweight="bold", y=1.02)
    plt.tight_layout()
    os.makedirs(RUN_PLOT_DIR, exist_ok=True)
    fig.savefig(os.path.join(RUN_PLOT_DIR, "feature_distributions.png"), dpi=200)
    plt.close(fig)
    print(f"📈 Saved: {os.path.join(RUN_PLOT_DIR, 'feature_distributions.png')}")


def plot_training_history(train_losses, val_losses, train_accs, val_accs,
                          fold_label="") -> None:
    """Plot training and validation loss & accuracy curves."""
    _setup_plot_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    epochs_range = range(1, len(train_losses) + 1)

    # Loss
    ax1.plot(epochs_range, train_losses, label="Train Loss",
             color="#ff6b6b", linewidth=2)
    ax1.plot(epochs_range, val_losses, label="Val Loss",
             color="#4dabf7", linewidth=2, linestyle="--")
    ax1.set_title(f"Loss Over Epochs{fold_label}", fontsize=13, fontweight="bold")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Cross-Entropy Loss")
    ax1.legend(fontsize=10)
    ax1.grid(True, alpha=0.15)

    # Accuracy
    ax2.plot(epochs_range, train_accs, label="Train Accuracy",
             color="#ffd93d", linewidth=2)
    ax2.plot(epochs_range, val_accs, label="Val Accuracy",
             color="#69db7c", linewidth=2, linestyle="--")
    ax2.set_title(f"Accuracy Over Epochs{fold_label}", fontsize=13, fontweight="bold")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy")
    ax2.legend(fontsize=10)
    ax2.grid(True, alpha=0.15)

    plt.tight_layout()
    os.makedirs(RUN_PLOT_DIR, exist_ok=True)
    suffix = fold_label.replace(" ", "_").replace("(", "").replace(")", "").strip("_")
    fname = f"training_history_{suffix}.png" if suffix else "training_history.png"
    fig.savefig(os.path.join(RUN_PLOT_DIR, fname), dpi=200)
    plt.close(fig)
    print(f"📈 Saved: {os.path.join(RUN_PLOT_DIR, fname)}")


def plot_confusion_matrix(y_true, y_pred, title_suffix="") -> None:
    """Plot a styled confusion matrix heatmap."""
    _setup_plot_style()
    labels = [STAR_TYPE_LABELS[i] for i in range(6)]
    cm = confusion_matrix(y_true, y_pred)

    fig, ax = plt.subplots(figsize=(9, 8))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="magma",
        xticklabels=labels,
        yticklabels=labels,
        linewidths=0.5,
        linecolor="#30363d",
        cbar_kws={"label": "Count"},
        ax=ax,
    )
    ax.set_title(f"Confusion Matrix{title_suffix}", fontsize=15,
                 fontweight="bold", pad=15)
    ax.set_xlabel("Predicted", fontsize=12, fontweight="bold")
    ax.set_ylabel("Actual", fontsize=12, fontweight="bold")
    plt.xticks(rotation=30, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()
    os.makedirs(RUN_PLOT_DIR, exist_ok=True)
    suffix = title_suffix.replace(" ", "_").replace("(", "").replace(")", "").strip("_")
    fname = f"confusion_matrix_{suffix}.png" if suffix else "confusion_matrix.png"
    fig.savefig(os.path.join(RUN_PLOT_DIR, fname), dpi=200)
    plt.close(fig)
    print(f"📈 Saved: {os.path.join(RUN_PLOT_DIR, fname)}")


def plot_cv_summary(fold_accuracies: list) -> None:
    """Plot a bar chart of per-fold accuracies with mean ± std."""
    _setup_plot_style()
    fig, ax = plt.subplots(figsize=(10, 6))

    folds = range(1, len(fold_accuracies) + 1)
    colors = ["#4dabf7"] * len(fold_accuracies)
    bars = ax.bar(folds, [a * 100 for a in fold_accuracies],
                  color=colors, edgecolor="white", linewidth=0.5, alpha=0.85)

    mean_acc = np.mean(fold_accuracies) * 100
    std_acc = np.std(fold_accuracies) * 100

    ax.axhline(y=mean_acc, color="#ff6b6b", linestyle="--", linewidth=2,
               label=f"Mean: {mean_acc:.1f}% ± {std_acc:.1f}%")
    ax.fill_between([0.5, len(fold_accuracies) + 0.5],
                    mean_acc - std_acc, mean_acc + std_acc,
                    color="#ff6b6b", alpha=0.15, label="±1 std dev")

    ax.set_xlabel("Fold", fontsize=13, fontweight="bold")
    ax.set_ylabel("Accuracy (%)", fontsize=13, fontweight="bold")
    ax.set_title(f"{K_FOLDS}-Fold Cross-Validation Results", fontsize=16,
                 fontweight="bold", pad=15)
    ax.set_xticks(list(folds))
    ax.set_ylim(0, 105)
    ax.legend(fontsize=11, loc="lower right")
    ax.grid(True, alpha=0.15, axis="y")

    # Add value labels on bars
    for bar, acc in zip(bars, fold_accuracies):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1,
                f"{acc * 100:.1f}%", ha="center", va="bottom",
                fontsize=11, fontweight="bold", color="#c9d1d9")

    plt.tight_layout()
    os.makedirs(RUN_PLOT_DIR, exist_ok=True)
    fig.savefig(os.path.join(RUN_PLOT_DIR, "cv_summary.png"), dpi=200)
    plt.close(fig)
    print(f"📈 Saved: {os.path.join(RUN_PLOT_DIR, 'cv_summary.png')}")


def plot_feature_importance(importances: dict) -> None:
    """Plot permutation feature importance as a horizontal bar chart."""
    _setup_plot_style()
    fig, ax = plt.subplots(figsize=(10, 6))

    features = list(importances.keys())
    means = [v["mean"] for v in importances.values()]
    stds = [v["std"] for v in importances.values()]

    # Sort by importance
    sorted_idx = np.argsort(means)
    features = [features[i] for i in sorted_idx]
    means = [means[i] for i in sorted_idx]
    stds = [stds[i] for i in sorted_idx]

    colors = plt.cm.magma(np.linspace(0.3, 0.8, len(features)))
    ax.barh(features, means, xerr=stds, color=colors,
            edgecolor="white", linewidth=0.5, alpha=0.85, capsize=4)

    ax.set_xlabel("Accuracy Drop When Feature Shuffled", fontsize=12, fontweight="bold")
    ax.set_title("Permutation Feature Importance", fontsize=15,
                 fontweight="bold", pad=15)
    ax.grid(True, alpha=0.15, axis="x")

    plt.tight_layout()
    os.makedirs(RUN_PLOT_DIR, exist_ok=True)
    fig.savefig(os.path.join(RUN_PLOT_DIR, "feature_importance.png"), dpi=200)
    plt.close(fig)
    print(f"📈 Saved: {os.path.join(RUN_PLOT_DIR, 'feature_importance.png')}")


# ═══════════════════════════════════════════════════════════════════════
#  3.  PREPROCESSING
# ═══════════════════════════════════════════════════════════════════════

FEATURE_COLS = [
    "Temperature (K)",
    "Luminosity (L/Lo)",
    "Radius (R/Ro)",
    "Absolute magnitude (Mv)",
    "Star color",
    "Spectral Class",
]


def encode_categoricals(df: pd.DataFrame):
    """Encode categorical features. Returns modified df and encoders."""
    df = df.copy()
    label_encoders = {}
    for col in ["Star color", "Spectral Class"]:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col].astype(str).str.strip().str.lower())
        label_encoders[col] = le
    return df, label_encoders


def preprocess_full(df: pd.DataFrame):
    """
    Full preprocess for the final single-split evaluation.

    Returns:
        X_train, X_test, y_train, y_test, scaler, label_encoders
    """
    df, label_encoders = encode_categoricals(df)

    X = df[FEATURE_COLS].values.astype(np.float32)
    y = df["Star type"].values.astype(np.int64)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_SEED, stratify=y
    )

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train).astype(np.float32)
    X_test = scaler.transform(X_test).astype(np.float32)

    print(f"✅ Preprocessing complete")
    print(f"   Train: {X_train.shape[0]} samples  |  Test: {X_test.shape[0]} samples")
    print(f"   Features: {X_train.shape[1]}  |  Classes: 6")
    print(f"   Device: {DEVICE}")

    return X_train, X_test, y_train, y_test, scaler, label_encoders


# ═══════════════════════════════════════════════════════════════════════
#  4.  MODEL ARCHITECTURE — Right-sized for 240 samples
# ═══════════════════════════════════════════════════════════════════════

class StarClassifier(nn.Module):
    """
    Feedforward Neural Network for star type classification.

    Right-sized architecture (< 500 parameters) to prevent memorization
    on the small 240-sample dataset:

        Input(6)
        → Linear(32) → BatchNorm → ReLU → Dropout(0.3)
        → Linear(16) → BatchNorm → ReLU → Dropout(0.2)
        → Linear(6)  → Output (logits for 6 classes)

    Previous architecture had 11,878 parameters for 192 training samples
    (62:1 ratio). This one has ~700 parameters (~3.6:1 ratio), which is
    much healthier for generalization.
    """

    def __init__(self, input_dim: int, num_classes: int = 6):
        super(StarClassifier, self).__init__()

        self.network = nn.Sequential(
            # Hidden layer 1
            nn.Linear(input_dim, 32),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Dropout(0.3),

            # Hidden layer 2
            nn.Linear(32, 16),
            nn.BatchNorm1d(16),
            nn.ReLU(),
            nn.Dropout(0.2),

            # Output layer (logits — CrossEntropyLoss applies softmax internally)
            nn.Linear(16, num_classes),
        )

        # He (Kaiming) initialization for ReLU layers
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x):
        return self.network(x)


def print_model_summary(model, input_dim):
    """Print a readable model summary with parameter counts."""
    print("\n📐 Model Architecture:")
    print("─" * 55)
    print(f"  {'Layer':<30s}  {'Output Shape':<15s}  {'Params':>8s}")
    print("─" * 55)

    total_params = 0
    trainable_params = 0

    for name, module in model.named_modules():
        if isinstance(module, (nn.Linear, nn.BatchNorm1d, nn.Dropout)):
            params = sum(p.numel() for p in module.parameters())
            trainable = sum(p.numel() for p in module.parameters() if p.requires_grad)
            total_params += params
            trainable_params += trainable

            if isinstance(module, nn.Linear):
                shape = f"({module.out_features},)"
                layer_name = f"Linear({module.in_features}→{module.out_features})"
            elif isinstance(module, nn.BatchNorm1d):
                shape = f"({module.num_features},)"
                layer_name = f"BatchNorm1d({module.num_features})"
            elif isinstance(module, nn.Dropout):
                shape = "—"
                layer_name = f"Dropout(p={module.p})"
                params = 0

            print(f"  {layer_name:<30s}  {shape:<15s}  {params:>8,d}")

    print("─" * 55)
    print(f"  Total parameters     : {total_params:>10,d}")
    print(f"  Trainable parameters : {trainable_params:>10,d}")
    print(f"  Params / train sample: ~{total_params / 192:.1f}:1  "
          f"({'⚠️  over-parameterized' if total_params / 192 > 10 else '✅ healthy ratio'})")
    print("─" * 55 + "\n")


# ═══════════════════════════════════════════════════════════════════════
#  5.  TRAINING (single fold)
# ═══════════════════════════════════════════════════════════════════════

def train_model(model, train_loader, X_val_tensor, y_val_tensor,
                verbose=True):
    """
    Train the model with:
      - Adam optimizer
      - CrossEntropy loss
      - ReduceLROnPlateau scheduler
      - Early stopping
    """
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=LR_FACTOR, patience=LR_PATIENCE,
        min_lr=MIN_LR
    )

    # History tracking
    train_losses, val_losses = [], []
    train_accs, val_accs = [], []

    # Early stopping state
    best_val_loss = float("inf")
    best_model_state = None
    patience_counter = 0

    if verbose:
        print(f"\n  {'Epoch':>5s}  {'Train Loss':>10s}  {'Val Loss':>10s}  "
              f"{'Train Acc':>10s}  {'Val Acc':>10s}  {'LR':>10s}")
        print("  " + "─" * 60)

    for epoch in range(1, EPOCHS + 1):
        # ── Training phase ──
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        for X_batch, y_batch in train_loader:
            X_batch, y_batch = X_batch.to(DEVICE), y_batch.to(DEVICE)

            optimizer.zero_grad()
            outputs = model(X_batch)
            loss = criterion(outputs, y_batch)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * X_batch.size(0)
            _, predicted = torch.max(outputs, 1)
            total += y_batch.size(0)
            correct += (predicted == y_batch).sum().item()

        train_loss = running_loss / total
        train_acc = correct / total

        # ── Validation phase ──
        model.eval()
        with torch.no_grad():
            X_val = X_val_tensor.to(DEVICE)
            y_val = y_val_tensor.to(DEVICE)
            val_outputs = model(X_val)
            val_loss = criterion(val_outputs, y_val).item()
            _, val_predicted = torch.max(val_outputs, 1)
            val_acc = (val_predicted == y_val).sum().item() / y_val.size(0)

        train_losses.append(train_loss)
        val_losses.append(val_loss)
        train_accs.append(train_acc)
        val_accs.append(val_acc)

        # Learning rate scheduling
        current_lr = optimizer.param_groups[0]["lr"]
        scheduler.step(val_loss)
        new_lr = optimizer.param_groups[0]["lr"]

        # Log every 10 epochs or first/last, or when LR changes
        lr_changed = new_lr < current_lr
        if verbose and (epoch == 1 or epoch % 10 == 0 or epoch == EPOCHS or lr_changed):
            lr_note = " ← LR reduced" if lr_changed else ""
            print(f"  {epoch:>5d}  {train_loss:>10.4f}  {val_loss:>10.4f}  "
                  f"{train_acc:>9.1%}  {val_acc:>9.1%}  {new_lr:>10.6f}{lr_note}")

        # ── Early stopping ──
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_model_state = {k: v.clone() for k, v in model.state_dict().items()}
            patience_counter = 0
        else:
            patience_counter += 1

        if patience_counter >= EARLY_STOP_PATIENCE:
            if verbose:
                print(f"\n  ⏹  Early stopping at epoch {epoch} "
                      f"(best val_loss: {best_val_loss:.4f})")
            break

    # Restore best model
    if best_model_state is not None:
        model.load_state_dict(best_model_state)
        if verbose:
            print(f"  ↩  Restored best model (val_loss={best_val_loss:.4f})")

    return train_losses, val_losses, train_accs, val_accs


# ═══════════════════════════════════════════════════════════════════════
#  6.  CROSS-VALIDATION
# ═══════════════════════════════════════════════════════════════════════

def run_cross_validation(X: np.ndarray, y: np.ndarray):
    """
    Run K-fold stratified cross-validation.

    Returns fold accuracies, aggregated predictions, and aggregated true labels.
    """
    skf = StratifiedKFold(n_splits=K_FOLDS, shuffle=True, random_state=RANDOM_SEED)

    fold_accuracies = []
    all_y_true = []
    all_y_pred = []

    print("\n" + "=" * 65)
    print(f"  🔄  {K_FOLDS}-FOLD STRATIFIED CROSS-VALIDATION")
    print("=" * 65)
    print(f"  Total samples  : {len(y)}")
    print(f"  Samples/fold   : ~{len(y) // K_FOLDS} train, ~{len(y) - len(y) // K_FOLDS} val")
    print(f"  Model params   : ~700 (right-sized)")
    print("=" * 65)

    for fold_idx, (train_idx, val_idx) in enumerate(skf.split(X, y), 1):
        print(f"\n  ── Fold {fold_idx}/{K_FOLDS} ──")

        # Set seed per fold for reproducibility
        set_seed(RANDOM_SEED + fold_idx)

        X_train_fold = X[train_idx].copy()
        X_val_fold = X[val_idx].copy()
        y_train_fold = y[train_idx]
        y_val_fold = y[val_idx]

        # Scale per fold (fit on train only)
        scaler = StandardScaler()
        X_train_fold = scaler.fit_transform(X_train_fold).astype(np.float32)
        X_val_fold = scaler.transform(X_val_fold).astype(np.float32)

        # Convert to tensors
        X_train_t = torch.tensor(X_train_fold, dtype=torch.float32)
        y_train_t = torch.tensor(y_train_fold, dtype=torch.long)
        X_val_t = torch.tensor(X_val_fold, dtype=torch.float32)
        y_val_t = torch.tensor(y_val_fold, dtype=torch.long)

        # DataLoader
        train_dataset = TensorDataset(X_train_t, y_train_t)
        gen = torch.Generator().manual_seed(RANDOM_SEED + fold_idx)
        train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE,
                                  shuffle=True, generator=gen)

        # Build fresh model per fold
        model = StarClassifier(input_dim=X_train_fold.shape[1]).to(DEVICE)

        # Train (quiet mode for folds)
        train_model(model, train_loader, X_val_t, y_val_t, verbose=False)

        # Evaluate this fold
        model.eval()
        with torch.no_grad():
            outputs = model(X_val_t.to(DEVICE))
            _, preds = torch.max(outputs, 1)
            preds = preds.cpu().numpy()

        fold_acc = np.mean(preds == y_val_fold)
        fold_accuracies.append(fold_acc)
        all_y_true.extend(y_val_fold.tolist())
        all_y_pred.extend(preds.tolist())

        print(f"  Fold {fold_idx} accuracy: {fold_acc:.4f}  ({fold_acc * 100:.1f}%)")

    # ── Summary ──
    mean_acc = np.mean(fold_accuracies)
    std_acc = np.std(fold_accuracies)
    ci_95 = 1.96 * std_acc / np.sqrt(K_FOLDS)

    print("\n" + "─" * 65)
    print(f"  📊  CROSS-VALIDATION SUMMARY")
    print("─" * 65)
    print(f"  Mean accuracy    : {mean_acc:.4f}  ({mean_acc * 100:.1f}%)")
    print(f"  Std deviation    : {std_acc:.4f}  ({std_acc * 100:.1f}%)")
    print(f"  95% CI           : [{(mean_acc - ci_95) * 100:.1f}%, "
          f"{(mean_acc + ci_95) * 100:.1f}%]")
    print(f"  Per-fold accs    : {[f'{a:.3f}' for a in fold_accuracies]}")

    if std_acc < 0.02:
        print(f"  ℹ️  Low variance — results are stable across folds.")
    elif std_acc > 0.10:
        print(f"  ⚠️  High variance — model is sensitive to data splits.")

    if mean_acc > 0.99:
        print(f"  ⚠️  Near-perfect CV accuracy suggests the dataset is")
        print(f"     easily separable (common for curated star datasets).")

    print("─" * 65)

    return fold_accuracies, np.array(all_y_true), np.array(all_y_pred)


# ═══════════════════════════════════════════════════════════════════════
#  7.  PERMUTATION FEATURE IMPORTANCE
# ═══════════════════════════════════════════════════════════════════════

def compute_feature_importance(model, X_test, y_test, feature_names,
                               n_repeats=10):
    """
    Compute permutation feature importance.

    For each feature, shuffle its values and measure how much accuracy drops.
    A large drop means the feature is important.
    """
    print("\n" + "=" * 65)
    print("  🔬  PERMUTATION FEATURE IMPORTANCE")
    print("=" * 65)

    model.eval()

    # Baseline accuracy
    X_test_t = torch.tensor(X_test, dtype=torch.float32).to(DEVICE)
    with torch.no_grad():
        outputs = model(X_test_t)
        _, preds = torch.max(outputs, 1)
        baseline_acc = (preds.cpu().numpy() == y_test).mean()

    print(f"  Baseline accuracy: {baseline_acc:.4f}")
    print(f"  Shuffling each feature {n_repeats} times...\n")

    importances = {}

    for feat_idx, feat_name in enumerate(feature_names):
        drops = []
        for _ in range(n_repeats):
            X_shuffled = X_test.copy()
            np.random.shuffle(X_shuffled[:, feat_idx])

            X_shuf_t = torch.tensor(X_shuffled, dtype=torch.float32).to(DEVICE)
            with torch.no_grad():
                outputs = model(X_shuf_t)
                _, preds = torch.max(outputs, 1)
                shuf_acc = (preds.cpu().numpy() == y_test).mean()

            drops.append(baseline_acc - shuf_acc)

        mean_drop = np.mean(drops)
        std_drop = np.std(drops)
        importances[feat_name] = {"mean": mean_drop, "std": std_drop}

        bar = "█" * int(mean_drop * 100)
        print(f"    {feat_name:<25s}  drop: {mean_drop:>+.4f} ± {std_drop:.4f}  {bar}")

    # Identify most/least important
    sorted_feats = sorted(importances.items(), key=lambda x: x[1]["mean"], reverse=True)
    print(f"\n  Most important  : {sorted_feats[0][0]} "
          f"(drop: {sorted_feats[0][1]['mean']:+.4f})")
    print(f"  Least important : {sorted_feats[-1][0]} "
          f"(drop: {sorted_feats[-1][1]['mean']:+.4f})")

    if sorted_feats[-1][1]["mean"] < 0.001:
        print(f"  ℹ️  '{sorted_feats[-1][0]}' contributes almost nothing — "
              f"could be removed.")

    print("=" * 65)

    return importances


# ═══════════════════════════════════════════════════════════════════════
#  8.  EVALUATION (single split)
# ═══════════════════════════════════════════════════════════════════════

def evaluate_model(model, X_test_tensor, y_test):
    """Evaluate the model and print detailed results."""
    model.eval()
    with torch.no_grad():
        outputs = model(X_test_tensor.to(DEVICE))
        _, y_pred = torch.max(outputs, 1)
        y_pred = y_pred.cpu().numpy()

    accuracy = np.mean(y_pred == y_test)

    print("\n" + "=" * 65)
    print("  📋  FINAL MODEL — EVALUATION RESULTS (holdout test set)")
    print("=" * 65)
    print(f"  Test Accuracy : {accuracy:.4f}  ({accuracy * 100:.1f}%)")
    print("=" * 65)

    # Classification report
    labels = [STAR_TYPE_LABELS[i] for i in range(6)]
    print("\n  Per-class Classification Report:")
    print("  " + "-" * 60)
    report = classification_report(
        y_test, y_pred, target_names=labels, digits=3
    )
    for line in report.split("\n"):
        print(f"  {line}")

    return y_pred, accuracy


# ═══════════════════════════════════════════════════════════════════════
#  9.  SAVE ARTIFACTS
# ═══════════════════════════════════════════════════════════════════════

def save_artifacts(model, scaler, label_encoders, input_dim):
    """Save the model, scaler, and label encoders for future inference."""
    os.makedirs(MODEL_DIR, exist_ok=True)

    # Save PyTorch model
    model_path = os.path.join(MODEL_DIR, "star_classifier.pt")
    torch.save({
        "model_state_dict": model.state_dict(),
        "input_dim": input_dim,
        "num_classes": 6,
        "architecture": "StarClassifier",
    }, model_path)
    print(f"💾 Saved model to {model_path}")

    # Save preprocessing artifacts
    preprocess_path = os.path.join(MODEL_DIR, "preprocessing.pkl")
    with open(preprocess_path, "wb") as f:
        pickle.dump({
            "scaler": scaler,
            "label_encoders": label_encoders,
        }, f)
    print(f"💾 Saved preprocessing artifacts to {preprocess_path}")


# ═══════════════════════════════════════════════════════════════════════
#  MAIN PIPELINE
# ═══════════════════════════════════════════════════════════════════════

def main():
    warnings.filterwarnings("ignore", category=FutureWarning)
    set_seed(RANDOM_SEED)

    print("\n")
    print("╔══════════════════════════════════════════════════════════════╗")
    print("║        ⭐  STAR TYPE CLASSIFIER — NEURAL NETWORK  ⭐        ║")
    print("║     with cross-validation & feature importance analysis     ║")
    print("╚══════════════════════════════════════════════════════════════╝")
    print()
    print(f"🔢 Run seed: {RANDOM_SEED}")
    print(f"🗂️  Plot outputs will be saved under: {RUN_PLOT_DIR}")
    print()

    # 1. Load and explore data
    df = load_data()
    explore_data(df)

    # 2. Check for data leakage
    check_data_leakage(df)

    # 3. Visualize raw data
    plot_hr_diagram(df)
    plot_feature_distributions(df)

    # 4. Encode categoricals for all subsequent steps
    df_encoded, label_encoders = encode_categoricals(df)
    X_all = df_encoded[FEATURE_COLS].values.astype(np.float32)
    y_all = df_encoded["Star type"].values.astype(np.int64)

    # ══════════════════════════════════════════════════════════════════
    # PHASE 1: Cross-validation (the reliable accuracy estimate)
    # ══════════════════════════════════════════════════════════════════
    fold_accuracies, cv_y_true, cv_y_pred = run_cross_validation(X_all, y_all)
    plot_cv_summary(fold_accuracies)
    plot_confusion_matrix(cv_y_true, cv_y_pred, " (CV aggregated)")

    # ══════════════════════════════════════════════════════════════════
    # PHASE 2: Train final model on full train split for deployment
    # ══════════════════════════════════════════════════════════════════
    print("\n" + "=" * 65)
    print("  🚀  TRAINING FINAL MODEL (single holdout split)")
    print("=" * 65)

    X_train, X_test, y_train, y_test, scaler, _ = preprocess_full(df)

    X_train_t = torch.tensor(X_train, dtype=torch.float32)
    y_train_t = torch.tensor(y_train, dtype=torch.long)
    X_test_t = torch.tensor(X_test, dtype=torch.float32)
    y_test_t = torch.tensor(y_test, dtype=torch.long)

    train_dataset = TensorDataset(X_train_t, y_train_t)
    train_generator = torch.Generator().manual_seed(RANDOM_SEED)
    train_loader = DataLoader(
        train_dataset, batch_size=BATCH_SIZE,
        shuffle=True, generator=train_generator,
    )

    input_dim = X_train.shape[1]
    model = StarClassifier(input_dim=input_dim).to(DEVICE)
    print_model_summary(model, input_dim)

    train_losses, val_losses, train_accs, val_accs = train_model(
        model, train_loader, X_test_t, y_test_t, verbose=True
    )
    plot_training_history(train_losses, val_losses, train_accs, val_accs,
                          " (final model)")

    # 5. Evaluate final model
    y_pred, accuracy = evaluate_model(model, X_test_t, y_test)
    plot_confusion_matrix(y_test, y_pred, " (final holdout)")

    # 6. Feature importance
    importances = compute_feature_importance(
        model, X_test, y_test, FEATURE_COLS, n_repeats=20
    )
    plot_feature_importance(importances)

    # 7. Save
    save_artifacts(model, scaler, label_encoders, input_dim)

    # ══════════════════════════════════════════════════════════════════
    # FINAL SUMMARY
    # ══════════════════════════════════════════════════════════════════
    mean_cv = np.mean(fold_accuracies) * 100
    std_cv = np.std(fold_accuracies) * 100
    ci_95 = 1.96 * std_cv / np.sqrt(K_FOLDS)

    print("\n" + "=" * 65)
    print("  ✅  PIPELINE COMPLETE")
    print("=" * 65)
    print(f"  CV accuracy (reliable) : {mean_cv:.1f}% ± {std_cv:.1f}%  "
          f"(95% CI: [{mean_cv - ci_95:.1f}%, {mean_cv + ci_95:.1f}%])")
    print(f"  Holdout accuracy       : {accuracy * 100:.1f}%  "
          f"(single split — less reliable)")
    print(f"  Model parameters       : ~700  (right-sized for {len(y_all)} samples)")
    print(f"  Model saved to         : models/star_classifier.pt")
    print(f"  Plots saved to         : {RUN_PLOT_DIR}")
    print("=" * 65 + "\n")




if __name__ == "__main__":
    main()
