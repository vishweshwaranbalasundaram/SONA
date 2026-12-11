
"""
EXPERIMENT 19
Wireless Channel Quality Prediction using PyTorch

Input: SNR, pilot gain, pilot phase sine and cosine
Output: Good / Moderate / Poor
"""

import os
import random
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.nn as nn

from torch.utils.data import TensorDataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
)

# --------------------------------------------------
# 1. CONFIGURATION
# --------------------------------------------------

SEED = 42
BATCH_SIZE = 256
EPOCHS = 40
LEARNING_RATE = 0.001
PATIENCE = 7

DATA_PATH = "outputs/wireless_channel_engineered.csv"
OUTPUT_DIR = "outputs"

os.makedirs(OUTPUT_DIR, exist_ok=True)

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("=" * 65)
print("EXPERIMENT 19: PYTORCH WIRELESS NEURAL NETWORK")
print("=" * 65)

print("\nPyTorch:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())
print("Device:", device)

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))

# --------------------------------------------------
# 2. LOAD DATASET
# --------------------------------------------------

df = pd.read_csv(DATA_PATH)

feature_columns = [
    "snr_db",
    "pilot_gain_db",
    "pilot_phase_sin",
    "pilot_phase_cos",
]

label_mapping = {
    "Good": 0,
    "Moderate": 1,
    "Poor": 2,
}

X = df[feature_columns].to_numpy(dtype=np.float32)
y = df["quality_label"].map(label_mapping).to_numpy(
    dtype=np.int64
)

if np.isnan(X).any():
    raise ValueError("Input features contain missing values.")

if np.isnan(y).any():
    raise ValueError("Unknown or missing target labels.")

print("\nDataset shape:", X.shape)
print("Number of classes:", len(label_mapping))

# --------------------------------------------------
# 3. TRAIN / VALIDATION / TEST SPLIT
# --------------------------------------------------

# Keep the test set completely separate.
X_train_full, X_test, y_train_full, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=SEED,
    stratify=y,
)

# Split the remaining training data into train and validation.
X_train, X_val, y_train, y_val = train_test_split(
    X_train_full,
    y_train_full,
    test_size=0.20,
    random_state=SEED,
    stratify=y_train_full,
)

print("\nTraining samples:", len(X_train))
print("Validation samples:", len(X_val))
print("Testing samples:", len(X_test))

# --------------------------------------------------
# 4. FEATURE STANDARDIZATION
# --------------------------------------------------

# Fit ONLY on training data to prevent data leakage.
scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_val = scaler.transform(X_val)
X_test = scaler.transform(X_test)

# --------------------------------------------------
# 5. CONVERT TO PYTORCH TENSORS
# --------------------------------------------------

X_train_tensor = torch.tensor(X_train, dtype=torch.float32)
y_train_tensor = torch.tensor(y_train, dtype=torch.long)

X_val_tensor = torch.tensor(X_val, dtype=torch.float32)
y_val_tensor = torch.tensor(y_val, dtype=torch.long)

X_test_tensor = torch.tensor(X_test, dtype=torch.float32)
y_test_tensor = torch.tensor(y_test, dtype=torch.long)

train_dataset = TensorDataset(
    X_train_tensor,
    y_train_tensor,
)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0,
)

# --------------------------------------------------
# 6. BUILD NEURAL NETWORK
# --------------------------------------------------

class WirelessQualityNet(nn.Module):

    def __init__(self):
        super().__init__()

        self.network = nn.Sequential(

            nn.Linear(4, 64),
            nn.ReLU(),

            nn.Linear(64, 32),
            nn.ReLU(),

            nn.Linear(32, 3),
        )

    def forward(self, x):
        return self.network(x)


model = WirelessQualityNet().to(device)

print("\nNEURAL NETWORK ARCHITECTURE")
print(model)

# --------------------------------------------------
# 7. LOSS FUNCTION AND OPTIMIZER
# --------------------------------------------------

# Give more importance to underrepresented classes.
class_counts = np.bincount(y_train, minlength=3)

class_weights = len(y_train) / (
    3.0 * class_counts
)

class_weights_tensor = torch.tensor(
    class_weights,
    dtype=torch.float32,
    device=device,
)

criterion = nn.CrossEntropyLoss(
    weight=class_weights_tensor
)

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE,
)

# --------------------------------------------------
# 8. TRAINING HISTORY
# --------------------------------------------------

history = {
    "train_loss": [],
    "val_loss": [],
    "val_accuracy": [],
    "val_macro_f1": [],
}

best_val_f1 = -1.0
best_epoch = 0
epochs_without_improvement = 0

best_model_path = os.path.join(
    OUTPUT_DIR,
    "wireless_neural_network.pth",
)

# --------------------------------------------------
# 9. TRAINING LOOP
# --------------------------------------------------

print("\nSTARTING TRAINING")
print("-" * 65)

for epoch in range(EPOCHS):

    model.train()

    total_train_loss = 0.0

    for batch_X, batch_y in train_loader:

        batch_X = batch_X.to(device)
        batch_y = batch_y.to(device)

        # Clear previous gradients.
        optimizer.zero_grad()

        # Forward propagation.
        outputs = model(batch_X)

        # Calculate prediction error.
        loss = criterion(outputs, batch_y)

        # Backpropagation.
        loss.backward()

        # Update network weights.
        optimizer.step()

        total_train_loss += (
            loss.item() * len(batch_X)
        )

    train_loss = total_train_loss / len(train_dataset)

    # --------------------------------------------------
    # VALIDATION
    # --------------------------------------------------

    model.eval()

    with torch.no_grad():

        val_outputs = model(
            X_val_tensor.to(device)
        )

        val_loss = criterion(
            val_outputs,
            y_val_tensor.to(device),
        ).item()

        val_predictions = (
            val_outputs.argmax(dim=1)
            .cpu()
            .numpy()
        )

    val_accuracy = accuracy_score(
        y_val,
        val_predictions,
    )

    val_macro_f1 = f1_score(
        y_val,
        val_predictions,
        average="macro",
        zero_division=0,
    )

    history["train_loss"].append(train_loss)
    history["val_loss"].append(val_loss)
    history["val_accuracy"].append(val_accuracy)
    history["val_macro_f1"].append(val_macro_f1)

    print(
        f"Epoch {epoch + 1:02d}/{EPOCHS} | "
        f"Train Loss: {train_loss:.4f} | "
        f"Val Loss: {val_loss:.4f} | "
        f"Val Accuracy: {val_accuracy:.4f} | "
        f"Val Macro F1: {val_macro_f1:.4f}"
    )

    # Save the model with the best validation macro F1.
    if val_macro_f1 > best_val_f1:

        best_val_f1 = val_macro_f1
        best_epoch = epoch + 1

        torch.save(
            model.state_dict(),
            best_model_path,
        )

        epochs_without_improvement = 0

    else:
        epochs_without_improvement += 1

    # Early stopping.
    if epochs_without_improvement >= PATIENCE:
        print("\nEarly stopping triggered.")
        break

print("\nBest epoch:", best_epoch)
print("Best validation macro F1:", f"{best_val_f1:.4f}")

# --------------------------------------------------
# 10. LOAD BEST MODEL
# --------------------------------------------------

model.load_state_dict(
    torch.load(
        best_model_path,
        map_location=device,
        weights_only=True,
    )
)

model.eval()

# --------------------------------------------------
# 11. FINAL TEST EVALUATION
# --------------------------------------------------

with torch.no_grad():

    test_outputs = model(
        X_test_tensor.to(device)
    )

    test_predictions = (
        test_outputs.argmax(dim=1)
        .cpu()
        .numpy()
    )

test_accuracy = accuracy_score(
    y_test,
    test_predictions,
)

test_macro_f1 = f1_score(
    y_test,
    test_predictions,
    average="macro",
    zero_division=0,
)

print("\nFINAL TEST RESULTS")
print("-" * 65)

print("Test Accuracy:", f"{test_accuracy:.4f}")
print("Test Macro F1:", f"{test_macro_f1:.4f}")

print("\nCLASSIFICATION REPORT")

print(
    classification_report(
        y_test,
        test_predictions,
        labels=[0, 1, 2],
        target_names=["Good", "Moderate", "Poor"],
        zero_division=0,
    )
)

# --------------------------------------------------
# 12. CONFUSION MATRIX
# --------------------------------------------------

cm = confusion_matrix(
    y_test,
    test_predictions,
    labels=[0, 1, 2],
)

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["Good", "Moderate", "Poor"],
)

fig, ax = plt.subplots(figsize=(7, 6))

display.plot(
    ax=ax,
    cmap="Blues",
    colorbar=False,
)

ax.set_title("PyTorch Wireless Quality Prediction")

plt.tight_layout()

plt.savefig(
    os.path.join(
        OUTPUT_DIR,
        "wireless_neural_network_confusion_matrix.png",
    ),
    dpi=200,
)

plt.close()

# --------------------------------------------------
# 13. TRAINING CURVES
# --------------------------------------------------

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

axes[0].plot(
    history["train_loss"],
    label="Training Loss",
)

axes[0].plot(
    history["val_loss"],
    label="Validation Loss",
)

axes[0].set_title("Loss During Training")
axes[0].set_xlabel("Epoch")
axes[0].set_ylabel("Loss")
axes[0].legend()
axes[0].grid(True)

axes[1].plot(
    history["val_accuracy"],
    label="Validation Accuracy",
)

axes[1].plot(
    history["val_macro_f1"],
    label="Validation Macro F1",
)

axes[1].set_title("Validation Performance")
axes[1].set_xlabel("Epoch")
axes[1].set_ylabel("Score")
axes[1].legend()
axes[1].grid(True)

plt.tight_layout()

plt.savefig(
    os.path.join(
        OUTPUT_DIR,
        "wireless_neural_network_training.png",
    ),
    dpi=200,
)

plt.close()

# --------------------------------------------------
# 14. SAVE SCALER AND TRAINING HISTORY
# --------------------------------------------------

joblib.dump(
    scaler,
    os.path.join(
        OUTPUT_DIR,
        "wireless_feature_scaler.joblib",
    ),
)

pd.DataFrame(history).to_csv(
    os.path.join(
        OUTPUT_DIR,
        "wireless_neural_network_history.csv",
    ),
    index=False,
)

# --------------------------------------------------
# 15. FINAL SUMMARY
# --------------------------------------------------

print("\nGENERATED FILES")
print("- outputs/wireless_neural_network.pth")
print("- outputs/wireless_feature_scaler.joblib")
print("- outputs/wireless_neural_network_confusion_matrix.png")
print("- outputs/wireless_neural_network_training.png")
print("- outputs/wireless_neural_network_history.csv")

print("\nEXPERIMENT 19 COMPLETED!")
print("=" * 65)
