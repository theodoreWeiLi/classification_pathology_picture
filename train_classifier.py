"""
Prostate Cancer Patch Classification using Transfer Learning
============================================================
NUS PHM5009 Course Mini Project

This script trains a deep learning model to classify H&E-stained prostate 
histology patches into 5 categories: Stroma, Normal, G3, G4, G5.

Key Learning Points:
1. Transfer Learning: Using pre-trained ImageNet weights as starting point
2. Data Augmentation: Artificially increasing dataset diversity
3. Class Imbalance Handling: Using weighted loss function
4. Apple Silicon (M4 Pro) Optimization: Using MPS (Metal) acceleration

Author: PHM5009 Student
Date: 2026
"""

# ============================================================================
# SECTION 1: IMPORTS
# ============================================================================
# These are the essential libraries for deep learning with PyTorch

import os
import time
import argparse
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from pathlib import Path
from collections import Counter

# PyTorch - the deep learning framework we'll use
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, ConcatDataset

# torchvision - provides pre-trained models and image transformations
import torchvision
from torchvision import transforms, models

# scikit-learn - for evaluation metrics
from sklearn.metrics import (
    classification_report, 
    confusion_matrix, 
    accuracy_score,
    f1_score
)
import seaborn as sns

# ============================================================================
# SECTION 2: CONFIGURATION
# ============================================================================
# All hyperparameters and settings are defined here for easy modification

class Config:
    """
    Configuration class containing all hyperparameters.
    
    LEARNING POINT: Centralizing hyperparameters makes it easy to:
    1. Understand what can be tuned
    2. Run experiments with different settings
    3. Reproduce results
    """
    
    # Paths - adjust if your data is in a different location
    BASE_DIR = Path(__file__).parent
    DATA_ROOT = BASE_DIR / "Data"
    SETA_DIR = DATA_ROOT / "SetA"
    SETB_DIR = DATA_ROOT / "SetB"
    SETA_TRAIN_DIR = SETA_DIR / "251_Train_A"
    SETA_TEST_DIR = SETA_DIR / "251_Test_A"
    SETB_TRAIN_DIR = SETB_DIR / "251_Train_B"
    SETB_TEST_DIR = SETB_DIR / "251_Test_B"
    OUTPUT_DIR = Path(__file__).parent / "outputs"
    
    # Class names in alphabetical order (how ImageFolder will load them)
    CLASSES = ['G3', 'G4', 'G5', 'Normal', 'Stroma']
    NUM_CLASSES = 5
    
    # Model architecture
    # ResNet18 is chosen because:
    # - It's small enough to train quickly
    # - It's deep enough to learn complex patterns
    # - It has excellent pre-trained weights from ImageNet
    MODEL_NAME = 'resnet18'
    PRETRAINED = True  # Use ImageNet pre-trained weights
    
    # Training hyperparameters
    # LEARNING POINT: These are the knobs you turn to improve performance
    BATCH_SIZE = 32       # Number of images processed together
    NUM_EPOCHS = 20       # Number of complete passes through the dataset
    LEARNING_RATE = 0.001 # How fast the model learns (smaller = more stable)
    WEIGHT_DECAY = 1e-4   # L2 regularization to prevent overfitting
    
    # Input image settings
    # ResNet expects 224x224 images, so we'll resize
    IMAGE_SIZE = 224
    
    # Device selection for M4 Pro optimization
    # MPS = Metal Performance Shaders (Apple's GPU acceleration)
    @staticmethod
    def get_device():
        """
        LEARNING POINT: Device selection priority:
        1. MPS (Apple Silicon GPU) - fastest on Mac
        2. CUDA (NVIDIA GPU) - fastest on PC
        3. CPU - slowest but always available
        """
        if torch.backends.mps.is_available():
            print("✓ Using MPS (Apple Silicon) acceleration")
            return torch.device("mps")
        elif torch.cuda.is_available():
            print("✓ Using CUDA (NVIDIA GPU) acceleration")
            return torch.device("cuda")
        else:
            print("⚠ Using CPU (slower)")
            return torch.device("cpu")
    
    # Random seed for reproducibility
    SEED = 42


# ============================================================================
# SECTION 3: DATA LOADING AND AUGMENTATION
# ============================================================================

def get_transforms():
    """
    Create data transformation pipelines.
    
    LEARNING POINT: Data Augmentation
    ================================
    Data augmentation artificially increases dataset diversity by applying
    random transformations to images during training. This helps:
    1. Prevent overfitting (model memorizing training data)
    2. Improve generalization to unseen images
    3. Address class imbalance (effectively more samples for rare classes)
    
    For histology images, we use:
    - Random horizontal/vertical flips (tissue orientation doesn't matter)
    - Random rotation (pathologists can view slides at any angle)
    - Color jitter (slight staining variations exist between slides)
    
    We DON'T use:
    - Random cropping (might lose important structures)
    - Extreme color changes (could change diagnostic features)
    """
    
    # ImageNet normalization values
    # LEARNING POINT: Pre-trained models expect inputs normalized to these values
    # because they were trained on ImageNet with this normalization
    imagenet_mean = [0.485, 0.456, 0.406]
    imagenet_std = [0.229, 0.224, 0.225]
    
    # Training transforms with augmentation
    train_transform = transforms.Compose([
        transforms.Resize((Config.IMAGE_SIZE, Config.IMAGE_SIZE)),
        transforms.RandomHorizontalFlip(p=0.5),  # 50% chance to flip horizontally
        transforms.RandomVerticalFlip(p=0.5),    # 50% chance to flip vertically
        transforms.RandomRotation(degrees=90),   # Random rotation up to 90°
        transforms.ColorJitter(
            brightness=0.2,  # Slight brightness variation
            contrast=0.2,    # Slight contrast variation
            saturation=0.2,  # Slight saturation variation
            hue=0.1          # Very slight hue variation
        ),
        transforms.ToTensor(),  # Convert PIL Image to PyTorch tensor [0, 1]
        transforms.Normalize(mean=imagenet_mean, std=imagenet_std)
    ])
    
    # Test transforms (NO augmentation - we want consistent evaluation)
    test_transform = transforms.Compose([
        transforms.Resize((Config.IMAGE_SIZE, Config.IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=imagenet_mean, std=imagenet_std)
    ])
    
    return train_transform, test_transform


class HistologyDataset(Dataset):
    """
    Custom PyTorch Dataset for loading histology patches.
    
    LEARNING POINT: PyTorch Dataset
    ===============================
    A Dataset tells PyTorch:
    1. How many samples you have (__len__)
    2. How to get sample i (__getitem__)
    
    We use a custom Dataset instead of ImageFolder because:
    - TIF files need special handling
    - We can add custom preprocessing if needed
    """
    
    def __init__(self, root_dir, transform=None):
        """
        Args:
            root_dir: Path to directory with class subfolders
            transform: Optional transform to apply to images
        """
        self.root_dir = Path(root_dir)
        self.transform = transform
        self.classes = sorted([d.name for d in self.root_dir.iterdir() if d.is_dir()])
        self.class_to_idx = {cls: idx for idx, cls in enumerate(self.classes)}
        
        # Collect all image paths and their labels
        self.samples = []
        for cls_name in self.classes:
            cls_dir = self.root_dir / cls_name
            for img_path in cls_dir.glob("*.tif"):
                self.samples.append((img_path, self.class_to_idx[cls_name]))
        
        print(f"  Found {len(self.samples)} images in {len(self.classes)} classes")
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        
        # Load image and convert to RGB
        # TIF files can have different modes, so we ensure RGB
        image = Image.open(img_path).convert('RGB')
        
        if self.transform:
            image = self.transform(image)
        
        return image, label
    
    def get_class_counts(self):
        """Return count of samples per class for computing weights."""
        counts = Counter([label for _, label in self.samples])
        return [counts[i] for i in range(len(self.classes))]


def parse_args():
    """Parse command-line args for controlled dataset composition experiments."""
    parser = argparse.ArgumentParser(
        description="Train prostate patch classifier with configurable dataset composition."
    )
    parser.add_argument(
        "--train-mode",
        choices=["seta", "setb", "combined"],
        default="seta",
        help="Training dataset: SetA only, SetB only, or SetA+SetB combined.",
    )
    parser.add_argument(
        "--eval-set",
        choices=["seta", "setb"],
        default="seta",
        help="Validation/test split used during training for model selection.",
    )
    parser.add_argument(
        "--run-name",
        default="",
        help="Optional suffix appended to output folder name.",
    )
    return parser.parse_args()


def get_eval_dir(eval_set):
    """Resolve evaluation directory from CLI option."""
    if eval_set == "seta":
        return Config.SETA_TEST_DIR
    if eval_set == "setb":
        return Config.SETB_TEST_DIR
    raise ValueError(f"Unsupported eval_set: {eval_set}")


def build_train_dataset(train_mode, train_transform):
    """Build training dataset for requested mode and return component names."""
    if train_mode == "seta":
        dataset = HistologyDataset(Config.SETA_TRAIN_DIR, transform=train_transform)
        return dataset, ["SetA"]

    if train_mode == "setb":
        dataset = HistologyDataset(Config.SETB_TRAIN_DIR, transform=train_transform)
        return dataset, ["SetB"]

    if train_mode == "combined":
        dataset_a = HistologyDataset(Config.SETA_TRAIN_DIR, transform=train_transform)
        dataset_b = HistologyDataset(Config.SETB_TRAIN_DIR, transform=train_transform)
        return ConcatDataset([dataset_a, dataset_b]), ["SetA", "SetB"]

    raise ValueError(f"Unsupported train_mode: {train_mode}")


def get_class_counts_for_dataset(dataset):
    """Return class counts for either HistologyDataset or ConcatDataset."""
    if isinstance(dataset, HistologyDataset):
        return dataset.get_class_counts()

    if isinstance(dataset, ConcatDataset):
        merged_counts = [0] * Config.NUM_CLASSES
        for child in dataset.datasets:
            child_counts = child.get_class_counts()
            merged_counts = [a + b for a, b in zip(merged_counts, child_counts)]
        return merged_counts

    raise TypeError(f"Unsupported dataset type for class counts: {type(dataset)}")


def ensure_required_dirs(train_mode, eval_set):
    """Fail fast if expected dataset folders are missing."""
    required_dirs = [get_eval_dir(eval_set)]

    if train_mode in ["seta", "combined"]:
        required_dirs.append(Config.SETA_TRAIN_DIR)
    if train_mode in ["setb", "combined"]:
        required_dirs.append(Config.SETB_TRAIN_DIR)

    for directory in required_dirs:
        if not directory.exists():
            raise FileNotFoundError(f"Required dataset folder not found: {directory}")


def get_output_dir(train_mode, eval_set, run_name):
    """Create isolated output folder to avoid overwriting baseline artifacts."""
    tag = f"train-{train_mode}_eval-{eval_set}"
    if run_name:
        tag = f"{tag}_{run_name}"
    out_dir = Config.OUTPUT_DIR / tag
    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir


def compute_class_weights(class_counts, device):
    """
    Compute balanced class weights for handling imbalanced dataset.
    
    LEARNING POINT: Class Imbalance
    ==============================
    Our dataset has 800 images for most classes but only 500 for G5.
    This imbalance can cause the model to:
    1. Ignore the minority class (G5)
    2. Achieve high accuracy by just predicting majority classes
    
    Solution: Weight the loss function so that errors on minority classes
    count more. If G5 has fewer samples, its weight should be higher.
    
    Formula: weight[class] = total_samples / (num_classes * class_count)
    """
    total = sum(class_counts)
    num_classes = len(class_counts)
    weights = [total / (num_classes * count) for count in class_counts]
    
    print(f"\n  Class counts: {dict(zip(Config.CLASSES, class_counts))}")
    print(f"  Class weights: {dict(zip(Config.CLASSES, [f'{w:.3f}' for w in weights]))}")
    
    return torch.tensor(weights, dtype=torch.float32).to(device)


# ============================================================================
# SECTION 4: MODEL ARCHITECTURE
# ============================================================================

def create_model(num_classes, pretrained=True):
    """
    Create a ResNet18 model with a custom classification head.
    
    LEARNING POINT: Transfer Learning
    =================================
    Instead of training a CNN from scratch (which requires millions of images),
    we use a model pre-trained on ImageNet (14 million images, 1000 classes).
    
    The pre-trained model has already learned to:
    - Detect edges, textures, shapes (early layers)
    - Recognize complex patterns (middle layers)
    - Identify high-level features (later layers)
    
    We just need to:
    1. Replace the final classification layer (1000 → 5 classes)
    2. Fine-tune the model on our specific task
    
    This typically achieves 90%+ accuracy even with small datasets!
    """
    
    # Load pre-trained ResNet18
    if pretrained:
        print("  Loading ResNet18 with ImageNet pre-trained weights...")
        weights = models.ResNet18_Weights.IMAGENET1K_V1
        model = models.resnet18(weights=weights)
    else:
        print("  Loading ResNet18 without pre-trained weights...")
        model = models.resnet18(weights=None)
    
    # Replace the final fully connected layer
    # Original: fc(512 → 1000) for ImageNet
    # New: fc(512 → 5) for our 5 classes
    num_features = model.fc.in_features
    model.fc = nn.Linear(num_features, num_classes)
    
    print(f"  Modified final layer: {num_features} → {num_classes} classes")
    
    return model


# ============================================================================
# SECTION 5: TRAINING LOOP
# ============================================================================

def train_one_epoch(model, dataloader, criterion, optimizer, device, epoch):
    """
    Train the model for one epoch.
    
    LEARNING POINT: Training Loop Components
    ========================================
    1. Forward pass: model(inputs) → get predictions
    2. Loss calculation: criterion(predictions, labels) → get error
    3. Backward pass: loss.backward() → compute gradients
    4. Optimizer step: optimizer.step() → update weights
    
    We also track:
    - Running loss: average loss over batches
    - Running accuracy: percentage of correct predictions
    """
    model.train()  # Set model to training mode (enables dropout, batch norm)
    
    running_loss = 0.0
    running_correct = 0
    total_samples = 0
    
    for batch_idx, (inputs, labels) in enumerate(dataloader):
        # Move data to device (CPU/GPU/MPS)
        inputs = inputs.to(device)
        labels = labels.to(device)
        
        # Zero the gradients (PyTorch accumulates gradients by default)
        optimizer.zero_grad()
        
        # Forward pass
        outputs = model(inputs)
        
        # Calculate loss
        loss = criterion(outputs, labels)
        
        # Backward pass (compute gradients)
        loss.backward()
        
        # Update weights
        optimizer.step()
        
        # Track statistics
        running_loss += loss.item() * inputs.size(0)
        _, predicted = torch.max(outputs, 1)
        running_correct += (predicted == labels).sum().item()
        total_samples += labels.size(0)
        
        # Print progress every 20 batches
        if (batch_idx + 1) % 20 == 0:
            print(f"    Batch {batch_idx + 1}/{len(dataloader)}, "
                  f"Loss: {loss.item():.4f}")
    
    epoch_loss = running_loss / total_samples
    epoch_acc = running_correct / total_samples
    
    return epoch_loss, epoch_acc


def validate(model, dataloader, criterion, device):
    """
    Evaluate the model on validation/test data.
    
    LEARNING POINT: Evaluation Mode
    ===============================
    During evaluation:
    - model.eval() disables dropout and uses running stats for batch norm
    - torch.no_grad() disables gradient computation (saves memory)
    - We don't update model weights
    """
    model.eval()
    
    running_loss = 0.0
    running_correct = 0
    total_samples = 0
    
    all_predictions = []
    all_labels = []
    
    with torch.no_grad():
        for inputs, labels in dataloader:
            inputs = inputs.to(device)
            labels = labels.to(device)
            
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            
            running_loss += loss.item() * inputs.size(0)
            _, predicted = torch.max(outputs, 1)
            running_correct += (predicted == labels).sum().item()
            total_samples += labels.size(0)
            
            all_predictions.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    
    epoch_loss = running_loss / total_samples
    epoch_acc = running_correct / total_samples
    
    return epoch_loss, epoch_acc, all_predictions, all_labels


# ============================================================================
# SECTION 6: VISUALIZATION AND METRICS
# ============================================================================

def plot_training_history(train_losses, train_accs, val_losses, val_accs, output_dir):
    """
    Plot training and validation curves.
    
    LEARNING POINT: Monitoring Training
    ===================================
    These plots help diagnose:
    1. Overfitting: validation loss increases while training loss decreases
    2. Underfitting: both losses remain high
    3. Good fit: both losses decrease and converge
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    epochs = range(1, len(train_losses) + 1)
    
    # Loss plot
    axes[0].plot(epochs, train_losses, 'b-', label='Training Loss', linewidth=2)
    axes[0].plot(epochs, val_losses, 'r-', label='Validation Loss', linewidth=2)
    axes[0].set_xlabel('Epoch', fontsize=12)
    axes[0].set_ylabel('Loss', fontsize=12)
    axes[0].set_title('Training and Validation Loss', fontsize=14)
    axes[0].legend(fontsize=10)
    axes[0].grid(True, alpha=0.3)
    
    # Accuracy plot
    axes[1].plot(epochs, train_accs, 'b-', label='Training Accuracy', linewidth=2)
    axes[1].plot(epochs, val_accs, 'r-', label='Validation Accuracy', linewidth=2)
    axes[1].set_xlabel('Epoch', fontsize=12)
    axes[1].set_ylabel('Accuracy', fontsize=12)
    axes[1].set_title('Training and Validation Accuracy', fontsize=14)
    axes[1].legend(fontsize=10)
    axes[1].grid(True, alpha=0.3)
    axes[1].set_ylim([0, 1])
    
    plt.tight_layout()
    plt.savefig(output_dir / 'training_curves.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f"\n✓ Training curves saved to {output_dir / 'training_curves.png'}")


def plot_confusion_matrix(y_true, y_pred, classes, output_dir):
    """
    Plot a confusion matrix showing classification results.
    
    LEARNING POINT: Confusion Matrix
    ================================
    A confusion matrix shows:
    - Diagonal: correctly classified samples
    - Off-diagonal: misclassifications
    
    Common patterns:
    - Similar classes often get confused (e.g., G3 vs G4)
    - Imbalanced classes may have low recall
    """
    cm = confusion_matrix(y_true, y_pred)
    
    # Normalize for better visualization
    cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Raw counts
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=classes, yticklabels=classes, ax=axes[0])
    axes[0].set_xlabel('Predicted', fontsize=12)
    axes[0].set_ylabel('True', fontsize=12)
    axes[0].set_title('Confusion Matrix (Counts)', fontsize=14)
    
    # Normalized
    sns.heatmap(cm_normalized, annot=True, fmt='.2f', cmap='Blues',
                xticklabels=classes, yticklabels=classes, ax=axes[1])
    axes[1].set_xlabel('Predicted', fontsize=12)
    axes[1].set_ylabel('True', fontsize=12)
    axes[1].set_title('Confusion Matrix (Normalized)', fontsize=14)
    
    plt.tight_layout()
    plt.savefig(output_dir / 'confusion_matrix.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f"✓ Confusion matrix saved to {output_dir / 'confusion_matrix.png'}")


def print_classification_report(y_true, y_pred, classes, output_dir):
    """
    Print and save detailed classification metrics.
    
    LEARNING POINT: Evaluation Metrics
    ==================================
    - Precision: Of all predicted positives, how many are correct?
    - Recall: Of all actual positives, how many did we find?
    - F1-Score: Harmonic mean of precision and recall
    - Support: Number of samples per class
    
    For imbalanced datasets, look at:
    - Macro average: treats all classes equally
    - Weighted average: weights by class support
    """
    report = classification_report(y_true, y_pred, target_names=classes)
    
    print("\n" + "=" * 60)
    print("CLASSIFICATION REPORT")
    print("=" * 60)
    print(report)
    
    # Save to file
    with open(output_dir / 'classification_report.txt', 'w') as f:
        f.write("Classification Report\n")
        f.write("=" * 60 + "\n")
        f.write(report)
    
    print(f"✓ Classification report saved to {output_dir / 'classification_report.txt'}")
    
    return report


# ============================================================================
# SECTION 7: MAIN TRAINING SCRIPT
# ============================================================================

def main():
    """
    Main function to orchestrate training and evaluation.
    """
    args = parse_args()

    print("=" * 70)
    print("PROSTATE CANCER PATCH CLASSIFICATION")
    print("NUS PHM5009 Mini Project - Transfer Learning with ResNet18")
    print("=" * 70)

    # Set random seeds for reproducibility
    torch.manual_seed(Config.SEED)
    np.random.seed(Config.SEED)
    
    # Validate folders before allocating model/device resources
    ensure_required_dirs(args.train_mode, args.eval_set)

    # Create output directory for this run
    output_dir = get_output_dir(args.train_mode, args.eval_set, args.run_name)
    
    # Get device
    print("\n[1/6] Setting up device...")
    device = Config.get_device()
    
    # Load data
    print("\n[2/6] Loading datasets...")
    train_transform, test_transform = get_transforms()
    use_pin_memory = device.type != "mps"
    
    print(f"  Training mode: {args.train_mode}")
    print(f"  Evaluation split: {args.eval_set}")

    print("  Loading training data...")
    train_dataset, train_components = build_train_dataset(args.train_mode, train_transform)
    print(f"  Training sources: {', '.join(train_components)}")
    
    print("  Loading test data...")
    eval_dir = get_eval_dir(args.eval_set)
    test_dataset = HistologyDataset(eval_dir, transform=test_transform)
    
    # Create data loaders
    train_loader = DataLoader(
        train_dataset, 
        batch_size=Config.BATCH_SIZE, 
        shuffle=True,         # Shuffle training data each epoch
        num_workers=4,        # Parallel data loading
        pin_memory=use_pin_memory
    )
    
    test_loader = DataLoader(
        test_dataset, 
        batch_size=Config.BATCH_SIZE, 
        shuffle=False,        # Don't shuffle test data
        num_workers=4,
        pin_memory=use_pin_memory
    )
    
    # Compute class weights for imbalanced data
    print("\n[3/6] Computing class weights for imbalanced data...")
    class_counts = get_class_counts_for_dataset(train_dataset)
    class_weights = compute_class_weights(class_counts, device)
    
    # Create model
    print("\n[4/6] Creating model...")
    model = create_model(Config.NUM_CLASSES, pretrained=Config.PRETRAINED)
    model = model.to(device)
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Total parameters: {total_params:,}")
    print(f"  Trainable parameters: {trainable_params:,}")
    
    # Loss function with class weights
    # LEARNING POINT: CrossEntropyLoss with weights penalizes errors on
    # minority classes more heavily, helping the model learn them better
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    
    # Optimizer
    # LEARNING POINT: Adam is a good default optimizer that adapts
    # learning rates for each parameter individually
    optimizer = optim.Adam(
        model.parameters(), 
        lr=Config.LEARNING_RATE, 
        weight_decay=Config.WEIGHT_DECAY
    )
    
    # Learning rate scheduler
    # LEARNING POINT: Reducing learning rate when validation loss plateaus
    # helps the model find better optima in later training stages
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=3
    )
    
    # Training loop
    print("\n[5/6] Starting training...")
    print(f"  Epochs: {Config.NUM_EPOCHS}")
    print(f"  Batch size: {Config.BATCH_SIZE}")
    print(f"  Learning rate: {Config.LEARNING_RATE}")
    print("-" * 70)
    
    train_losses, train_accs = [], []
    val_losses, val_accs = [], []
    best_val_acc = 0.0
    best_model_state = None
    
    start_time = time.time()
    
    for epoch in range(1, Config.NUM_EPOCHS + 1):
        epoch_start = time.time()
        
        print(f"\nEpoch {epoch}/{Config.NUM_EPOCHS}")
        print("-" * 40)
        
        # Train
        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, device, epoch
        )
        train_losses.append(train_loss)
        train_accs.append(train_acc)
        
        # Validate
        val_loss, val_acc, _, _ = validate(model, test_loader, criterion, device)
        val_losses.append(val_loss)
        val_accs.append(val_acc)
        
        # Update learning rate
        scheduler.step(val_loss)
        
        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_model_state = model.state_dict().copy()
            print(f"  ★ New best model! Accuracy: {val_acc:.4f}")
        
        epoch_time = time.time() - epoch_start
        
        print(f"  Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f}")
        print(f"  Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}")
        print(f"  Time: {epoch_time:.1f}s, LR: {optimizer.param_groups[0]['lr']:.6f}")
    
    total_time = time.time() - start_time
    print(f"\n{'=' * 70}")
    print(f"Training completed in {total_time / 60:.1f} minutes")
    print(f"Best validation accuracy: {best_val_acc:.4f}")
    
    # Load best model for final evaluation
    print("\n[6/6] Final evaluation with best model...")
    model.load_state_dict(best_model_state)
    
    # Save best model to experiment directory and legacy root output path.
    checkpoint = {
        'model_state_dict': best_model_state,
        'classes': Config.CLASSES,
        'accuracy': best_val_acc,
        'train_mode': args.train_mode,
        'eval_set': args.eval_set,
        'train_sources': train_components
    }

    model_path = output_dir / 'best_model.pth'
    torch.save(checkpoint, model_path)
    print(f"✓ Best model saved to {model_path}")

    legacy_model_path = Config.OUTPUT_DIR / 'best_model.pth'
    torch.save(checkpoint, legacy_model_path)
    print(f"✓ Updated legacy model path: {legacy_model_path}")
    
    # Final evaluation
    _, test_acc, y_pred, y_true = validate(model, test_loader, criterion, device)
    
    # Generate reports and visualizations
    plot_training_history(train_losses, train_accs, val_losses, val_accs, output_dir)
    plot_confusion_matrix(y_true, y_pred, Config.CLASSES, output_dir)
    print_classification_report(y_true, y_pred, Config.CLASSES, output_dir)
    
    # Summary
    print("\n" + "=" * 70)
    print("TRAINING SUMMARY")
    print("=" * 70)
    print(f"Total training time: {total_time / 60:.1f} minutes")
    print(f"Final test accuracy: {test_acc:.4f} ({test_acc * 100:.1f}%)")
    print(f"Macro F1-Score: {f1_score(y_true, y_pred, average='macro'):.4f}")
    print(f"\nOutput files saved to: {output_dir}")
    print("  - best_model.pth (trained model)")
    print("  - training_curves.png (loss/accuracy plots)")
    print("  - confusion_matrix.png (classification results)")
    print("  - classification_report.txt (detailed metrics)")
    print("=" * 70)


if __name__ == "__main__":
    main()
