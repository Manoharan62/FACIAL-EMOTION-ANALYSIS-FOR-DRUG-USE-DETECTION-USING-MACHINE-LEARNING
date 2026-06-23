import os
import matplotlib.pyplot as plt

os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout, Input, GlobalAveragePooling2D
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.applications import EfficientNetV2B0
from sklearn.utils.class_weight import compute_class_weight
import numpy as np

# Directories for training and testing data
train_dir = r'D:\ai_facial_recognition\Donbosco drug\archive\train1'
test_dir = r'C:\Users\manoh\Downloads\ai_facial_recognition\ai_facial_recognition\Donbosco drug\archive\test'

# Image dimensions
img_width, img_height = 128, 128

print("Setting up data generators...")

# Simplified data preprocessing (no validation split to avoid scipy issues)
train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=10,
    width_shift_range=0.1,
    height_shift_range=0.1,
    horizontal_flip=True
)

test_datagen = ImageDataGenerator(rescale=1./255)

# Training generator
train_generator = train_datagen.flow_from_directory(
    train_dir,
    target_size=(img_width, img_height),
    batch_size=16,  # Smaller batch size for stability
    class_mode='binary'
)

# Test generator
test_generator = test_datagen.flow_from_directory(
    test_dir,
    target_size=(img_width, img_height),
    batch_size=16,
    class_mode='binary',
    shuffle=False
)

print(f"Found {train_generator.samples} training samples")
print(f"Found {test_generator.samples} test samples")
print(f"Class indices: {train_generator.class_indices}")

# Compute class weights
print("Computing class weights...")
class_weights = compute_class_weight(
    'balanced',
    classes=np.unique(train_generator.classes),
    y=train_generator.classes
)
class_weight_dict = {i: weight for i, weight in enumerate(class_weights)}
print(f"Class weights: {class_weight_dict}")

# Build model with EfficientNetV2
print("Building EfficientNetV2 model...")

# Load pre-trained EfficientNetV2B0
base_model = EfficientNetV2B0(
    weights='imagenet',
    include_top=False,
    input_shape=(img_width, img_height, 3)
)

# Freeze base model initially
base_model.trainable = False

model = Sequential([
    base_model,
    GlobalAveragePooling2D(),
    Dense(128, activation='relu'),
    Dropout(0.5),
    Dense(1, activation='sigmoid')
])

# Compile the model
model.compile(
    optimizer=Adam(learning_rate=0.001),
    loss='binary_crossentropy',
    metrics=['accuracy']
)

print("Model architecture:")
model.summary()

# Simple training without complex callbacks
print("Starting training...")

steps_per_epoch = max(1, train_generator.samples // train_generator.batch_size)

# Train for fewer epochs first to test
history = model.fit(
    train_generator,
    steps_per_epoch=steps_per_epoch,
    epochs=30,  # Reduced epochs for feature extraction
    verbose=1,
    class_weight=class_weight_dict  # Added class weights
)

# Fine-tuning phase
print("Starting fine-tuning...")
base_model.trainable = True

# Recompile with lower learning rate for fine-tuning
model.compile(
    optimizer=Adam(learning_rate=0.0001),  # Lower learning rate for fine-tuning
    loss='binary_crossentropy',
    metrics=['accuracy']
)

# Continue training with fine-tuning
history_fine = model.fit(
    train_generator,
    steps_per_epoch=steps_per_epoch,
    epochs=20,  # Additional epochs for fine-tuning
    verbose=1,
    class_weight=class_weight_dict  # Added class weights
)

# Evaluate the model
print("Evaluating model...")
test_steps = max(1, test_generator.samples // test_generator.batch_size)
loss, accuracy = model.evaluate(test_generator, steps=test_steps)

print(f"Test Loss: {loss:.4f}")
print(f"Test Accuracy: {accuracy:.4f}")

# Save the model
model.save('cnn_drug_addiction_classifier_efficientnet2.h5')
print("Model saved as 'cnn_drug_addiction_classifier_efficientnet.h5'")

print("Training complete!")

# Simple accuracy check
print("\nMaking some test predictions...")
test_generator.reset()
predictions = model.predict(test_generator, steps=min(5, test_steps))
print(f"Sample predictions: {predictions.flatten()[:10]}")

# Combine training histories
print("\nGenerating training plots...")

# Combine both training phases
total_acc = history.history['accuracy'] + history_fine.history['accuracy']
total_loss = history.history['loss'] + history_fine.history['loss']
epochs_range = range(1, len(total_acc) + 1)

# Create figure with two subplots
plt.figure(figsize=(14, 5))

# Plot 1: Accuracy
plt.subplot(1, 2, 1)
plt.plot(epochs_range, total_acc, 'b-', linewidth=2, label='Training Accuracy')
plt.axvline(x=30, color='r', linestyle='--', alpha=0.7, label='Fine-tuning starts')
plt.title('Model Accuracy over Epochs', fontsize=14, fontweight='bold')
plt.xlabel('Epoch', fontsize=12)
plt.ylabel('Accuracy', fontsize=12)
plt.legend(loc='lower right')
plt.grid(True, alpha=0.3)

# Plot 2: Loss
plt.subplot(1, 2, 2)
plt.plot(epochs_range, total_loss, 'r-', linewidth=2, label='Training Loss')
plt.axvline(x=30, color='r', linestyle='--', alpha=0.7, label='Fine-tuning starts')
plt.title('Model Loss over Epochs', fontsize=14, fontweight='bold')
plt.xlabel('Epoch', fontsize=12)
plt.ylabel('Loss', fontsize=12)
plt.legend(loc='upper right')
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('training_history.png', dpi=300, bbox_inches='tight')
print("Training plots saved as 'training_history.png'")
plt.show()

# Additional combined plot
plt.figure(figsize=(10, 6))
plt.plot(epochs_range, total_acc, 'b-', linewidth=2, label='Accuracy')
plt.plot(epochs_range, total_loss, 'r-', linewidth=2, label='Loss')
plt.axvline(x=30, color='g', linestyle='--', alpha=0.7, label='Fine-tuning starts')
plt.title('Training Accuracy and Loss over Epochs', fontsize=14, fontweight='bold')
plt.xlabel('Epoch', fontsize=12)
plt.ylabel('Value', fontsize=12)
plt.legend(loc='best')
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('combined_training_history.png', dpi=300, bbox_inches='tight')
print("Combined plot saved as 'combined_training_history.png'")
plt.show()