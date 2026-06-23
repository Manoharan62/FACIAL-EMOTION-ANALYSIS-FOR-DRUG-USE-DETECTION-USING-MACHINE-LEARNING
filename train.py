import os
#import os

os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout, Input
from tensorflow.keras.optimizers import Adam
 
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

# Build model
print("Building model...")

model = Sequential([
    Input(shape=(img_width, img_height, 3)),
    
    Conv2D(32, (3, 3), activation='relu'),
    MaxPooling2D(pool_size=(2, 2)),
    
    Conv2D(64, (3, 3), activation='relu'),
    MaxPooling2D(pool_size=(2, 2)),
    
    Conv2D(128, (3, 3), activation='relu'),
    MaxPooling2D(pool_size=(2, 2)),
    
    Flatten(),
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
    epochs=50,
    verbose=1
)

# Evaluate the model
print("Evaluating model...")
test_steps = max(1, test_generator.samples // test_generator.batch_size)
loss, accuracy = model.evaluate(test_generator, steps=test_steps)

print(f"Test Loss: {loss:.4f}")
print(f"Test Accuracy: {accuracy:.4f}")

# Save the model
model.save('cnn_drug_addiction_classifier_simple.h5')
print("Model saved as 'cnn_drug_addiction_classifier_simple.h5'")

print("Training complete!")

# Simple accuracy check
print("\nMaking some test predictions...")
test_generator.reset()
predictions = model.predict(test_generator, steps=min(5, test_steps))
print(f"Sample predictions: {predictions.flatten()[:10]}")                              