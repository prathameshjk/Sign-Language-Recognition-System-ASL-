import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import EarlyStopping
import os

# ✅ Corrected dataset path
dataset_path = ("C:\Prathmesh\Project\ASL_Project\asl_alphabet_train\asl_alphabet_train")

if not os.path.exists(dataset_path):
    raise FileNotFoundError(f"❌ Dataset path '{dataset_path}' does not exist.")

print("🔄 Preprocessing images with data augmentation...")
data = ImageDataGenerator(
    rescale=1./255,
    validation_split=0.2,
    rotation_range=10,
    zoom_range=0.1,
    width_shift_range=0.1,
    height_shift_range=0.1
)

print("📂 Loading training data...")
train = data.flow_from_directory(
    dataset_path,
    target_size=(64, 64),
    batch_size=32,
    class_mode='categorical',
    subset='training'
)

print("📂 Loading validation data...")
val = data.flow_from_directory(
    dataset_path,
    target_size=(64, 64),
    batch_size=32,
    class_mode='categorical',
    subset='validation'
)

print("🏗️ Building the improved model...")
model = Sequential([
    Conv2D(64, (3, 3), activation='relu', input_shape=(64, 64, 3)),
    MaxPooling2D(2, 2),

    Conv2D(128, (3, 3), activation='relu'),
    MaxPooling2D(2, 2),

    Flatten(),
    Dense(256, activation='relu'),
    Dense(train.num_classes, activation='softmax')
])

print("🛠️ Compiling the model...")
model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

# Early stopping to prevent overfitting
early_stop = EarlyStopping(monitor='val_loss', patience=3, restore_best_weights=True)

print("🚀 Starting training for 25 epochs...")
model.fit(train, epochs=5, validation_data=val, callbacks=[early_stop])

model.save('asl_model.keras')
print("✅ Improved model training complete and saved as 'asl_model.keras'")