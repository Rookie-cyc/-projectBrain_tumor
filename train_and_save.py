from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import ModelCheckpoint
from models.cnn import build_cnn
from models.vgg import build_vgg16
from models.resnet import build_resnet50
from models.mobilenet import build_mobilenet


import os

# Directory paths
data_dir = "data/training"
save_dir = "models"
input_shape = (224, 224, 3)
num_classes = 4
batch_size = 32
epochs = 10

# Ensure model directory exists
os.makedirs(save_dir, exist_ok=True)

# Data generators
datagen = ImageDataGenerator(validation_split=0.2, rescale=1./255)

train_gen = datagen.flow_from_directory(
    data_dir,
    target_size=(224, 224),
    batch_size=batch_size,
    class_mode="categorical",
    subset='training'
)

val_gen = datagen.flow_from_directory(
    data_dir,
    target_size=(224, 224),
    batch_size=batch_size,
    class_mode="categorical",
    subset='validation'
)

# Model list
models_to_train = {
    "cnn_model.h5": build_cnn(input_shape, num_classes),
    "vgg16_model.h5": build_vgg16(input_shape, num_classes),
    "resnet50_model.h5": build_resnet50(input_shape, num_classes),
    "mobilenet_model.h5": build_mobilenet(input_shape, num_classes),
   
}

# Training loop
for filename, model in models_to_train.items():
    print(f"\n🚀 Training {filename.replace('_', ' ').upper()}")

    checkpoint = ModelCheckpoint(
        filepath=os.path.join(save_dir, filename),
        save_best_only=True,
        monitor='val_accuracy',
        mode='max',
        verbose=1
    )

    history = model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=epochs,
        callbacks=[checkpoint],
        verbose=1
    )

    print(f"✅ Saved to: {os.path.join(save_dir, filename)}")