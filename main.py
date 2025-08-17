import tensorflow as tf
from tensorflow.keras import layers, models, optimizers, callbacks
from sklearn.model_selection import train_test_split
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

# Define the model with attention mechanism
def create_model(input_shape, num_classes):
    input_tensor = layers.Input(shape=input_shape)

    # Convolutional layers
    conv1 = layers.Conv2D(32, (3, 3), activation='relu', padding='same')(input_tensor)
    pool1 = layers.MaxPooling2D((2, 2))(conv1)

    conv2 = layers.Conv2D(64, (3, 3), activation='relu', padding='same')(pool1)
    pool2 = layers.MaxPooling2D((2, 2))(conv2)

    conv3 = layers.Conv2D(128, (3, 3), activation='relu', padding='same')(pool2)
    pool3 = layers.MaxPooling2D((2, 2))(conv3)

    # Attention mechanism
    attention_flatten = layers.Flatten()(pool3)
    attention_dense = layers.Dense(128, activation='relu')(attention_flatten)
    attention_output = layers.Dense(np.prod(pool3.shape[1:]), activation='sigmoid')(attention_dense)  # Sigmoid for attention weights
    attention_output = layers.Reshape(pool3.shape[1:])(attention_output)
    attention_applied = layers.Multiply()([pool3, attention_output])

    # Flatten and Dense layers
    flatten = layers.Flatten()(attention_applied)
    dense1 = layers.Dense(128, activation='relu')(flatten)
    dropout = layers.Dropout(0.5)(dense1)
    output_tensor = layers.Dense(num_classes, activation='softmax')(dropout)

    model = models.Model(inputs=input_tensor, outputs=output_tensor)
    return model

# Generate synthetic data
def generate_synthetic_data(num_samples, image_size, num_classes):
    X = np.random.rand(num_samples, image_size, image_size, 3)
    y = np.random.randint(0, num_classes, num_samples)
    y = tf.keras.utils.to_categorical(y, num_classes)
    return X, y

# Set parameters
image_size = 32
num_classes = 5
num_samples = 1000

# Generate data
X, y = generate_synthetic_data(num_samples, image_size, num_classes)

# Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Create the model
model = create_model((image_size, image_size, 3), num_classes)

# Compile the model
model.compile(optimizer=optimizers.Adam(),
              loss='categorical_crossentropy',
              metrics=['accuracy'])

# Define callbacks
early_stopping = callbacks.EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)

# Train the model
history = model.fit(X_train, y_train,
                    epochs=10,
                    batch_size=32,
                    validation_data=(X_test, y_test),
                    callbacks=[early_stopping])

# Evaluate the model
loss, accuracy = model.evaluate(X_test, y_test)
print(f"Test Loss: {loss:.4f}")
print(f"Test Accuracy: {accuracy:.4f}")

# Plot training history
plt.plot(history.history['accuracy'], label='accuracy')
plt.plot(history.history['val_accuracy'], label = 'val_accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.ylim([0.0, 1.0])
plt.legend(loc='lower right')
plt.show()