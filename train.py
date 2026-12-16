
import os
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import keras
from keras import layers

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ARCH_FILE = os.path.join(BASE_DIR, "cifar10_cnn.json")
WEIGHTS_FILE = os.path.join(BASE_DIR, "cifar10_cnn_weights.npz")
CLASS_NAMES = ["airplane", "automobile", "bird", "cat", "deer",
               "dog", "frog", "horse", "ship", "truck"]

keras.utils.set_random_seed(42)

(x_train, y_train), (x_test, y_test) = keras.datasets.cifar10.load_data()
y_train, y_test = y_train.ravel(), y_test.ravel()
print("train:", x_train.shape, "test:", x_test.shape)

fig, axes = plt.subplots(2, 8, figsize=(14, 4))
for ax, img, lbl in zip(axes.ravel(), x_train[:16], y_train[:16]):
    ax.imshow(img)
    ax.set_title(CLASS_NAMES[lbl], fontsize=8)
    ax.axis("off")
plt.tight_layout()
plt.savefig(os.path.join(BASE_DIR, "samples.png"), dpi=120)
plt.close()


def build_model():
    inputs = keras.Input(shape=(32, 32, 3))
    x = layers.Rescaling(1.0 / 255)(inputs)  # нормализация внутри модели

    x = layers.Conv2D(32, 3, padding="same", activation="relu")(x)
    x = layers.MaxPooling2D()(x)
    x = layers.Conv2D(64, 3, padding="same", activation="relu")(x)
    x = layers.MaxPooling2D()(x)
    x = layers.Conv2D(128, 3, padding="same", activation="relu")(x)
    x = layers.MaxPooling2D()(x)

    x = layers.Flatten()(x)
    x = layers.Dropout(0.3)(x)
    x = layers.Dense(128, activation="relu")(x)
    outputs = layers.Dense(10, activation="softmax")(x)
    return keras.Model(inputs, outputs, name="cifar10_cnn")


model = build_model()
model.compile(optimizer="adam",
              loss="sparse_categorical_crossentropy",
              metrics=["accuracy"])
model.summary()

#  3. Обучение
callbacks = [
    keras.callbacks.EarlyStopping(monitor="val_accuracy", patience=3,
                                  restore_best_weights=True),
]
history = model.fit(x_train, y_train,
                    validation_split=0.1,
                    epochs=10, batch_size=128,
                    callbacks=callbacks, verbose=2)

#  4. Сохранение (СРАЗУ после обучения)
with open(ARCH_FILE, "w", encoding="utf-8") as f:
    f.write(model.to_json())
np.savez(WEIGHTS_FILE, *model.get_weights())
print("Архитектура сохранена:", ARCH_FILE)
print("Веса сохранены:       ", WEIGHTS_FILE)

#  5. Оценка
test_loss, test_acc = model.evaluate(x_test, y_test, verbose=0)
print(f"\nТочность на тестовой выборке: {test_acc:.4f}  (loss={test_loss:.4f})")

fig, ax = plt.subplots(1, 2, figsize=(12, 4))
ax[0].plot(history.history["accuracy"], label="train")
ax[0].plot(history.history["val_accuracy"], label="val")
ax[0].set_title("Accuracy")
ax[0].set_xlabel("Эпоха")
ax[0].legend()
ax[0].grid(alpha=.3)
ax[1].plot(history.history["loss"], label="train")
ax[1].plot(history.history["val_loss"], label="val")
ax[1].set_title("Loss")
ax[1].set_xlabel("Эпоха")
ax[1].legend()
ax[1].grid(alpha=.3)
plt.tight_layout()
plt.savefig(os.path.join(BASE_DIR, "training_history.png"), dpi=150)
plt.close()
print("Графики сохранены: training_history.png, samples.png")