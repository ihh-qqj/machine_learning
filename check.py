"""
Лабораторная работа №6. Программа 2: загрузка сохранённой модели и проверка точности.
Модель берётся из файлов cifar10_cnn.json и cifar10_cnn_weights.npz.

Режимы:
  python check.py                          -> точность на тестовой выборке CIFAR-10
  python check.py --image cat.jpg dog.png  -> классификация своих картинок
  python check.py --folder my_images       -> точность на своей папке, где подпапки
                                              названы классами (my_images/cat/*.jpg ...)
"""
import os
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import argparse
import numpy as np
import keras
from PIL import Image

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ARCH_FILE = os.path.join(BASE_DIR, "cifar10_cnn.json")
WEIGHTS_FILE = os.path.join(BASE_DIR, "cifar10_cnn_weights.npz")
CLASS_NAMES = ["airplane", "automobile", "bird", "cat", "deer",
               "dog", "frog", "horse", "ship", "truck"]
EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


def load_model(arch_file, weights_file):
    for p in (arch_file, weights_file):
        if not os.path.exists(p):
            raise SystemExit(f"Файл не найден: {p}\n"
                             f"Сначала запустите train.py и дождитесь сохранения модели.")
    with open(arch_file, "r", encoding="utf-8") as f:
        model = keras.models.model_from_json(f.read())
    data = np.load(weights_file)
    model.set_weights([data[f"arr_{i}"] for i in range(len(data.files))])
    model.compile(loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return model


def load_image(path):
    """Картинка -> массив 32x32x3 (значения 0..255; нормализация внутри модели)."""
    img = Image.open(path).convert("RGB").resize((32, 32))
    return np.asarray(img, dtype="float32")


def eval_cifar_test(model):
    from sklearn.metrics import classification_report, confusion_matrix
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    _, (x_test, y_test) = keras.datasets.cifar10.load_data()
    y_test = y_test.ravel()
    loss, acc = model.evaluate(x_test, y_test, verbose=0)
    print(f"Тестовая выборка CIFAR-10: accuracy = {acc:.4f}, loss = {loss:.4f}\n")

    y_pred = model.predict(x_test, verbose=0).argmax(axis=1)
    print(classification_report(y_test, y_pred, target_names=CLASS_NAMES, digits=3))

    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(8, 7))
    plt.imshow(cm, cmap="Blues")
    plt.colorbar()
    plt.xticks(range(10), CLASS_NAMES, rotation=45, ha="right")
    plt.yticks(range(10), CLASS_NAMES)
    for i in range(10):
        for j in range(10):
            plt.text(j, i, cm[i, j], ha="center", va="center", fontsize=7,
                     color="white" if cm[i, j] > cm.max() / 2 else "black")
    plt.xlabel("Предсказано")
    plt.ylabel("Истина")
    plt.title("Матрица ошибок")
    plt.tight_layout()
    out = os.path.join(BASE_DIR, "confusion_matrix.png")
    plt.savefig(out, dpi=150)
    print("Матрица ошибок сохранена:", out)


def predict_images(model, paths):
    for p in paths:
        x = load_image(p)[None]
        probs = model.predict(x, verbose=0)[0]
        top = probs.argsort()[::-1][:3]
        res = ", ".join(f"{CLASS_NAMES[i]} ({probs[i] * 100:.1f}%)" for i in top)
        print(f"{os.path.basename(p)}: {res}")


def eval_folder(model, folder):
    xs, ys = [], []
    for cls in sorted(os.listdir(folder)):
        cdir = os.path.join(folder, cls)
        if not os.path.isdir(cdir):
            continue
        if cls not in CLASS_NAMES:
            print(f"Пропуск папки '{cls}': нет такого класса. Допустимые: {CLASS_NAMES}")
            continue
        for f in os.listdir(cdir):
            if f.lower().endswith(EXTS):
                xs.append(load_image(os.path.join(cdir, f)))
                ys.append(CLASS_NAMES.index(cls))
    if not xs:
        print("Изображения не найдены.")
        return
    xs, ys = np.stack(xs), np.array(ys)
    pred = model.predict(xs, verbose=0).argmax(axis=1)
    print(f"Изображений: {len(ys)}, accuracy = {(pred == ys).mean():.4f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", default=ARCH_FILE, help="файл архитектуры (json)")
    ap.add_argument("--weights", default=WEIGHTS_FILE, help="файл весов (npz)")
    ap.add_argument("--image", nargs="+", help="одна или несколько картинок")
    ap.add_argument("--folder", help="папка с подпапками-классами")
    a = ap.parse_args()

    model = load_model(a.arch, a.weights)
    print("Модель загружена:", a.arch, "+", a.weights)

    if a.image:
        predict_images(model, a.image)
    elif a.folder:
        eval_folder(model, a.folder)
    else:
        eval_cifar_test(model)