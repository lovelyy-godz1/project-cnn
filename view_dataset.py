
from pathlib import Path
import matplotlib.pyplot as plt
from main import load_data, CLASS_NAMES

X_train, y_train, X_val, y_val, X_test, y_test = load_data()

datasets = [
    ("train", X_train, y_train),
    ("validation", X_val, y_val),
    ("test", X_test, y_test),
]

for dataset_name, images, labels in datasets:
    for i, (image, label) in enumerate(zip(images, labels)):
        class_name = CLASS_NAMES[int(label)]

        folder = Path("dataset_preview") / dataset_name / class_name
        folder.mkdir(parents=True, exist_ok=True)

        plt.imsave(folder / f"image_{i:04d}.png", image)

print("Done! All images saved in dataset_preview")
