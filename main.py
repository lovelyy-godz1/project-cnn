
import csv
import json
import os
import time
from pathlib import Path

import matplotlib
matplotlib.use('Agg')  # save figures, do not block training with plt.show()
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, ConfusionMatrixDisplay, f1_score
from tensorflow import keras
from tensorflow.keras import layers

SEED = 2026
OUTPUT_DIR = Path('results')
OUTPUT_DIR.mkdir(exist_ok=True)
CLASS_NAMES = ['airplane', 'car', 'bird', 'cat', 'deer', 'dog', 'frog', 'horse', 'ship', 'truck']
NUM_CLASSES = 10
BATCH_SIZE = 32
CNN_EPOCHS = 25
HEAD_EPOCHS = 30
FINETUNE_EPOCHS = 15
TRAIN_PER_CLASS = 100
VAL_PER_CLASS = 20
TEST_PER_CLASS = 50


QUICK_RUN = os.getenv('QUICK_RUN', '0') == '1'
if QUICK_RUN:
    CNN_EPOCHS, HEAD_EPOCHS, FINETUNE_EPOCHS = 3, 3, 2
    TRAIN_PER_CLASS, VAL_PER_CLASS, TEST_PER_CLASS = 20, 5, 10

keras.utils.set_random_seed(SEED)


def select_per_class(y, count, seed):
    rng = np.random.default_rng(seed)
    ids = []
    for label in range(NUM_CLASSES):
        label_ids = np.flatnonzero(y == label)
        ids.extend(rng.choice(label_ids, size=count, replace=False))
    return np.array(ids, dtype=int)


def load_data():
    (X_all, y_all), (X_test_all, y_test_all) = keras.datasets.cifar10.load_data()
    y_all = y_all.ravel()
    y_test_all = y_test_all.ravel()

    rng = np.random.default_rng(SEED)
    train_ids, val_ids = [], []
    for c in range(NUM_CLASSES):
        candidates = rng.permutation(np.flatnonzero(y_all == c))
        train_ids.extend(candidates[:TRAIN_PER_CLASS])
        val_ids.extend(candidates[TRAIN_PER_CLASS:TRAIN_PER_CLASS + VAL_PER_CLASS])
    test_ids = select_per_class(y_test_all, TEST_PER_CLASS, SEED + 1)
    data = (X_all[train_ids], y_all[train_ids],
            X_all[val_ids], y_all[val_ids],
            X_test_all[test_ids], y_test_all[test_ids])
    print('Train/validation/test:', data[0].shape, data[2].shape, data[4].shape)
    return data


def augmentation_layer():
    return keras.Sequential([
        layers.RandomFlip('horizontal'),
        layers.RandomTranslation(0.1, 0.1, fill_mode='reflect'),
    ], name='augmentation')


def build_cnn(use_augmentation):
    items = [layers.Input(shape=(32, 32, 3)),
             layers.Rescaling(1 / 255.0)]
    if use_augmentation:
        items.extend([layers.RandomFlip('horizontal'),
                      layers.RandomTranslation(0.1, 0.1, fill_mode='reflect')
                      ])
    for filters, dropout in [(32, 0.1), (64, 0.2), (128, 0.3)]:
        for _ in range(2):
            items.extend([
                layers.Conv2D(filters, 3, padding='same', use_bias=False,
                              kernel_initializer='he_normal'),
                layers.BatchNormalization(momentum=0.9),
                layers.ReLU(),
            ])
        items.extend([layers.MaxPooling2D(2), layers.Dropout(dropout)])
    items.extend([layers.GlobalAveragePooling2D(),
                  layers.Dense(NUM_CLASSES, activation='softmax')])
    return keras.Sequential(items, name='own_cnn')


def compile_model(model, learning_rate):
    model.compile(
        optimizer=keras.optimizers.AdamW(learning_rate=learning_rate, weight_decay=0.0001),
        loss=keras.losses.SparseCategoricalCrossentropy(),
        metrics=['accuracy'],
    )


def callbacks():
    return [
        keras.callbacks.EarlyStopping(
            monitor='val_loss',
            patience=6,
            min_delta=0.001,
            restore_best_weights=True),
        keras.callbacks.ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=3,
            min_delta=0.001,
            min_lr=1e-6),
    ]


def plot_history(history, name):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for ax, metric, title in zip(axes, ['loss', 'accuracy'], ['Cross-entropy', 'Accuracy']):
        epoch_numbers = np.arange(1, len(history.history[metric]) + 1)
        ax.plot(epoch_numbers, history.history[metric], label='Train')
        ax.plot(epoch_numbers, history.history['val_' + metric], label='Validation')
        ax.set_xlim(left=1)
        ax.set_xlabel('Epoch (starting at 1)')
        ax.set_title(name + ': ' + title)
        ax.legend()
        ax.grid(alpha=0.3)
        if metric == 'accuracy':
            ax.set_ylim(0, 1)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / f'{name}_learning_curves.png', dpi=160)
    plt.close(fig)


def count_trainable(model):
    return int(sum(np.prod(v.shape) for v in model.trainable_weights))


def fit_model(model, X_train, y_train, X_val, y_val, epochs, name):
    start = time.perf_counter()
    history = model.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val),
        epochs=epochs,
        batch_size=BATCH_SIZE,
        callbacks=callbacks(), verbose=2
    )
    elapsed = time.perf_counter() - start

    plot_history(history, name)

    print(
        f'{name}: {len(history.history["loss"])} '
        f'epochs, {elapsed:.1f} s'
    )
    return history, elapsed


def evaluate(name, model, X_test, y_test, training_seconds, extra=None):

    probabilities = model.predict(
        X_test, batch_size=BATCH_SIZE, verbose=0
    )
    predicted = probabilities.argmax(axis=1)

    test_ce = float(
        keras.losses.SparseCategoricalCrossentropy()(
            y_test, probabilities
        )
    )

    test_accuracy = float(
        accuracy_score(y_test, predicted)
    )

    test_f1_macro = float(
        f1_score(
            y_test,
            predicted,
            average='macro',
            zero_division=0
        )
    )

    start = time.perf_counter()
    model.predict(X_test, batch_size=BATCH_SIZE, verbose=0)
    inference_seconds = (time.perf_counter() - start) / len(y_test)

    cm = confusion_matrix(y_test, predicted, labels=np.arange(NUM_CLASSES))
    disp = ConfusionMatrixDisplay(cm, display_labels=CLASS_NAMES)
    fig, ax = plt.subplots(figsize=(10, 9))
    disp.plot(ax=ax, cmap='Blues', xticks_rotation=45, colorbar=False)

    ax.set_title(name + ': test confusion matrix')
    fig.tight_layout()

    fig.savefig(OUTPUT_DIR / f'{name}_confusion_matrix.png', dpi=160)
    plt.close(fig)
    report = classification_report(y_test, predicted, labels=np.arange(NUM_CLASSES),
                                   target_names=CLASS_NAMES, zero_division=0)
    (OUTPUT_DIR / f'{name}_classification_report.txt').write_text(report, encoding='utf-8')
    result = {
        'model': name,
        'test_accuracy': round(test_accuracy, 4),
        'test_cross_entropy': round(test_ce, 4),
        'test_macro_f1': round(test_f1_macro, 4),
        'trainable_parameters': count_trainable(model),
        'training_seconds': round(training_seconds, 2),
        'inference_ms_per_image': round(1000 * inference_seconds, 3),
    }
    if extra:
        result.update(extra)
    print(name, result)
    return result


def plot_model_comparison(results):

    order = ['cnn_scratch', 'frozen_backbone', 'partial_finetuning']
    lookup = {r['model']: r for r in results}
    rows = [lookup[key] for key in order]
    labels = ['Own CNN', 'Frozen backbone', 'Partial fine-tuning']
    colors = ['#64748b', '#087f8c', '#d97706']
    charts = [
        ('test_accuracy', 'Test accuracy', '%', 100, 100),
        ('training_seconds', 'Full pipeline time', 'seconds', 1, 1),
        ('trainable_parameters', 'Trainable parameters', 'parameters', 1, 1),
    ]
    for column, title, unit, factor, _ in charts:
        vals = [float(r[column]) * factor for r in rows]
        fig, ax = plt.subplots(figsize=(8.4, 4.6))
        bars = ax.bar(labels, vals, color=colors, width=0.56)
        ax.set_title(title)
        ax.set_ylabel(unit)
        ax.set_ylim(0, max(vals) * 1.2 if vals else 1)
        ax.grid(axis='y', alpha=0.2)
        ax.set_axisbelow(True)
        for bar, v in zip(bars, vals):
            label = f'{v:.1f}%' if unit == '%' else (f'{v:,.0f}' if unit == 'parameters' else f'{v:.1f} s')
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height(), label,
                    ha='center', va='bottom', fontsize=10)
        fig.tight_layout()
        fig.savefig(OUTPUT_DIR / f'comparison_{column}.png', dpi=180)
        plt.close(fig)


def make_extractor(backbone):

    return keras.Sequential([
        layers.Input(shape=(32, 32, 3)),
        layers.Resizing(96, 96),
        layers.Rescaling(1 / 127.5, offset=-1),
        backbone,
    ], name='frozen_feature_extractor')


def make_finetune_model(backbone, head):
    image = keras.Input(shape=(32, 32, 3))

    x = layers.Resizing(96, 96)(image)
    x = layers.Rescaling(1 / 127.5, offset=-1)(x)

    x = backbone(x, training=False)
    out = head(x)
    return keras.Model(image, out, name='partial_finetuning')


def main():
    X_train, y_train, X_val, y_val, X_test, y_test = load_data()
    results = []

    fig, axes = plt.subplots(2, 5, figsize=(12, 5))

    for class_id, ax in enumerate(axes.flat):
        index = np.where(y_train == class_id)[0][0]

        ax.imshow(X_train[index])
        ax.set_title(CLASS_NAMES[class_id])
        ax.axis("off")

    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "training_images.png", dpi=160)
    plt.close()

    print('\n[1] CNN from scratch with augmentation')
    keras.utils.set_random_seed(SEED)
    own_cnn = build_cnn(use_augmentation=True)
    compile_model(own_cnn, 0.001)
    own_cnn.summary()
    hist, seconds = fit_model(own_cnn, X_train, y_train, X_val, y_val,
                              CNN_EPOCHS, 'cnn_scratch')
    own_cnn_trainable = count_trainable(own_cnn)

    print('\n[2] Data augmentation experiment: same CNN without augmentation')
    keras.utils.set_random_seed(SEED)
    no_aug = build_cnn(use_augmentation=False)
    compile_model(no_aug, 0.001)
    _, noaug_seconds = fit_model(no_aug, X_train, y_train, X_val, y_val,
                                 CNN_EPOCHS, 'cnn_no_augmentation')

    augmentation_comparison = {
        'with_augmentation': float(max(hist.history['val_accuracy'])),
        'without_augmentation': float(max(no_aug.history.history['val_accuracy'])),
    }
    (OUTPUT_DIR / 'augmentation_validation_comparison.json').write_text(
        json.dumps(augmentation_comparison, indent=2), encoding='utf-8')
    del no_aug

    print('\n[3] Transfer learning: frozen MobileNetV2 + trainable head')
    keras.utils.set_random_seed(SEED)
    backbone = keras.applications.MobileNetV2(weights='imagenet', include_top=False,
                                              input_shape=(96, 96, 3), pooling='avg')
    backbone.trainable = False
    extractor = make_extractor(backbone)
    feature_start = time.perf_counter()
    H_train = extractor.predict(X_train, batch_size=BATCH_SIZE, verbose=0)
    H_val = extractor.predict(X_val, batch_size=BATCH_SIZE, verbose=0)
    feature_seconds = time.perf_counter() - feature_start

    head = keras.Sequential([
        layers.Input(shape=(1280,)),
        layers.Dense(NUM_CLASSES, activation='softmax')
    ], name='classification_head')

    compile_model(head, 0.001)

    _, head_seconds = fit_model(
        head, H_train, y_train, H_val, y_val,
        HEAD_EPOCHS, 'frozen_head'
    )

    print('Head trainable params:', count_trainable(head),
          'backbone trainable params:', count_trainable(backbone))

    frozen_head_weights = head.get_weights()

    print('\n[4] Partial fine-tuning: last 20 MobileNetV2 layers')
    backbone.trainable = True

    for layer in backbone.layers[:-20]:
        layer.trainable = False

    for layer in backbone.layers[-20:]:
        layer.trainable = not isinstance(
            layer, layers.BatchNormalization
        )

    finetuned = make_finetune_model(backbone, head)
    compile_model(finetuned, 1e-5)
    finetune_trainable = count_trainable(finetuned)
    print('Fine-tuning trainable parameters:', finetune_trainable)
    _, finetune_seconds = fit_model(finetuned, X_train, y_train, X_val, y_val,
                                    FINETUNE_EPOCHS, 'partial_finetuning')
    frozen_phase_seconds = feature_seconds + head_seconds
    full_finetune_pipeline_seconds = frozen_phase_seconds + finetune_seconds

    results.append(evaluate('cnn_scratch', own_cnn, X_test, y_test, seconds,
                            {'model_phase': 'from scratch',
                             'trainable_parameters': own_cnn_trainable,
                             'additional_finetuning_seconds': '',
                             'frozen_phase_seconds': ''}))
    results.append(evaluate('partial_finetuning', finetuned, X_test, y_test,
                            full_finetune_pipeline_seconds,
                            {'model_phase': 'fine-tuning',
                             'additional_finetuning_seconds': round(finetune_seconds, 2),
                             'frozen_phase_seconds': round(frozen_phase_seconds, 2)}))


    backbone_frozen = keras.applications.MobileNetV2(weights='imagenet', include_top=False,
                                                     input_shape=(96, 96, 3), pooling='avg')
    backbone_frozen.trainable = False
    extractor_frozen = make_extractor(backbone_frozen)
    head_frozen = keras.Sequential([layers.Input(shape=(1280,)),
                                    layers.Dense(NUM_CLASSES, activation='softmax')])
    head_frozen.set_weights(frozen_head_weights)
    frozen_model_in = keras.Input(shape=(32, 32, 3))
    frozen_out = head_frozen(extractor_frozen(frozen_model_in))
    frozen_model = keras.Model(frozen_model_in, frozen_out, name='frozen_backbone')
    results.append(evaluate('frozen_backbone', frozen_model, X_test, y_test,
                            feature_seconds + head_seconds,
                            {'model_phase': 'frozen feature extraction',
                             'trainable_parameters': count_trainable(head_frozen),
                             'additional_finetuning_seconds': '',
                             'frozen_phase_seconds': ''}))

    plot_model_comparison(results)
    with (OUTPUT_DIR / 'model_comparison.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)
    (OUTPUT_DIR / 'results.json').write_text(json.dumps(results, indent=2), encoding='utf-8')
    print('\nDONE: see results/ for plots, confusion matrices, reports and model_comparison.csv')


if __name__ == '__main__':
    main()
