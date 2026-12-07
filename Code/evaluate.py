
import os

import numpy as np
import torch
import matplotlib.pyplot as plt
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
    average_precision_score
)
from sklearn.preprocessing import label_binarize


def evaluate_model(trainer, data_loader, class_names):
    """
    evaluate a trained model on a labelled dataset.

    prints the accuracy, plots the confusion matrix and prints the
    per class average precision (AP) and mean average precision (mAP).
    """
    probs, labels = trainer.predict(data_loader)
    probs_np = probs.numpy()
    labels_np = labels.numpy()

    # predicted class = class with the highest probability
    predictions = probs_np.argmax(axis=1)

    accuracy = accuracy_score(labels_np, predictions)
    print(f"Accuracy: {accuracy:.4f} ({accuracy * 100:.2f}%)")

    # confusion matrix (rows = true class, columns = predicted class)
    cm = confusion_matrix(labels_np, predictions, labels=range(len(class_names)))

    fig, ax = plt.subplots(figsize=(9, 8))
    display = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)
    display.plot(ax=ax, xticks_rotation=45, colorbar=False)
    ax.set_title("Confusion Matrix")
    plt.tight_layout()
    plt.show()

    # one vs rest labels then AP for each class
    binary_labels = label_binarize(labels_np, classes=range(len(class_names)))
    per_class_ap = average_precision_score(binary_labels, probs_np, average=None)
    mean_ap = np.mean(per_class_ap)

    print("\nAverage Precision by Class:")
    for class_name, ap in zip(class_names, per_class_ap):
        print(f"{class_name:15s}: {ap:.4f} ({ap * 100:.2f}%)")

    print(f"\nMean Average Precision (mAP): {mean_ap:.4f} ({mean_ap * 100:.2f}%)")

    return {
        'accuracy': accuracy,
        'confusion_matrix': cm,
        'per_class_ap': per_class_ap,
        'mAP': mean_ap,
        'predictions': predictions,
        'labels': labels_np,
        'probabilities': probs_np
    }


def show_predictions(
    trainer,
    data_loader,
    class_names,
    mean=(0.5, 0.5, 0.5),
    std=(0.5, 0.5, 0.5),
    num_correct=6,
    num_wrong=6,
    seed=42
):
    """
    show a mix of correct and incorrect predictions.

    green title = correct prediction, red title = incorrect prediction.
    """
    trainer.model.eval()

    mean = torch.tensor(mean).view(3, 1, 1)
    std = torch.tensor(std).view(3, 1, 1)

    all_images = []
    all_predictions = []
    all_labels = []

    with torch.no_grad():
        for images, labels in data_loader:
            outputs = trainer.model(images.to(trainer.device))
            all_images.extend(images)
            all_predictions.extend(outputs.argmax(dim=1).cpu().tolist())
            all_labels.extend(labels.tolist())

    pairs = list(zip(all_predictions, all_labels))
    correct_indices = [i for i, (pred, true) in enumerate(pairs) if pred == true]
    wrong_indices = [i for i, (pred, true) in enumerate(pairs) if pred != true]

    # fixed seed so same images are shown each time
    rng = np.random.default_rng(seed)
    chosen_correct = rng.choice(correct_indices, size=min(num_correct, len(correct_indices)), replace=False)
    chosen_wrong = rng.choice(wrong_indices, size=min(num_wrong, len(wrong_indices)), replace=False)

    chosen_indices = list(chosen_correct) + list(chosen_wrong)
    rng.shuffle(chosen_indices)

    cols = 4
    rows = int(np.ceil(len(chosen_indices) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(14, 3.5 * rows))
    axes = np.array(axes).reshape(-1)

    for i, ax in enumerate(axes):
        if i >= len(chosen_indices):
            ax.axis('off')
            continue

        index = chosen_indices[i]
        prediction = all_predictions[index]
        true_label = all_labels[index]

        # undo normalisation for display
        image = all_images[index] * std + mean
        image = image.clamp(0, 1).permute(1, 2, 0).numpy()

        title_color = 'green' if prediction == true_label else 'red'

        ax.imshow(image)
        ax.set_title(
            f"Predicted: {class_names[prediction]}\nTrue: {class_names[true_label]}",
            color=title_color
        )
        ax.axis('off')

    plt.tight_layout()
    plt.show()


def predict_test_images(models_info, test_dir, device, skip=('test3.jpg',)):
    """
    predict the unlabelled test images with each model.

    models_info is a list of (label, eval_trainer, data) tuples. each model
    uses the eval transform from its own data object (image size and
    normalisation). files in skip are left out.
    """
    files = sorted(f for f in os.listdir(test_dir) if f not in skip)
    fig, axes = plt.subplots(1, len(files), figsize=(3 * len(files), 4.5))

    for ax, file_name in zip(axes, files):
        image = Image.open(os.path.join(test_dir, file_name)).convert('RGB')
        lines = []

        for label, eval_trainer, data in models_info:
            x = data.eval_tf(image).unsqueeze(0).to(device)
            eval_trainer.model.eval()

            with torch.no_grad():
                probs = torch.softmax(eval_trainer.model(x), dim=1)[0]

            lines.append(f"{label}: {data.classes[probs.argmax()]} ({probs.max():.0%})")

        ax.imshow(image)
        ax.axis('off')
        ax.set_title(file_name + "\n" + "\n".join(lines), fontsize=8)

    plt.tight_layout()
    plt.show()
