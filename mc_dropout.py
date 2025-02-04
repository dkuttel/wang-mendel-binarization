import os
import numpy as np
import tensorflow as tf
from train import create_dataset, DatasetParameters
import matplotlib.pyplot as plt
import cv2

def mc_dropout_predictions(model, dataset, num_samples=50):
    """
    Perform Monte Carlo Dropout by running multiple forward passes with training=True.

    Args:
        model (tf.keras.Model): The trained model.
        dataset (tf.data.Dataset): The dataset on which to run MC Dropout.
        num_samples (int): The number of stochastic forward passes to perform.

    Yields:
        tuple: Mean and standard deviation of the predictions for each batch.
    """
    for batch_images, batch_true_masks in dataset:
        batch_preds = []
        for _ in range(num_samples):
            preds = model(batch_images, training=True).numpy()
            batch_preds.append(preds)

        batch_preds = np.stack(batch_preds)  # Shape: (num_samples, batch_size, height, width, channels)
        mean_prediction = np.mean(batch_preds, axis=0)
        std_prediction = np.std(batch_preds, axis=0)

        print(f"Batch Mean Shape: {mean_prediction.shape}, Batch Std Shape: {std_prediction.shape}")
        yield batch_images.numpy(), batch_true_masks.numpy(), mean_prediction, std_prediction


def generate_mask(mean_prediction, std_prediction, mean_threshold=0.70, std_threshold=0.175):
    """Generate a binary mask where mean_prediction > mean_threshold AND std_prediction < std_threshold."""
    mask = np.logical_and(mean_prediction > mean_threshold, std_prediction < std_threshold).astype(np.uint8) * 255
    return mask


class OverlayImage:
    thickness = 2
    alpha = 0.1
    prediction_color = (0, 255, 0)
    fn_color = (255, 0, 0)

    def __init__(self, image, true_mask, prediction_mask):
        self.image = image
        self.true_mask = true_mask
        self.prediction_mask = prediction_mask

    def compute_false_negatives(self, mask, prediction):
        return np.logical_and(mask == 1, prediction == 0).astype(np.uint8)

    def apply_overlay(self, rgb_image, overlay_image, color):
        overlay = rgb_image.copy()
        if np.max(overlay_image) == 255:
            overlay_image = overlay_image / 255
        overlay_image = np.repeat(overlay_image, 3, axis=-1)
        overlay[overlay_image[:, :, 0] == 1] = color
        overlayed_image = cv2.addWeighted(overlay, self.alpha, rgb_image, 1 - self.alpha, 0)
        return np.clip(overlayed_image, 0, 1)

    def create_image(self):
        false_negatives = self.compute_false_negatives(self.true_mask, self.prediction_mask)
        image_with_prediction = self.apply_overlay(self.image, self.prediction_mask, self.prediction_color)
        final_image = self.apply_overlay(image_with_prediction, false_negatives, self.fn_color)

        return final_image


def visualize_uncertainty(image, true_mask, mean_prediction, std_prediction, mask, filename):
    """Save uncertainty heatmap over the image to a file with mean prediction and mask included."""
    plt.figure(figsize=(20, 7))

    plt.subplot(1, 5, 1)
    plt.imshow(image)
    plt.axis("off")
    plt.title("Original Image")

    plt.subplot(1, 5, 2)
    plt.imshow(mean_prediction[..., 0], cmap="gray")
    plt.axis("off")
    plt.title("Mean Prediction")

    plt.subplot(1, 5, 3)
    plt.imshow(std_prediction[..., 0], cmap="jet")
    plt.colorbar()
    plt.axis("off")
    plt.title("Uncertainty Heatmap (MC Dropout)")

    plt.subplot(1, 5, 4)
    plt.imshow(mask, cmap="gray")
    plt.axis("off")
    plt.title(f"Binary Mask (Mean > {mean_threshold}, Std < {std_threshold})")

    overlay = OverlayImage(image, true_mask, mask)
    overlayed_image = overlay.create_image()
    plt.subplot(1, 5, 5)
    plt.imshow(overlayed_image)
    plt.axis("off")
    plt.title("Overlayed Image")

    plt.tight_layout()
    plt.savefig(os.path.join("uncertainty_outputs", filename))
    plt.close()


if __name__ == "__main__":
    # Define paths (modify as needed)
    model_path = r"\\3dhistech.com\Files\Dev\IA\AI\PrivateStorage\users\dani\regular_segmentor\train_20250202-033603\best_model"
    test_image_dir = r"\\3dhistech.com\Files\Dev\IA\AI\PrivateStorage\users\dani\regular_segmentor\dataset\test\samples"
    test_mask_dir = r"\\3dhistech.com\Files\Dev\IA\AI\PrivateStorage\users\dani\regular_segmentor\dataset\test\annots"
    batch_size = 32
    mean_threshold=0.70
    std_threshold=0.5

    # Load dataset using train.py utilities
    test_dataset_params = DatasetParameters(name='test',
                                            image_dir=test_image_dir,
                                            mask_dir=test_mask_dir,
                                            batch_size=batch_size)
    test_dataset, _ = create_dataset(test_dataset_params)

    # Load trained model
    model = tf.keras.models.load_model(model_path, compile=False)

    # Perform MC Dropout inference batch-wise
    id = 0
    for batch_images, batch_true_masks, mean_pred, std_pred in mc_dropout_predictions(model, test_dataset):
        for i in range(batch_images.shape[0]):
            image = batch_images[i]
            true_mask = batch_true_masks[i]
            mean_map = mean_pred[i]
            std_map = std_pred[i]
            mask = generate_mask(mean_map, std_map, mean_threshold, std_threshold)

            filename = f"uncertainty_{id}.png"
            visualize_uncertainty(image, true_mask, mean_map, std_map, mask, filename)

            print("Visualization complete for one batch image.")
            id += 1
