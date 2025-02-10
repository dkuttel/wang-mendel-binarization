import os
import sys
import pickle
import numpy as np
import matplotlib.pyplot as plt
import cv2

from preview_segmentation.wm.utils import classify as classify_by_wm_method, load_sets_and_rules
from preview_segmentation.mc_predict.visualize_with_gpu import generate_mask_with_sliding_window_cupy

class OverlayImage:
    """
    A class to overlay prediction masks and false negatives on an image.

    Attributes:
    -----------
    thickness : int
        Thickness of the overlay lines.
    alpha : float
        Transparency level of the overlay.
    prediction_color : tuple
        Color for the prediction mask overlay.
    fn_color : tuple
        Color for the false negatives overlay.

    Methods:
    --------
    compute_false_negatives(mask, prediction):
        Computes the false negatives by comparing the true mask and the prediction mask.
    apply_overlay(rgb_image, overlay_image, color):
        Applies the overlay on the given RGB image with the specified color.
    create_image():
        Creates the final image with the prediction mask and false negatives overlay.
    """
    thickness = 2
    alpha = 0.1
    prediction_color = (0, 255, 0)
    fn_color = (255, 0, 0)

    def __init__(self, image: np.ndarray, true_mask: np.ndarray, prediction_mask: np.ndarray):
        self.image = image
        self.true_mask = true_mask
        self.prediction_mask = prediction_mask

    def compute_false_negatives(self, mask: np.ndarray, prediction: np.ndarray) -> np.ndarray:
        """
        Compute the false negatives in a prediction mask.

        Parameters:
        mask (numpy.ndarray): The ground truth binary mask where 1 indicates the presence of the target and 0 indicates the absence.
        prediction (numpy.ndarray): The predicted binary mask where 1 indicates the predicted presence of the target and 0 indicates the predicted absence.

        Returns:
        numpy.ndarray: A binary mask where 1 indicates a false negative (i.e., the target is present in the ground truth but absent in the prediction) and 0 indicates otherwise.
        """
        return np.logical_and(mask == 1, prediction == 0).astype(np.uint8)

    def apply_overlay(self, rgb_image: np.ndarray, overlay_image: np.ndarray, color: tuple) -> np.ndarray:
        """
        Apply an overlay to an RGB image.

        Parameters:
        rgb_image (numpy.ndarray): The original RGB image.
        overlay_image (numpy.ndarray): The overlay image, where non-zero values indicate the overlay areas.
        color (tuple): The color to apply to the overlay areas, in (R, G, B) format.

        Returns:
        numpy.ndarray: The resulting image with the overlay applied.
        """
        overlay = rgb_image.copy()
        if np.max(overlay_image) == 255:
            overlay_image = overlay_image / 255
        overlay_image = np.repeat(overlay_image, 3, axis=-1)
        overlay[overlay_image[:, :, 0] == 1] = color
        overlayed_image = cv2.addWeighted(overlay, self.alpha, rgb_image, 1 - self.alpha, 0)
        return np.clip(overlayed_image, 0, 1)

    def create_image(self) -> np.ndarray:
        """
        Creates an image with overlays for predictions and false negatives.
        This method computes the false negatives by comparing the true mask and the prediction mask.
        It then applies an overlay of the prediction mask on the original image, followed by an overlay
        of the false negatives on the resulting image.

        Returns:
            final_image (numpy.ndarray): The final image with prediction and false negative overlays.
        """
        false_negatives = self.compute_false_negatives(self.true_mask, self.prediction_mask)
        image_with_prediction = self.apply_overlay(self.image, self.prediction_mask, self.prediction_color)
        final_image = self.apply_overlay(image_with_prediction, false_negatives, self.fn_color)

        return final_image


def generate_mask_with_sliding_window(
    mean_prediction: np.ndarray, 
    std_prediction: np.ndarray, 
    mean_threshold: float, 
    std_threshold: float, 
    window_size: int,
    fuzzy_sets: list = None,
    resolved_rules: dict = None
) -> np.ndarray:
    """
    Generates a binary mask using a sliding window approach based on mean and standard deviation thresholds.

    Args:
        mean_prediction (np.ndarray): 2D array of mean prediction values.
        std_prediction (np.ndarray): 2D array of standard deviation prediction values.
        mean_threshold (float): Threshold for the mean prediction values.
        std_threshold (float): Threshold for the standard deviation prediction values.
        window_size (int): Size of the sliding window.
        use_fuzzy (bool): Whether to use fuzzy logic for the mask generation.

    Returns:
        np.ndarray: Binary mask where pixels are set to 255 if the mean of the window exceeds the mean_threshold 
                    and the standard deviation of the window is below the std_threshold, otherwise 0.
    """
    mask = np.zeros_like(mean_prediction, dtype=np.uint8)
    half_window = window_size // 2

    for i in range(half_window, mean_prediction.shape[0] - half_window):
        for j in range(half_window, mean_prediction.shape[1] - half_window):
            window_mean = mean_prediction[i-half_window:i+half_window+1, j-half_window:j+half_window+1]
            window_std = std_prediction[i-half_window:i+half_window+1, j-half_window:j+half_window+1]

            if fuzzy_sets is not None and resolved_rules is not None:
                mask[i, j] = classify_by_wm_method([np.mean(window_mean), np.mean(window_std)], fuzzy_sets, resolved_rules)
            else:
                if np.mean(window_mean) > mean_threshold and np.mean(window_std) < std_threshold:
                    mask[i, j] = 255

    return mask


def get_outline(im, mask, marker_color=[1, 0, 0], thickness=7):
    thickness += (thickness + 1) % 2
    se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (thickness, thickness))
    eroded_mask = cv2.erode(mask, se)
    dilated_mask = cv2.dilate(mask, se)
    im[eroded_mask != dilated_mask] = marker_color
    return np.clip(im, 0, 1)


def visualize_uncertainty(
    image: np.ndarray, 
    true_mask: np.ndarray, 
    mean_prediction: np.ndarray, 
    std_prediction: np.ndarray, 
    mask: np.ndarray, 
    filename: str
) -> None:
    """
    Save uncertainty heatmap over the image to a file.

    Parameters:
    image (ndarray): The original image.
    true_mask (ndarray): The ground truth mask.
    mean_prediction (ndarray): The mean prediction from the model.
    std_prediction (ndarray): The standard deviation prediction (uncertainty) from the model.
    mask (ndarray): The binary mask.
    filename (str): The name of the file to save the visualization.

    Returns:
    None
    """
    """Save uncertainty heatmap over the image to a file."""
    plt.figure(figsize=(20, 7))

    image = get_outline(image, true_mask)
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
    plt.title("Binary Mask")

    overlay = OverlayImage(image, true_mask, mask)
    overlayed_image = overlay.create_image()
    plt.subplot(1, 5, 5)
    plt.imshow(overlayed_image)
    plt.axis("off")
    plt.title("Overlayed Image")

    plt.tight_layout()
    os.makedirs("uncertainty_outputs", exist_ok=True)
    plt.savefig(os.path.join("uncertainty_outputs", filename))
    plt.close()

if __name__ == "__main__":
    pickle_file = sys.argv[1]

    with open(pickle_file, "rb") as f:
        data = pickle.load(f)

    if data["use_fuzzy"]:
        fuzzy_sets, fuzzy_rules = load_sets_and_rules()
        antecedent_matrix, consequent_array = fuzzy_rules[:, :-1], fuzzy_rules[:, -1]

    batch_size = data["batch_images"].shape[0]

    for i in range(batch_size):
        mask = generate_mask_with_sliding_window_cupy(
            data["mean_predictions"][i],
            data["std_predictions"][i],
            # data["mean_threshold"],
            # data["std_threshold"],
            data["window_size"],
            fuzzy_sets if data["use_fuzzy"] else None,
            antecedent_matrix if data["use_fuzzy"] else None,
            antecedent_matrix if data["use_fuzzy"] else None
        )

        filename = f"uncertainty_{data['batch_id']}_{i}.png"
        visualize_uncertainty(
            data["batch_images"][i],
            data["batch_true_masks"][i],
            data["mean_predictions"][i],
            data["std_predictions"][i],
            mask,
            filename
        )

    os.remove(pickle_file)
