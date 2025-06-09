import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tqdm import tqdm
import pickle

from preview_segmentation.predict.main import mc_dropout_predictions
from preview_segmentation.train.main import create_dataset, DatasetParameters

def visualize_edge_mask(sample_img, edge_mask, outline_kernel, mask):
    """
    Visualize the edge mask overlay on a sample image.
    This function computes the edge outline from the given edge mask using dilation and erosion,
    converts the mask to a colored image with red edges, and displays the sample image alongside
    the mask with edge overlay.

    Parameters:
    sample_img (numpy.ndarray): The sample image to be displayed.
    edge_mask (numpy.ndarray): The binary edge mask.
    outline_kernel (numpy.ndarray): The kernel used for dilation and erosion to compute the edge outline.
    mask (numpy.ndarray): The binary mask to be converted to a colored image with edge overlay.

    Returns:
    None
    """
    # Compute edge outline
    dilated_edge = cv2.dilate(edge_mask, outline_kernel, iterations=1)
    eroded_edge = cv2.erode(edge_mask, outline_kernel, iterations=1)
    edge_outline = cv2.subtract(dilated_edge, eroded_edge)

    # Convert mask to color
    mask_colored = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
    mask_colored[edge_outline == 1] = [1, 0, 0]  # Red color for edges

    sample_img = cv2.resize(sample_img, (512, 1024))
    sample_img = cv2.cvtColor(sample_img, cv2.COLOR_BGR2RGB)

    fig, axes = plt.subplots(1, 2, figsize=(10, 5))
    axes[0].imshow(sample_img)
    axes[0].set_title("Sample Image")
    axes[0].axis("off")

    axes[1].imshow(mask_colored)
    axes[1].set_title("Mask with Edge Overlay")
    axes[1].axis("off")

    plt.show()


def get_edge_mask_coords(id, image, true_mask, output_dir, kernel_size=5, visualize=False):
    """
    Generate edge masks by applying dilation and erosion, and overlay on the original mask.

    Args:
        dataset (tf.data.Dataset): Dataset containing images and masks.
        output_dir (str): Path to save generated edge masks.
        kernel_size (int): Width of the edge band.
        visualize (bool): Whether to visualize the edge mask.
    """
    os.makedirs(output_dir, exist_ok=True)

    kernel = np.ones((kernel_size, kernel_size), np.uint8)
    outline_kernel = np.ones((5, 5), np.uint8)
    output_path = os.path.join(output_dir, f'edge_mask_{id}.png')

    # Apply dilation and erosion
    dilated = cv2.dilate(true_mask, kernel, iterations=1)
    eroded = cv2.erode(true_mask, kernel, iterations=1)

    # Compute the edge mask
    edge_mask = cv2.subtract(dilated, eroded)

    cv2.imwrite(output_path, edge_mask.astype(np.uint8) * 255)

    if visualize:
        visualize_edge_mask(image, edge_mask, outline_kernel, true_mask)

    return [tuple(coord) for coord in np.argwhere(edge_mask == 1)]


def create_edge_dataset(
        mean_prediction: np.array, std_prediction: np.array, true_mask: np.array, coords: list, window_size: int
) -> list:
    """
    Calculate mean and standard deviation of the predictions in a window around the given coordinates.

    Parameters:
    mean_prediction (np.array): Array of mean predictions.
    std_prediction (np.array): Array of standard deviation predictions.
    true_mask (np.array): Array of true mask values.
    coords (list): List of coordinates (tuples) to extract features from.
    window_size (int): Size of the window to compute mean and std.

    Returns:
    list: A list of tuples, each containing mean, std, and true mask value for the given coordinates.
    """
    edge_dataset = []
    half_window = window_size // 2

    for coord in coords:
        x, y = coord

        # Get window coordinates
        x_start = max(0, x - half_window)
        x_end = min(mean_prediction.shape[0], x + half_window + 1)
        y_start = max(0, y - half_window)
        y_end = min(mean_prediction.shape[1], y + half_window + 1)

        # Compute mean and std in the window
        mean = np.mean(mean_prediction[x_start:x_end, y_start:y_end])
        std = np.mean(std_prediction[x_start:x_end, y_start:y_end])

        edge_dataset.append((mean, std, true_mask[x, y]))

    return edge_dataset

def run():
    """
    Executes the process of generating an edge dataset from image samples and their corresponding annotations.
    This function performs the following steps:
    1. Loads a pre-trained segmentation model.
    2. Initializes dataset parameters and creates a dataset for prediction.
    3. Iterates over the dataset, making predictions using Monte Carlo dropout to estimate uncertainty.
    4. For each image in the batch, computes edge mask coordinates and generates edge dataset samples using the predictions and true masks.
    5. Aggregates all edge dataset samples and saves them as a pickle file in the specified output directory.
    The function is configurable via hardcoded paths and parameters for sample directories, model path, kernel size, batch size, window size, and visualization.
    Note:
        - The output is saved as 'edge_dataset.pkl' in the specified output directory.
    """
    # Example usage:
    samples_dir = r"D:\repos\preview-segmentation\dataset\samples_10"
    annots_dir = r"D:\repos\preview-segmentation\dataset\annots_10"
    output_dir = r"D:\repos\preview-segmentation\dataset\edge_masks"
    model_path = r"\\3dhistech.com\Files\Dev\IA\AI\PrivateStorage\users\dani\regular_segmentor\train_20250201-235917\best_model"
    model = tf.keras.models.load_model(model_path, compile=False)
    kernel_size = 70  # width of the edge band
    batch_size = 6
    window_size = 10
    visualize = False

    dataset_params = DatasetParameters(
        name='test',
        image_dir=samples_dir,
        mask_dir=annots_dir,
        batch_size=batch_size,
        threshold=0.4
    )
    dataset, _ = create_dataset(dataset_params)

    edge_dataset = []
    id = 0
    for batch_data in tqdm(mc_dropout_predictions(model, dataset), total=1, desc="Making predictions"):
        number_of_samples = len(batch_data.images)
        print(f"Number of images in current batch: {number_of_samples}")
        for i in range(number_of_samples):
            mean_prediction = batch_data.mean_predictions[i]
            std_prediction = batch_data.std_predictions[i]
            true_mask = batch_data.true_masks[i]
            image = batch_data.images[i]

            edge_mask_coords = get_edge_mask_coords(id, image, true_mask, output_dir, kernel_size, visualize)
            id += 1

            print(f"Number of coordinates in current edge mask: {len(edge_mask_coords)}")

            edge_dataset += create_edge_dataset(mean_prediction, std_prediction, true_mask, edge_mask_coords, window_size)

    output_file = os.path.join(output_dir, 'edge_dataset.pkl')
    with open(output_file, 'wb') as f:
        pickle.dump(edge_dataset, f)

    print(f"Edge dataset saved to {output_file}")
    print(f"Number of samples: {len(edge_dataset)}")

if __name__ == '__main__':
    run()