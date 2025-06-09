import os
import sys
import numpy as np
import tensorflow as tf
import pickle
import subprocess
from tqdm import tqdm
from typing import Generator
from dataclasses import dataclass
import time
import warnings
warnings.simplefilter("ignore", category=FutureWarning)

from preview_segmentation.train.main import create_dataset, DatasetParameters

@dataclass
class BatchData:
    images: np.ndarray
    true_masks: np.ndarray
    mean_predictions: np.ndarray
    std_predictions: np.ndarray

def mc_dropout_predictions(
        model: tf.keras.Model, dataset: tf.data.Dataset, num_samples: int = 50, normalize=True
) -> Generator[BatchData, None, None]:
    """
    Generate Monte Carlo Dropout predictions for a given model and dataset.

    Args:
        model (tf.keras.Model): The trained Keras model to use for predictions.
        dataset (tf.data.Dataset): The dataset to predict on, yielding batches of images and true masks.
        num_samples (int, optional): The number of Monte Carlo samples to draw. Defaults to 50.

    Yields:
        Generator[BatchData, None, None]: A generator yielding BatchData objects containing:
            - images (np.ndarray): The batch of input images.
            - true_masks (np.ndarray): The batch of true masks.
            - mean_predictions (np.ndarray): The mean prediction over the Monte Carlo samples.
            - std_predictions (np.ndarray): The standard deviation of the predictions over the Monte Carlo samples.
    """
    for batch_images, batch_true_masks in dataset:
        batch_preds = []
        for _ in range(num_samples):
            preds = model(batch_images, training=True).numpy()
            batch_preds.append(preds)

        batch_preds = np.stack(batch_preds)  # Shape: (num_samples, batch_size, height, width, channels)
        mean_predictions = np.mean(batch_preds, axis=0)  # Shape: (batch_size, height, width, channels)
        std_predictions = np.std(batch_preds, axis=0)  # Shape: (batch_size, height, width, channels)

        if normalize:
            mean_predictions = (mean_predictions - np.min(mean_predictions)) / (np.max(mean_predictions) - np.min(mean_predictions))
            std_predictions = (std_predictions - np.min(std_predictions)) / (np.max(std_predictions) - np.min(std_predictions))

        yield BatchData(batch_images.numpy(), batch_true_masks.numpy(), mean_predictions, std_predictions)

def run():
    """
    Runs the prediction pipeline for image segmentation using a pre-trained model with MC Dropout for uncertainty estimation.
    This function performs the following steps:
    1. Loads the model and test dataset from specified directories.
    2. Iterates over the test dataset in batches, generating predictions and uncertainty estimates.
    3. Saves each batch's predictions and related data to a pickle file in the output directory.
    4. Launches a subprocess for each batch to visualize the predictions using a separate script.
    5. Waits for all visualization subprocesses to complete before finishing.
    Parameters:
        None
    Side Effects:
        - Creates an output directory if it does not exist.
        - Writes pickle files containing batch prediction data.
        - Launches subprocesses for visualization.
        - Prints progress and status messages to the console.
    """
    model_path = r"\\3dhistech.com\Files\Dev\IA\AI\PrivateStorage\users\dani\regular_segmentor\train_20250201-235917\best_model"
    test_image_dir = r"\\3dhistech.com\Files\Dev\IA\AI\PrivateStorage\users\dani\regular_segmentor\dataset\test\samples"
    test_mask_dir = r"\\3dhistech.com\Files\Dev\IA\AI\PrivateStorage\users\dani\regular_segmentor\dataset\test\annots"
    output_dir = "uncertainty_outputs"
    os.makedirs(output_dir, exist_ok=True)

    batch_size = 8
    mean_threshold = 0.4
    std_threshold = 1.0
    window_size = 10
    use_fuzzy = True

    test_dataset_params = DatasetParameters(name='test',
                                            image_dir=test_image_dir,
                                            mask_dir=test_mask_dir,
                                            batch_size=batch_size)
    test_dataset, _ = create_dataset(test_dataset_params)

    model = tf.keras.models.load_model(model_path, compile=False)

    batch_id = 0
    total_batches = len(test_dataset)
    total_images = len(os.listdir(test_image_dir))
    print(f"Processing {total_batches} batches ({total_images} images)...")

    subprocesses = []

    for batch_data in tqdm(mc_dropout_predictions(model, test_dataset), total=total_batches, desc="Making predictions"):

        pickle_filename = os.path.join(output_dir, f"batch_{batch_id}.pkl")
        with open(pickle_filename, "wb") as f:
            pickle.dump({
                "batch_images": batch_data.images,
                "batch_true_masks": batch_data.true_masks,
                "mean_predictions": batch_data.mean_predictions,
                "std_predictions": batch_data.std_predictions,
                "mean_threshold": mean_threshold,
                "std_threshold": std_threshold,
                "window_size": window_size,
                "batch_id": batch_id,
                "use_fuzzy": use_fuzzy
            }, f)

        proc = subprocess.Popen([
            sys.executable,
            "-m", "preview_segmentation.predict.visualize",
            pickle_filename
        ])
        subprocesses.append(proc)

        batch_id += 1

    # Check if all subprocesses have terminated
    while subprocesses:
        for proc in subprocesses:
            retcode = proc.poll()
            if retcode is not None:
                subprocesses.remove(proc)
        if not subprocesses:
            print("All subprocesses have terminated.")
        else:
            time.sleep(1)


if __name__ == "__main__":
    run()