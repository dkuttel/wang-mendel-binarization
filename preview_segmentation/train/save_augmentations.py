import os
import tensorflow as tf
from matplotlib import pyplot as plt

from preview_segmentation.train.main import DatasetParameters, create_dataset, augment_image_and_mask

def save_augmented_images(dataset: tf.data.Dataset, save_dir: str, num_images: int = 100):
    """
    Save augmented images and masks to the specified directory.

    Args:
        dataset (tf.data.Dataset): The dataset containing images and masks.
        save_dir (str): The directory where the augmented images will be saved.
        num_images (int, optional): The number of images to save. Default is 10.
    """
    os.makedirs(save_dir, exist_ok=True)
    for idx, (image, mask) in enumerate(dataset.take(num_images)):
        augmented_image, augmented_mask = augment_image_and_mask(image, mask)

        # Resize back to original shape
        augmented_image = tf.image.resize(augmented_image, (1024, 512))
        augmented_mask = tf.image.resize(augmented_mask, (1024, 512))

        plt.figure(figsize=(10, 5))

        plt.subplot(1, 2, 1)
        plt.title("Augmented Image")
        plt.imshow(augmented_image.numpy())
        plt.axis('off')

        plt.subplot(1, 2, 2)
        plt.title("Augmented Mask")
        plt.imshow(augmented_mask.numpy().squeeze(), cmap='gray')
        plt.axis('off')

        plt.savefig(os.path.join(save_dir, f"augmented_{idx}.png"))
        plt.close()


if __name__ == "__main__":
    root_folder = f'N:\\daniel.kuttel\\Repos\\preview-module-segmentation-train'
    batch_size = 32

    train_image_dir = f"{root_folder}\\dataset_soft\\train\\samples_wo_gel"
    train_mask_dir = f"{root_folder}\\dataset_soft\\train\\softer_annots_0.5_0.25"

    train_dataset_parameters = DatasetParameters(name='train',
                                                 image_dir=train_image_dir,
                                                 mask_dir=train_mask_dir,
                                                 batch_size=batch_size,
                                                 shuffle=True,
                                                 train_ratio=0.8,
                                                 validation_ratio=0.2)
    train_dataset, _ = create_dataset(train_dataset_parameters)

    # Unbatch the dataset to process individual images
    train_dataset = train_dataset.unbatch()

    # Ensure all images and masks are resized to the same shape
    train_dataset = train_dataset.map(lambda image, mask: (tf.image.resize(
        image, (1024, 512)), tf.image.resize(mask, (1024, 512))))

    save_dir = os.path.join(root_folder, 'augmented_images')
    save_augmented_images(train_dataset, save_dir)
