import os
import tensorflow as tf
import tensorflow_addons as tfa
from keras.layers import (
    Conv2D, Activation, SpatialDropout2D, Conv2DTranspose, MaxPooling2D,
    concatenate, Input
)
from keras.models import Model
from keras.callbacks import Callback
from keras import backend as K, layers
import datetime
from dataclasses import dataclass
import numpy as np
from matplotlib import pyplot as plt
import cv2
from typing import List

tf.random.set_seed(42)

# Allow GPU memory growth in order to avoid memory allocation errors
gpus = tf.config.list_physical_devices('GPU')
if gpus:
    try:
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
    except RuntimeError as e:
        print(e)

class FixedTemperatureScaling(layers.Layer):
    def __init__(self, temperature=1.0, **kwargs):
        super(FixedTemperatureScaling, self).__init__(**kwargs)
        self.temperature = temperature

    def call(self, inputs):
        return tf.sigmoid(inputs / self.temperature)

class OverlayImage:
    thickness = 2
    alpha = 0.1
    prediction_color = (0, 255, 0)
    fn_color = (255, 0, 0)

    def __init__(self, image, mask, prediction, threshold_list=[0.5]):
        self.image = image
        self.mask = mask
        self.prediction = prediction
        self.threshold_list = threshold_list

    def binarize(self, image, threshold):
        return (image > threshold).astype(np.uint8)

    def compute_false_negatives(self, mask, prediction):
        return np.logical_and(mask == 1, prediction == 0).astype(np.uint8)

    def apply_overlay(self, rgb_image, overlay_image, color):
        overlay = rgb_image.copy()
        overlay_image = np.repeat(overlay_image, 3, axis=-1)
        overlay[overlay_image[:, :, 0] == 1] = color
        overlayed_image = cv2.addWeighted(overlay, self.alpha, rgb_image, 1 - self.alpha, 0)
        return np.clip(overlayed_image, 0, 1)

    def create_image(self):
        fig, axes = plt.subplots(1, len(self.threshold_list) + 1, figsize=(5 * len(self.threshold_list) + 1, 8))
        axes[0].imshow(self.image)

        for ax, t in zip(axes[1:], self.threshold_list):
            binarized_prediction = self.binarize(self.prediction, t)
            false_negatives = self.compute_false_negatives(self.mask, binarized_prediction)
            image_with_prediction = self.apply_overlay(self.image, binarized_prediction, self.prediction_color)
            final_image = self.apply_overlay(image_with_prediction, false_negatives, self.fn_color)
            ax.imshow(final_image)
            ax.set_title(f'Threshold: {t}')
            ax.axis('off')

        plt.tight_layout()

        return fig

class VisualizeSegmentationCallback(tf.keras.callbacks.Callback):
    """
    A custom Keras callback to visualize segmentation results at the end of each epoch.

    Args:
        val_data (tf.data.Dataset): The validation dataset containing images and their corresponding masks.
        destination_dir (str): The directory where the visualizations will be saved.
        num_images (int, optional): The number of images to visualize. Defaults to 5.
    """

    def __init__(self, val_data: tf.data.Dataset, destination_dir: str, num_images: int = 5):
        super().__init__()
        self.val_data = val_data
        self.destination_dir = destination_dir
        self.num_images = num_images

        os.makedirs(destination_dir, exist_ok=True)

    def on_epoch_end(self, epoch: int, logs: dict = None) -> None:
        images = []
        masks = []

        for x_batch, y_batch in self.val_data:
            for x, y in zip(x_batch, y_batch):
                images.append(x.numpy())
                masks.append(y.numpy())
                if len(images) == self.num_images:
                    break
            if len(images) == self.num_images:
                break

        images_array = np.array(images)
        preds = self.model.predict(images_array, verbose=0)
        fig, axs = plt.subplots(self.num_images, 3, figsize=(10, 3*self.num_images))

        for i in range(self.num_images):
            ax = axs[i, 0]
            img = images[i]
            if img.shape[-1] == 3:
                ax.imshow((img*255).astype(np.uint8))
            else:
                ax.imshow(img[..., 0], cmap='gray')
            ax.set_title("Input Image")
            ax.axis("off")

            ax = axs[i, 1]
            gt_mask = masks[i]
            if gt_mask.shape[-1] == 1:
                ax.imshow(gt_mask[...,0], cmap='gray', vmin=0, vmax=1)
            else:
                ax.imshow(np.argmax(gt_mask, axis=-1), cmap='gray')
            ax.set_title("Ground Truth")
            ax.axis("off")

            ax = axs[i, 2]
            pred_mask = preds[i, ...]
            im = ax.imshow(pred_mask[..., 0], cmap='jet', vmin=0, vmax=1)
            ax.set_title(f"Prediction (epoch {epoch+1})")
            ax.axis("off")

            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

        plt.tight_layout()
        plt.savefig(os.path.join(self.destination_dir, f"epoch_{epoch+1}.png"))
        plt.close(fig)

class SavePredictionsCallback(tf.keras.callbacks.Callback):
    """
    A custom Keras callback to save predictions on the test set every 5 epochs.

    Args:
        model_path (str): Path to the model.
        test_dataset (tf.data.Dataset): The test dataset.
        destination_dir (str): Directory to save the predictions.
        threshold_list (List[float]): List of thresholds for overlaying the predicted masks.
        max_image_number (int): Number of images to save predictions for. Defaults to 50.
    """
    def __init__(self, model_path: str, test_dataset: tf.data.Dataset, destination_dir: str, threshold_list: List[float], max_image_number: int = 50):
        super().__init__()
        self.model_path = model_path
        self.test_dataset = test_dataset
        self.destination_dir = destination_dir
        self.threshold_list = threshold_list
        self.max_image_number = max_image_number

    def on_epoch_end(self, epoch: int, logs: dict = None) -> None:
        if (epoch + 1) % 5 == 0:
            epoch_dir = os.path.join(self.destination_dir, f"epoch_{epoch + 1}")
            os.makedirs(epoch_dir, exist_ok=True)
            predict_and_save(self.model_path, self.test_dataset, epoch_dir, self.threshold_list, self.max_image_number)

class GroupNormalization(layers.Layer):
    """
    Group Normalization layer as described in the paper "Group Normalization" by Yuxin Wu and Kaiming He.
    Group Normalization divides the channels into groups and computes within each group the mean and variance for normalization.
    It is effective for small batch sizes and can be used as an alternative to Batch Normalization.

    Parameters:
    -----------
        groups (int): The number of groups to divide the channels into. Default is 32. If set to -1, the number of groups will be equal to the number of channels.
        epsilon (float): A small float added to variance to avoid dividing by zero. Default is 1e-5.
        **kwargs: Additional keyword arguments to be passed to the parent class.

    Attributes:
    -----------
        groups (int): The number of groups to divide the channels into.
        epsilon (float): A small float added to variance to avoid dividing by zero.
        gamma (tf.Variable): Scale parameter to be learned.
        beta (tf.Variable): Offset parameter to be learned.

    Methods:
    --------
        build(input_shape): Creates the scale and offset parameters.
        call(inputs): Applies group normalization to the inputs.
        get_config(): Returns the configuration of the layer.

    References:
    -----------
        - [Group Normalization](https://arxiv.org/abs/1803.08494)
    """
    def __init__(self, groups: int = 32, epsilon: float = 1e-5, **kwargs):
        super(GroupNormalization, self).__init__(**kwargs)
        self.groups = groups
        self.epsilon = epsilon

    def build(self, input_shape: tf.TensorShape) -> None:
        """
        Builds the layer by initializing the gamma and beta weights.

        Args:
            input_shape (tf.TensorShape): The shape of the input tensor. The last dimension represents the number of channels.

        Returns:
            None
        """
        channels = input_shape[-1]
        self.gamma = self.add_weight(name="gamma", shape=(1, 1, 1, channels), initializer="ones", trainable=True)
        self.beta = self.add_weight(name="beta", shape=(1, 1, 1, channels), initializer="zeros", trainable=True)

    def call(self, inputs: tf.Tensor) -> tf.Tensor:
        """
        Applies group normalization to the input tensor.

        Args:
            inputs (tf.Tensor): A 4D tensor with shape (N, H, W, C) where
                                N is the batch size,
                                H is the height,
                                W is the width,
                                C is the number of channels.

        Returns:
            tf.Tensor: A 4D tensor with the same shape as `inputs` after applying group normalization.
        """
        N, H, W, C = tf.shape(inputs)[0], tf.shape(inputs)[1], tf.shape(inputs)[2], tf.shape(inputs)[3]
        if self.groups == -1:
            G = C
        else:
            G = tf.minimum(self.groups, C)

        x = tf.reshape(inputs, [N, H, W, G, C // G])
        mean, var = tf.nn.moments(x, axes=[1, 2, 4], keepdims=True)
        x = (x - mean) / tf.sqrt(var + self.epsilon)

        x = tf.reshape(x, [N, H, W, C])

        return x * self.gamma + self.beta

    def get_config(self):
        """
        Returns the configuration of the GroupNormalization layer.

        This method overrides the `get_config` method of the parent class to include
        additional configuration parameters specific to the GroupNormalization layer.

        Returns:
            dict: A dictionary containing the configuration of the GroupNormalization layer,
                  including the number of groups and the epsilon value.
        """
        config = super(GroupNormalization, self).get_config()
        config.update({
            "groups": self.groups,
            "epsilon": self.epsilon,
        })
        return config

@dataclass
class ModelParameters:
    """
    A class to represent the parameters for a machine learning model.

    Attributes
    ----------
    input_shape : tuple
        The shape of the input data (height, width, channels).
    conv_dropout : float
        The dropout rate for convolutional layers.
    normalization_groups : int
        The number of groups for group normalization. If 0, group normalization is not used.
    alpha_combined_loss : float
        The weight for the combined loss function.
    alpha_tversky_loss : float
        The weight for the Tversky loss function.
    patience : int
        The number of epochs with no improvement after which training will be stopped.
    epochs : int
        The number of epochs to train the model.
    batch_size : int
        The number of samples per gradient update.
    initial_learning_rate : float
        The initial learning rate for the optimizer.
    decay_steps : int
        The number of steps to decay the learning rate.
    minimum_learning_rate : float
        The minimum learning rate for the optimizer.
    scheduler : str
        The learning rate scheduler to use.
    model_size : str
        The size of the model architecture (small, medium, or big).
    threshold : float
        The threshold value for binarizing the predictions.
    temperature : float
        The temperature value for scaling the logits.
    """
    input_shape: tuple = (1024, 512, 3)
    conv_dropout: float = 0.15
    normalization_groups: int = -1
    alpha_combined_loss: float = 0.4
    alpha_tversky_loss: float = 0.6
    patience: int = 5
    epochs: int = 100
    batch_size: int = 32
    initial_learning_rate: float = 0.001
    decay_steps: int = 3500
    minimum_learning_rate: float = 0.00001
    scheduler: tf.keras.optimizers.schedules.LearningRateSchedule = tf.keras.optimizers.schedules.CosineDecay(
        initial_learning_rate, decay_steps=decay_steps, alpha=minimum_learning_rate
    )
    model_size: str = 'big'
    threshold: float = 0.5
    temperature: float = 1.0

class UNetModel:
    """
    UNetModel is a class that implements a U-Net architecture for image segmentation tasks. 
    It supports different model sizes (small, medium, large) and includes methods for building 
    the model, defining custom loss functions, setting up training callbacks, and evaluating 
    the model's performance.

    Attributes:
        input_shape (tuple): The shape of the input images.
        conv_dropout (float): Dropout rate for convolutional layers.
        normalization_groups (int): Number of groups for group normalization.
        alpha_combined_loss (float): Weight for the combined loss function.
        alpha_tversky_loss (float): Alpha parameter for the Tversky loss function.
        patience (int): Number of epochs to wait for early stopping.
        epochs (int): Number of training epochs.
        batch_size (int): Size of the training batches.
        initial_learning_rate (float): Initial learning rate for the optimizer.
        decay_steps (int): Number of steps for learning rate decay.
        minimum_learning_rate (float): Minimum learning rate for the optimizer.
        scheduler (tf.keras.optimizers.schedules.LearningRateSchedule): Learning rate scheduler.
        threshold (float): Threshold value for binarizing the predictions.
        model (tf.keras.Model): The U-Net model.

    Methods:
        conv_block(self, input: tf.Tensor, num_filters: int) -> tf.Tensor: Creates a convolutional block.
        conv_transpose_block(self, input: tf.Tensor, num_filters: int) -> tf.Tensor: Creates a transposed convolution block.
        encoder_block(self, input: tf.Tensor, num_filters: int, w: float = 0) -> tuple[tf.Tensor, tf.Tensor]: Creates an encoder block.
        decoder_block(self, input: tf.Tensor, skip_features: tf.Tensor, num_filters: int) -> tf.Tensor: Creates a decoder block.
        build_unet_small(self) -> Model: Builds a small U-Net model.
        build_unet_medium(self) -> Model: Builds a medium U-Net model.
        build_unet(self) -> Model: Builds a large U-Net model.
        tversky_loss(self, y_true: tf.Tensor, y_pred: tf.Tensor) -> tf.Tensor: Computes the Tversky loss.
        combined_loss(self, y_true: tf.Tensor, y_pred: tf.Tensor) -> tf.Tensor: Computes the combined loss using Tversky loss and binary cross-entropy.
        set_callbacks(self, destination_dir: str, validation_dataset: tf.data.Dataset, test_dataset: tf.data.Dataset) -> list[Callback]: Sets up training callbacks.
        save_hyperparameters(self, destination_dir: str) -> None: Saves the model hyperparameters to a file.
        save_model_summary(self, destination_dir: str) -> None: Saves the model summary to a file.
        sensitivity(y_true: tf.Tensor, y_pred: tf.Tensor) -> tf.Tensor: Computes the sensitivity (recall) metric.
        iou(y_true: tf.Tensor, y_pred: tf.Tensor) -> tf.Tensor: Computes the Intersection over Union (IoU) metric.
        train(self, train_dataset: tf.data.Dataset, validation_dataset: tf.data.Dataset, test_dataset: tf.data.Dataset, destination_dir: str = 'train_0') -> tuple[float, float]: Trains the model and evaluates its performance on the test dataset.
    """
    def __init__(self, params: ModelParameters):
        self.input_shape = params.input_shape
        self.conv_dropout = params.conv_dropout
        self.normalization_groups = params.normalization_groups
        self.alpha_combined_loss = params.alpha_combined_loss
        self.alpha_tversky_loss = params.alpha_tversky_loss
        self.patience = params.patience
        self.epochs = params.epochs
        self.batch_size = params.batch_size
        self.initial_learning_rate = params.initial_learning_rate
        self.decay_steps = params.decay_steps
        self.minimum_learning_rate = params.minimum_learning_rate
        self.scheduler = params.scheduler
        self.threshold = params.threshold
        self.temperature = params.temperature

        if params.model_size == 'small':
            self.model = self.build_unet_small()
        elif params.model_size == 'medium':
            self.model = self.build_unet_medium()
        else:
            self.model = self.build_unet()

    def conv_block(self, input: tf.Tensor, num_filters: int, w: float = 0) -> tf.Tensor:
        """
        Creates a convolutional block with two convolutional layers, optional group normalization, 
        and ReLU activation functions.

        Args:
            input (tf.Tensor): Input tensor to the convolutional block.
            num_filters (int): Number of filters for the convolutional layers.
            w (float, optional): Weight for the spatial dropout rate. Default is 0.

        Returns:
            tf.Tensor: Output tensor after applying the convolutional block.
        """
        x = Conv2D(num_filters, 3, padding="same")(input)
        conv_dropout = w * self.conv_dropout
        if conv_dropout:
            x = SpatialDropout2D(rate=conv_dropout)(x)
        if self.normalization_groups:
            x = GroupNormalization(groups=self.normalization_groups)(x)
        x = Activation("relu")(x)

        x = Conv2D(num_filters, 3, padding="same")(x)
        conv_dropout = w * self.conv_dropout
        if conv_dropout:
            x = SpatialDropout2D(rate=conv_dropout)(x)
        if self.normalization_groups:
            x = GroupNormalization(groups=self.normalization_groups)(x)
        x = Activation("relu")(x)
        return x

    def conv_transpose_block(self, input: tf.Tensor, num_filters: int) -> tf.Tensor:
        """
        Applies a transposed convolution (also known as deconvolution) followed by optional group normalization.

        Args:
            input (tf.Tensor): The input tensor to the transposed convolution block.
            num_filters (int): The number of filters for the transposed convolution layer.

        Returns:
            tf.Tensor: The output tensor after applying the transposed convolution and optional group normalization.
        """
        x = Conv2DTranspose(num_filters, (2, 2), strides=2, padding="same")(input)
        if self.normalization_groups:
            x = GroupNormalization(groups=self.normalization_groups)(x)
        return x

    def encoder_block(self, input: tf.Tensor, num_filters: int, w: float = 0) -> tuple[tf.Tensor, tf.Tensor]:
        """
        Builds an encoder block consisting of a convolutional block followed by optional spatial dropout and max pooling.

        Args:
            input (tf.Tensor): Input tensor to the encoder block.
            num_filters (int): Number of filters for the convolutional block.
            w (float, optional): Weight for the spatial dropout rate. Default is 0.

        Returns:
            tuple[tf.Tensor, tf.Tensor]: A tuple containing the output tensor of the convolutional block and the pooled tensor.
        """
        x = self.conv_block(input, num_filters, w)
        p = MaxPooling2D((2, 2))(x)
        return x, p

    def decoder_block(self, input: tf.Tensor, skip_features: tf.Tensor, num_filters: int, w: float = 0) -> tf.Tensor:
        """
        Decoder block for the U-Net architecture.

        Args:
            input (tf.Tensor): Input tensor from the previous layer.
            skip_features (tf.Tensor): Tensor from the corresponding encoder block to concatenate with the input tensor.
            num_filters (int): Number of filters for the convolutional layers.

        Returns:
            tf.Tensor: Output tensor after applying the decoder block operations.
        """
        x = self.conv_transpose_block(input, num_filters)
        x = concatenate([x, skip_features], axis=3)
        x = self.conv_block(x, num_filters, w)
        return x

    def build_unet_small(self) -> Model:
        """
        Builds a U-Net model for image segmentation.

        The U-Net architecture consists of an encoder (downsampling path), a bottleneck,
        and a decoder (upsampling path). The encoder and decoder paths are symmetric,
        and skip connections are used to concatenate feature maps from the encoder to the decoder.

        Returns:
            Model: A Keras Model object representing the U-Net architecture.
        """
        inputs = Input(self.input_shape)

        s1, p1 = self.encoder_block(inputs, 4, w=0)
        s2, p2 = self.encoder_block(p1, 8, w=0)
        s3, p3 = self.encoder_block(p2, 16, w=1)
        s4, p4 = self.encoder_block(p3, 32, w=1)

        b1 = self.conv_block(p4, 64, w=1)
        # b1 = SpatialDropout2D(rate=self.conv_dropout)(b1)

        d1 = self.decoder_block(b1, s4, 32, w=1)
        d2 = self.decoder_block(d1, s3, 16, w=1)
        d3 = self.decoder_block(d2, s2, 8, w=0)
        d4 = self.decoder_block(d3, s1, 4, w=0)

        logits = Conv2D(1, 1, padding="same")(d4)

        outputs = FixedTemperatureScaling(temperature=self.temperature)(logits)

        model = Model(inputs, outputs, name="UNet_Small")
        return model

    def build_unet_medium(self) -> Model:
        """
        Builds a U-Net model for image segmentation.

        The U-Net architecture consists of an encoder (downsampling path), a bottleneck,
        and a decoder (upsampling path). The encoder and decoder paths are symmetric,
        and skip connections are used to concatenate feature maps from the encoder to the decoder.

        Returns:
            Model: A Keras Model object representing the U-Net architecture.
        """
        inputs = Input(self.input_shape)

        s1, p1 = self.encoder_block(inputs, 4, w=0)
        s2, p2 = self.encoder_block(p1, 16, w=0)
        s3, p3 = self.encoder_block(p2, 32, w=1)
        s4, p4 = self.encoder_block(p3, 64, w=1)
        s5, p5 = self.encoder_block(p4, 128, w=1)

        b1 = self.conv_block(p5, 256, w=1)
        # b1 = SpatialDropout2D(rate=self.conv_dropout)(b1)

        d1 = self.decoder_block(b1, s5, 128, w=1)
        d2 = self.decoder_block(d1, s4, 64, w=1)
        d3 = self.decoder_block(d2, s3, 32, w=1)
        d4 = self.decoder_block(d3, s2, 16, w=0)
        d5 = self.decoder_block(d4, s1, 4, w=0)

        logits = Conv2D(1, 1, padding="same")(d5)

        outputs = FixedTemperatureScaling(temperature=self.temperature)(logits)

        model = Model(inputs, outputs, name="UNet_Medium")
        return model

    def build_unet(self) -> Model:
        """
        Builds a U-Net model for image segmentation.

        The U-Net architecture consists of an encoder (downsampling path), a bottleneck,
        and a decoder (upsampling path). The encoder and decoder paths are symmetric,
        and skip connections are used to concatenate feature maps from the encoder to the decoder.

        Returns:
            Model: A Keras Model object representing the U-Net architecture.
        """
        inputs = Input(self.input_shape)

        s1, p1 = self.encoder_block(inputs, 4, w=0)
        s2, p2 = self.encoder_block(p1, 16, w=0)
        s3, p3 = self.encoder_block(p2, 32, w=0)
        s4, p4 = self.encoder_block(p3, 64, w=1)
        s5, p5 = self.encoder_block(p4, 128, w=1)
        s6, p6 = self.encoder_block(p5, 256, w=1)

        b1 = self.conv_block(p6, 512, w=1)
        # b1 = SpatialDropout2D(rate=self.conv_dropout)(b1)

        d1 = self.decoder_block(b1, s6, 256, w=1)
        d2 = self.decoder_block(d1, s5, 128, w=1)
        d3 = self.decoder_block(d2, s4, 64, w=1)
        d4 = self.decoder_block(d3, s3, 32, w=0)
        d5 = self.decoder_block(d4, s2, 16, w=0)
        d6 = self.decoder_block(d5, s1, 4, w=0)

        logits = Conv2D(1, 1, padding="same")(d6)

        outputs = FixedTemperatureScaling(temperature=self.temperature)(logits)

        model = Model(inputs, outputs, name="UNet_Big")
        return model

    def tversky_loss(self, y_true: tf.Tensor, y_pred: tf.Tensor) -> tf.Tensor:
        """
        Compute the Tversky loss between the true and predicted labels.

        The Tversky loss is a generalization of the Dice coefficient, which is used
        to measure the similarity between two sets. It is particularly useful for
        imbalanced datasets.

        Args:
            y_true (tf.Tensor): The ground truth labels.
            y_pred (tf.Tensor): The predicted labels.

        Returns:
            tf.Tensor: The computed Tversky loss.

        Notes:
            - The Tversky index is calculated as:
              Tversky = (|A ∩ B| + smooth) / (|A ∩ B| + alpha * |A - B| + (1 - alpha) * |B - A| + smooth)
            - The loss is then computed as 1 - Tversky index.
            - `alpha_tversky_loss` is a parameter that controls the balance between
              false positives and false negatives.
            - greater `alpha_tversky_loss` means more weight on false positives.
            - `smooth` is a small constant added to avoid division by zero.
        """
        y_true = tf.cast(y_true, tf.float32)
        y_pred = tf.cast(y_pred, tf.float32)
        y_pred = K.clip(y_pred, 1e-6, 1 - 1e-6)
        intersection = tf.reduce_sum(y_true * y_pred)
        fp = tf.reduce_sum((1 - y_true) * y_pred)
        fn = tf.reduce_sum(y_true * (1 - y_pred))
        tversky = (intersection + 1e-6) / (intersection + self.alpha_tversky_loss * fp + (1 - self.alpha_tversky_loss) * fn + 1e-6)
        return 1 - tversky

    def combined_loss(self, y_true: tf.Tensor, y_pred: tf.Tensor) -> tf.Tensor:
        """
        Computes the combined loss using Tversky loss and binary cross-entropy.
        alpha_combined_loss is a parameter that controls the balance between the two losses.

        Args:
            y_true (tf.Tensor): Ground truth tensor.
            y_pred (tf.Tensor): Predicted tensor.

        Returns:
            tf.Tensor: Combined loss value.
        """
        tversky = self.tversky_loss(y_true, y_pred)
        bce = tf.keras.losses.binary_crossentropy(y_true, y_pred)
        return self.alpha_combined_loss * tversky + (1 - self.alpha_combined_loss) * bce

    def set_callbacks(self, destination_dir: str, validation_dataset: tf.data.Dataset, test_dataset: tf.data.Dataset) -> list[Callback]:
        """
        Sets up and returns a list of Keras callbacks for model training.

        Args:
            destination_dir (str): The directory where model checkpoints and logs will be saved.
            validation_dataset (tf.data.Dataset): The validation dataset used for early stopping and visualization.
            test_dataset (tf.data.Dataset): The test dataset used for saving predictions.

        Returns:
            list[Callback]: A list of Keras callbacks including ModelCheckpoint, EarlyStopping, TensorBoard, 
                            VisualizeSegmentationCallback, and SavePredictionsCallback.
        """
        callbacks = [
            tf.keras.callbacks.ModelCheckpoint(os.path.join(destination_dir, "best_model"),
                                               save_best_only=True,
                                               monitor='val_loss',
                                               mode='min',
                                               save_format='tf'),
            tf.keras.callbacks.EarlyStopping(patience=self.patience,
                                             monitor='val_loss',
                                             restore_best_weights=True,
                                             mode='min'),
            tf.keras.callbacks.TensorBoard(log_dir=os.path.join(destination_dir, 'logs'), update_freq='batch'),
            VisualizeSegmentationCallback(
                val_data=validation_dataset, destination_dir=os.path.join(destination_dir, "samples_per_epoch")
            ),
            SavePredictionsCallback(
                model_path=os.path.join(destination_dir, "best_model"),
                test_dataset=test_dataset,
                destination_dir=os.path.join(destination_dir, "predictions_per_epoch"),
                threshold_list=[0.3, 0.6, 0.9]
            )
        ]
        return callbacks

    def save_hyperparameters(self, destination_dir: str) -> None:
        """
        Save the hyperparameters of the current instance to a text file.

        Args:
            destination_dir (str): The directory where the hyperparameters file will be saved.

        Returns:
            None
        """
        with open(os.path.join(destination_dir, 'hyperparameters.txt'), 'w') as f:
            for attr, value in self.__dict__.items():
                f.write(f"{attr}: {value}\n")

    def save_model_summary(self, destination_dir: str) -> None:
        """
        Saves the summary of the model to a text file in the specified directory.

        Args:
            destination_dir (str): The directory where the model summary file will be saved.

        Returns:
            None
        """
        with open(os.path.join(destination_dir, 'model_summary.txt'), 'w') as f:
            self.model.summary(print_fn=lambda x: f.write(x + '\n'))

    @staticmethod
    def sensitivity(y_true: tf.Tensor, y_pred: tf.Tensor, threshold: float = 0.5) -> tf.Tensor:
        """
        Calculate the sensitivity (recall) metric for binary classification.
        Sensitivity, also known as recall, is the ratio of true positives to the sum of true positives and false negatives.
        It measures the ability of the model to correctly identify positive instances.
        Recall = TP / (TP + FN)

        Args:
            y_true (tf.Tensor): The ground truth binary labels.
            y_pred (tf.Tensor): The predicted binary labels.
            threshold (float): The threshold value for binarizing the predictions.

        Returns:
            tf.Tensor: The sensitivity score.
        """
        y_true = tf.cast(y_true, tf.float32)
        y_pred = tf.cast(y_pred > threshold, tf.float32)

        true_positive = tf.reduce_sum(y_true * y_pred)
        false_negative = tf.reduce_sum(y_true * (1 - y_pred))

        return true_positive / (true_positive + false_negative + 1e-6)

    @staticmethod
    def iou(y_true: tf.Tensor, y_pred: tf.Tensor, threshold: float = 0.5) -> tf.Tensor:
        """
        Computes the Intersection over Union (IoU) metric.
        IoU is a common evaluation metric for semantic segmentation that measures the 
        overlap between the predicted segmentation map and the ground truth segmentation map.
        IoU = |X ∩ Y| / |X ∪ Y|

        Args:
            y_true (tf.Tensor): Ground truth binary segmentation map.
            y_pred (tf.Tensor): Predicted binary segmentation map.
            threshold (float): The threshold value for binarizing the predictions.

        Returns:
            tf.Tensor: IoU score as a float32 tensor.
        """
        y_true = tf.cast(y_true, tf.float32)
        y_pred = tf.cast(y_pred > threshold, tf.float32)

        intersection = tf.reduce_sum(y_true * y_pred)
        union = tf.reduce_sum(y_true) + tf.reduce_sum(y_pred) - intersection

        return intersection / (union + 1e-6)

    def train(
            self,
            train_dataset: tf.data.Dataset,
            validation_dataset: tf.data.Dataset,
            test_dataset: tf.data.Dataset,
            destination_dir: str = 'train_0'
    ) -> tuple[float, float]:
        """
        Trains the model using the provided training and validation datasets.

        Args:
            train_dataset (tf.data.Dataset): The dataset used for training the model.
            validation_dataset (tf.data.Dataset): The dataset used for validating the model during training.
            test_dataset (tf.data.Dataset): The dataset used for saving predictions during training.
            destination_dir (str, optional): The directory where the model summary and hyperparameters will be saved. Defaults to 'train_0'.

        Returns:
            tuple[float, float]: A tuple containing the test sensitivity and IoU scores.

        """
        self.model.compile(optimizer=tf.keras.optimizers.Adam(self.scheduler),
                           loss=self.combined_loss,
                           metrics=[
                               tf.keras.metrics.Recall(name='recall', thresholds=self.threshold),
                               tf.keras.metrics.BinaryIoU(name='iou', threshold=self.threshold)
                           ])

        self.save_model_summary(destination_dir)
        self.save_hyperparameters(destination_dir)

        callbacks = self.set_callbacks(destination_dir, validation_dataset, test_dataset)

        history = self.model.fit(train_dataset,
                                 validation_data=validation_dataset,
                                 epochs=self.epochs,
                                 callbacks=callbacks)

        return history

@dataclass
class DatasetParameters:
    """
    A class to represent the parameters for creating a dataset for training and validation.

    Attributes:
    -----------
    name (str): The name of the dataset.
    image_dir (str): The directory containing image files.
    mask_dir (str): The directory containing mask files.
    batch_size (int): The number of samples per batch.
    shuffle (bool): Whether to shuffle the dataset.
    train_ratio (float): The ratio of training samples.
    validation_ratio (float): The ratio of validation samples.
    threshold (float): The threshold value for binarizing the mask.
    log_dir (str): The directory to save the dataset parameters.
    """
    name: str
    image_dir: str
    mask_dir: str
    batch_size: int
    shuffle: bool = False
    train_ratio: float = None
    validation_ratio: float = None
    threshold: float = None
    log_dir: str = None

    def __post_init__(self):
        if self.log_dir:
            self.save_log(self.log_dir)

    def save_log(self, log_dir: str = None) -> None:
        """
        Save the dataset parameters to a log file.

        Args:
            log_dir (str): The directory to save the log file.

        Returns:
            None
        """
        with open(os.path.join(log_dir, f'dataset_parameters_{self.name}.txt'), 'w') as f:
            for attr, value in self.__dict__.items():
                f.write(f"{attr}: {value}\n")

def create_dataset(parameters: DatasetParameters) -> tuple[tf.data.Dataset, tf.data.Dataset]:
    """
    Creates TensorFlow datasets for training and validation from directories of images and masks.

    Args:
        parameters (DatasetParameters): An instance of DatasetParameters containing the dataset parameters.

    Returns:
        tuple[tf.data.Dataset, tf.data.Dataset]: A tuple containing the training dataset and validation dataset.
    """
    image_files = sorted([
        os.path.join(parameters.image_dir, f) for f in os.listdir(parameters.image_dir)
        if f.endswith('.png')
    ])
    mask_files = sorted([
        os.path.join(parameters.mask_dir, f) for f in os.listdir(parameters.mask_dir)
        if f.endswith('.png')
    ])

    print(f"Number of images found for {parameters.name}: ", len(image_files))
    print(f"Number of masks found {parameters.name}: ", len(mask_files))

    if parameters.name == 'train':
        dataset = tf.data.Dataset.from_tensor_slices((image_files, mask_files))
        dataset = dataset.map(
            lambda image_files, mask_files: load_image_and_mask(image_files, mask_files, threshold=parameters.threshold),
            num_parallel_calls=tf.data.AUTOTUNE
        ).cache()
        if parameters.shuffle:
            dataset = dataset.shuffle(buffer_size=len(image_files))

        num_samples = len(image_files)
        train_size = int(parameters.train_ratio * num_samples)
        val_size = int(parameters.validation_ratio * num_samples)

        train_dataset = dataset.take(train_size).batch(parameters.batch_size).prefetch(tf.data.AUTOTUNE)
        validation_dataset = dataset.skip(train_size).take(val_size).batch(parameters.batch_size).prefetch(tf.data.AUTOTUNE)

        return train_dataset, validation_dataset

    elif parameters.name == 'test':
        dataset = tf.data.Dataset.from_tensor_slices((image_files, mask_files))
        dataset = dataset.map(
            lambda image_files, mask_files: load_image_and_mask(image_files, mask_files, threshold=parameters.threshold, augment=False),
            num_parallel_calls=tf.data.AUTOTUNE
        ).cache()

        dataset = dataset.batch(parameters.batch_size).prefetch(tf.data.AUTOTUNE)
        return dataset, None

def augment_image_and_mask(image: tf.Tensor, mask: tf.Tensor, seed: int = 42) -> tuple[tf.Tensor, tf.Tensor]:
    """
    Apply random augmentations to an image and its corresponding mask.

    The following augmentations are applied with a 50% chance each:
    - Flip the image and mask left to right.
    - Flip the image and mask up and down.
    - Adjust the brightness of the image.
    - Adjust the contrast of the image.
    - Rotate the image and mask.
    - Zoom (scale) the image and mask.
    - Translate (shift) the image and mask.

    Args:
        image (tf.Tensor): The input image tensor.
        mask (tf.Tensor): The corresponding mask tensor.

    Returns:
        tuple[tf.Tensor, tf.Tensor]: The augmented image and mask tensors.
    """

    # Random flips
    if tf.random.uniform((), seed=seed) > 0.5:
        image = tf.image.flip_left_right(image)
        mask = tf.image.flip_left_right(mask)
    if tf.random.uniform((), seed=seed + 1) > 0.5:
        image = tf.image.flip_up_down(image)
        mask = tf.image.flip_up_down(mask)

    # Brightness and contrast adjustments
    if tf.random.uniform((), seed=seed + 2) > 0.5:
        image = tf.image.adjust_brightness(image, 0.1)
    if tf.random.uniform((), seed=seed + 3) > 0.5:
        image = tf.image.adjust_contrast(image, 1.2)

    # Random rotation (by ±15 degrees)
    if tf.random.uniform((), seed=seed + 4) > 0.5:
        angle = tf.random.uniform((), minval=-15, maxval=15) * (3.1415927 / 180.0)
        image = tfa.image.rotate(image, angle, fill_mode='nearest')
        mask = tfa.image.rotate(mask, angle, fill_mode='nearest')

    # Random zoom (scaling)
    if tf.random.uniform((), seed=seed + 5) > 0.5:
        zoom_factor = tf.random.uniform((), minval=1.0, maxval=1.2)  # Zoom in up to 20%
        img_shape = tf.shape(image)
        new_height = tf.cast(tf.cast(img_shape[0], tf.float32) / zoom_factor, tf.int32)
        new_width = tf.cast(tf.cast(img_shape[1], tf.float32) / zoom_factor, tf.int32)

        image = tf.image.resize_with_crop_or_pad(image, new_height, new_width)
        mask = tf.image.resize_with_crop_or_pad(mask, new_height, new_width)

        image = tf.image.resize(image, [img_shape[0], img_shape[1]])
        mask = tf.image.resize(mask, [img_shape[0], img_shape[1]], method=tf.image.ResizeMethod.NEAREST_NEIGHBOR)

    # Random translation (shifting)
    if tf.random.uniform((), seed=seed + 6) > 0.5:
        tx = tf.random.uniform((), minval=-10, maxval=10)
        ty = tf.random.uniform((), minval=-10, maxval=10)
        image = tfa.image.translate(image, [tx, ty], fill_mode='nearest')
        mask = tfa.image.translate(mask, [tx, ty], fill_mode='nearest')

    image = tf.clip_by_value(image, 0.0, 1.0)

    return image, mask

def load_image_and_mask(image_file: tf.Tensor, mask_file: tf.Tensor, threshold: float = None, augment: bool = True) -> tuple[tf.Tensor, tf.Tensor]:
    """
    Loads and preprocesses an image and its corresponding mask. The mask is binarized using the given threshold if provided.

    Args:
        image_file (tf.Tensor): A tensor representing the file path of the image.
        mask_file (tf.Tensor): A tensor representing the file path of the mask.
        threshold (float, optional): The threshold value for binarizing the mask. Default is None.
        augment (bool, optional): Whether to apply data augmentation. Default is True.

    Returns:
        tuple[tf.Tensor, tf.Tensor]: A tuple containing the preprocessed image and mask tensors.
            - image (tf.Tensor): The preprocessed image tensor with shape (1024, 512, 3) and pixel values normalized to [0, 1].
            - mask (tf.Tensor): The preprocessed mask tensor with shape (1024, 512, 1) and binary values (0 or 1).
    """
    image = tf.io.read_file(image_file)
    image = tf.image.decode_png(image, channels=3)
    image = tf.cast(image, tf.float32) / 255.0

    mask = tf.io.read_file(mask_file)
    mask = tf.image.decode_png(mask, channels=1)
    mask = tf.cast(mask, tf.float32) / 255.0
    if threshold:
        mask = tf.cast(mask > threshold, tf.uint8)

    if augment:
        image, mask = augment_image_and_mask(image, mask)

    image = tf.image.resize(image, (1024, 512))
    mask = tf.image.resize(mask, (1024, 512))

    return image, mask

def evaluate_on_test_data(model: tf.keras.Model, test_dataset: tf.data.Dataset, threshold: float = 0.5) -> tuple[float, float]:
    """
    Evaluates the given model on the test dataset and logs the results.

    Args:
        model (tf.keras.Model): The trained model to evaluate.
        test_dataset (tf.data.Dataset): The dataset to evaluate the model on.
        threshold (float, optional): The threshold value for binarizing the predictions. Default is 0.5.

    Returns:
        tuple[float, float]: A tuple containing the average sensitivity and IoU (Intersection over Union) of the model on the test dataset.
    """
    total_sensitivity = 0.0
    total_iou = 0.0

    for batch_idx, (batch_images, batch_masks) in enumerate(test_dataset, 1):
        pred_masks = model(batch_images, training=False)

        batch_sensitivity = UNetModel.sensitivity(batch_masks, pred_masks, threshold)
        batch_iou = UNetModel.iou(batch_masks, pred_masks, threshold)

        total_sensitivity += batch_sensitivity.numpy()
        total_iou += batch_iou.numpy()

        test_sensitivity = total_sensitivity / batch_idx
        test_iou = total_iou / batch_idx

    print(f"Test sensitivity: {test_sensitivity:.4f}, Test IoU: {test_iou:.4f}")

    return test_sensitivity, test_iou

def predict_and_save(model_path: str, dataset: tf.data.Dataset, destination_dir: str, threshold_list: List[float], max_image_number: int = None) -> None:
    """
    Predicts segmentation masks using a pre-trained model and saves the overlayed images.

    Args:
        model_path (str): Path to the pre-trained model.
        dataset (tf.data.Dataset): Dataset containing images and ground truth masks.
        destination_dir (str): Directory where the overlayed images will be saved.
        threshold_list (List[float]): List of thresholds for overlaying the predicted masks.
        max_image_number (int, optional): Maximum number of images to process. Default is None.

    Returns:
        None
    """
    os.makedirs(destination_dir, exist_ok=True)

    model = tf.keras.models.load_model(
        model_path, custom_objects={
            'GroupNormalization': GroupNormalization,
            'sensitivity': UNetModel.sensitivity,
            'iou': UNetModel.iou,
            'combined_loss': UNetModel.combined_loss
        },
        compile=False
    )

    images = []
    gt_masks = []
    predictions = []

    idx = 0
    for (image_batch, gt_mask_batch) in dataset:
        if max_image_number and idx >= max_image_number:
            break

        for image, gt_mask in zip(image_batch.numpy(), gt_mask_batch.numpy()):
            images.append(image)
            gt_masks.append(gt_mask)

        prediction_batch = model.predict(image_batch)
        for prediction in prediction_batch:
            predictions.append(prediction)
            idx += 1

    for idx, (image, gt_mask, prediction) in enumerate(zip(images, gt_masks, predictions)):
        overlayed_image = OverlayImage(image, gt_mask, prediction, threshold_list).create_image()
        overlayed_image.savefig(os.path.join(destination_dir, f"prediction_{idx}.png"))
        plt.close(overlayed_image)

def run():
    """
    Main training loop for segmentation model selection and evaluation.
    This function iterates over different model sizes and dataset configurations to train and evaluate segmentation models.
    For each configuration, it:
        - Prepares training, validation, and test datasets.
        - Sets up model parameters and learning rate scheduler.
        - Trains a UNet-based model and evaluates its performance on the test set.
        - Saves logs, predictions, and overlays for each run.
        - Tracks and reports the best model based on test sensitivity.
    Exceptions during training are logged, and the process continues with the next configuration.
    At the end, prints the best model directory along with its sensitivity and IoU scores.
    """
    max_sensitivity = 0
    best_model = None

    root_folder = f'N:\\daniel.kuttel\\Repos\\preview-module-segmentation-train'

    batch_size = 32
    threshold = 0.5
    patience = 5
    first_decay_steps = 1530
    alpha_combined_loss = 0.9
    modell_size_list = ['big', 'medium', 'small']
    alpha_tversky_loss = 0.3
    temperature = 2
    epoch = 30
    dropout = 0.2  # encoder and decoder dropout
    # should try different values for the temperature, eg 0.75 softer value may be better with a lower temperature
    dataset_list = [
        (0.5, 0.25, 3, ''),
        (0.5, 0.25, 3, '_v2')
    ]

    for modell_size in modell_size_list:
        for soft_value, softer_value, kernel_size, suffix in dataset_list:

            train_image_dir = f"{root_folder}\\dataset_soft\\train\\samples_wo_gel"
            train_mask_dir = f"{root_folder}\\dataset_soft\\train\\softer_annots_{soft_value}_{softer_value}_{kernel_size}{suffix}"

            test_image_dir = f"{root_folder}\\dataset_soft\\test\\samples"
            test_mask_dir = f"{root_folder}\\dataset_soft\\test\\softer_annots_{soft_value}_{softer_value}_{kernel_size}{suffix}"

            train_dataset_parameters = DatasetParameters(
                name='train',
                image_dir=train_image_dir,
                mask_dir=train_mask_dir,
                batch_size=batch_size,
                shuffle=True,
                train_ratio=0.8,
                validation_ratio=0.2
            )
            train_dataset, validation_dataset = create_dataset(train_dataset_parameters)

            test_dataset_parameters = DatasetParameters('test', test_image_dir, test_mask_dir, batch_size, threshold=0.95)
            test_dataset, _ = create_dataset(test_dataset_parameters)

            current_time = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
            destination_dir = f"train_{current_time}"
            os.makedirs(destination_dir, exist_ok=True)
            log_file = os.path.join(destination_dir, 'log.txt')
            train_dataset_parameters.save_log(destination_dir)
            test_dataset_parameters.save_log(destination_dir)

            parameters = ModelParameters()
            parameters.batch_size = batch_size
            parameters.epochs = epoch
            parameters.patience = patience
            parameters.decay_steps = first_decay_steps
            parameters.model_size = modell_size
            parameters.conv_dropout = dropout
            parameters.threshold = threshold
            parameters.alpha_combined_loss = alpha_combined_loss
            parameters.alpha_tversky_loss = alpha_tversky_loss
            parameters.temperature = temperature

            parameters.scheduler = tf.keras.optimizers.schedules.CosineDecay(
                parameters.initial_learning_rate,
                decay_steps=parameters.decay_steps,
                alpha=parameters.minimum_learning_rate
            )

            try:
                unet_model = UNetModel(parameters)
                history = unet_model.train(train_dataset, validation_dataset, test_dataset, destination_dir)
                test_sensitivity, test_iou = evaluate_on_test_data(unet_model.model, test_dataset, threshold)

                K.clear_session()

                predict_and_save(
                    os.path.join(destination_dir, 'best_model'),
                    test_dataset,
                    os.path.join(destination_dir, 'predictions'),
                    [0.3, 0.6, 0.9]  # also update in set_callbacks()
                )
                print(f"Overlayed predictions saved to {os.path.join(destination_dir, 'predictions')}")

                if test_sensitivity > max_sensitivity:
                    best_sensitivity = test_sensitivity
                    best_iou = test_iou
                    best_model = destination_dir

            except Exception as e:
                with open(log_file, 'a') as log:
                    log.write(f"Error message: {str(e)}\n")
                print(f"Error occurred. Logged and continuing after a short delay.")

    print(f'Best model: {best_model}, Sensitivity: {best_sensitivity:.4f}, IoU: {best_iou:.4f}')

if __name__ == "__main__":
    run()