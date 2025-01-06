import os
import tensorflow as tf
from keras.layers import (
    Conv2D, Activation, SpatialDropout2D, Conv2DTranspose, MaxPooling2D,
    concatenate, Input
)
from keras.models import Model
from keras.callbacks import Callback
from keras import backend as K, layers
import datetime
import math

# Allow GPU memory growth in order to avoid memory allocation errors
gpus = tf.config.list_physical_devices('GPU')
if gpus:
    try:
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
    except RuntimeError as e:
        print(e)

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

class CosineAnnealingScheduler(Callback):
    """
    Callback to implement a cosine annealing learning rate scheduler.

    Parameters:
    -----------
    T_max : int
        The maximum number of epochs.
    eta_max : float
        The maximum learning rate.
    eta_min : float, optional (default=0)
        The minimum learning rate.
    verbose : int, optional (default=0)
        Verbosity mode. 0 = silent, 1 = update messages.

    Methods:
    --------
    on_epoch_begin(epoch, logs=None):
        Called at the beginning of each epoch. Updates the learning rate using
        the cosine annealing schedule.

    on_epoch_end(epoch, logs=None):
        Called at the end of each epoch. Logs the current learning rate.

    References:
    -----------
        - [SGDR: Stochastic Gradient Descent with Warm Restarts](https://arxiv.org/abs/1608.03983)
    """

    def __init__(self, T_max: int, eta_max: float, eta_min: float = 0, verbose: int = 0):
        super(CosineAnnealingScheduler, self).__init__()
        self.T_max = T_max
        self.eta_max = eta_max
        self.eta_min = eta_min
        self.verbose = verbose

    def on_epoch_begin(self, epoch: int, logs: dict = None) -> None:
        """
        Called at the beginning of each epoch to adjust the learning rate using the cosine annealing schedule.

        Args:
            epoch (int): The current epoch number.
            logs (dict, optional): Additional information on the epoch. Defaults to None.

        Raises:
            ValueError: If the optimizer does not have a 'lr' attribute.
        """
        if not hasattr(self.model.optimizer, 'lr'):
            raise ValueError('Optimizer must have a "lr" attribute.')
        lr = self.eta_min + (self.eta_max - self.eta_min) * (1 + math.cos(math.pi * epoch / self.T_max)) / 2
        K.set_value(self.model.optimizer.lr, lr)
        if self.verbose > 0:
            print('\nEpoch %05d: CosineAnnealingScheduler setting learning '
                  'rate to %s.' % (epoch + 1, lr))

    def on_epoch_end(self, epoch: int, logs: dict = None) -> None:
        """
        Called at the end of each epoch during training.

        Args:
            epoch (int): The index of the epoch that has just completed.
            logs (dict, optional): A dictionary of logs from the training process. Defaults to None.

        Returns:
            None
        """
        logs = logs or {}
        logs['lr'] = K.get_value(self.model.optimizer.lr)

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
    scheduler : str
        The learning rate scheduler to use.
    """
    def __init__(self):
        self.input_shape = (1024, 512, 3)
        self.conv_dropout = 0.15
        self.normalization_groups = -1
        self.alpha_combined_loss = 0.4
        self.alpha_tversky_loss = 0.6
        self.patience = 5
        self.epochs = 100
        self.batch_size = 32
        self.initial_learning_rate = 0.01
        self.scheduler = 'CosineAnnealingScheduler'

class UNetModel:
    """
    A class used to represent a U-Net model for image segmentation.

    Attributes
    ----------
    input_shape : tuple
        The shape of the input images.
    conv_dropout : float
        The dropout rate for convolutional layers.
    normalization_groups : int
        The number of groups for group normalization.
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
    scheduler : object
        The learning rate scheduler.

    Methods
    -------
    conv_block(input, num_filters)
        Creates a convolutional block with specified number of filters.
    conv_transpose_block(input, num_filters)
        Creates a transposed convolutional block with specified number of filters.
    encoder_block(input, num_filters, w=0)
        Creates an encoder block with specified number of filters.
    decoder_block(input, skip_features, num_filters)
        Creates a decoder block with specified number of filters.
    build_unet()
        Builds the U-Net model.
    dice_coefficient(y_true, y_pred)
        Computes the Dice coefficient.
    tversky_loss(y_true, y_pred)
        Computes the Tversky loss.
    combined_loss(y_true, y_pred)
        Computes the combined loss (Tversky loss + Binary Cross-Entropy).
    set_callbacks(destination_dir)
        Sets the callbacks for model training.
    save_hyperparameters(destination_dir)
        Saves the hyperparameters to a file.
    save_model_summary(destination_dir)
        Saves the model summary to a file.
    train(train_dataset, validation_dataset, destination_dir='train_0')
        Trains the U-Net model on the given datasets.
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
        self.scheduler = params.scheduler

        self.model = self.build_unet()

    def conv_block(self, input: tf.Tensor, num_filters: int) -> tf.Tensor:
        """
        Creates a convolutional block with two convolutional layers, optional group normalization, 
        and ReLU activation functions.

        Args:
            input (tf.Tensor): Input tensor to the convolutional block.
            num_filters (int): Number of filters for the convolutional layers.

        Returns:
            tf.Tensor: Output tensor after applying the convolutional block.
        """
        x = Conv2D(num_filters, 3, padding="same")(input)
        if self.normalization_groups:
            x = GroupNormalization(groups=self.normalization_groups)(x)
        x = Activation("relu")(x)

        x = Conv2D(num_filters, 3, padding="same")(x)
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
        x = self.conv_block(input, num_filters)
        conv_dropout = w * self.conv_dropout
        if conv_dropout:
            x = SpatialDropout2D(rate=conv_dropout)(x)
        p = MaxPooling2D((2, 2))(x)
        return x, p

    def decoder_block(self, input: tf.Tensor, skip_features: tf.Tensor, num_filters: int) -> tf.Tensor:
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
        x = self.conv_block(x, num_filters)
        return x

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

        s1, p1 = self.encoder_block(inputs, 4)
        s2, p2 = self.encoder_block(p1, 16)
        s3, p3 = self.encoder_block(p2, 32)
        s4, p4 = self.encoder_block(p3, 64)
        s5, p5 = self.encoder_block(p4, 128)
        s6, p6 = self.encoder_block(p5, 256)

        b1 = self.conv_block(p6, 512)
        b1 = self.conv_block(b1, 512)
        b1 = SpatialDropout2D(rate=self.conv_dropout * 5)(b1)

        d1 = self.decoder_block(b1, s6, 256)
        d2 = self.decoder_block(d1, s5, 128)
        d3 = self.decoder_block(d2, s4, 64)
        d4 = self.decoder_block(d3, s3, 32)
        d5 = self.decoder_block(d4, s2, 16)
        d6 = self.decoder_block(d5, s1, 4)

        outputs = Conv2D(1, 1, padding="same", activation="sigmoid")(d6)

        model = Model(inputs, outputs)
        return model

    def dice_coefficient(self, y_true: tf.Tensor, y_pred: tf.Tensor) -> tf.Tensor:
        """
        Calculate the Dice coefficient, a measure of overlap between two samples.

        The Dice coefficient is defined as:
        Dice = (2 * |X ∩ Y|) / (|X| + |Y|)
        where X and Y are the sets of predicted and true values, respectively.

        Args:
            y_true (tf.Tensor): The ground truth binary tensor.
            y_pred (tf.Tensor): The predicted binary tensor.

        Returns:
            tf.Tensor: The Dice coefficient as a tensor.
        """
        intersection = tf.reduce_sum(y_true * y_pred)
        return (2. * intersection + 1e-6) / (tf.reduce_sum(y_true) + tf.reduce_sum(y_pred) + 1e-6)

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
        Computes the combined loss which is a weighted sum of Tversky loss and binary cross-entropy loss.

        Args:
            y_true (tf.Tensor): Ground truth tensor.
            y_pred (tf.Tensor): Predicted tensor.

        Returns:
            tf.Tensor: Combined loss value.
        """
        tversky = self.tversky_loss(y_true, y_pred)
        bce = tf.keras.losses.binary_crossentropy(y_true, y_pred)
        return self.alpha_combined_loss * tversky + (1 - self.alpha_combined_loss) * bce
    
    def set_callbacks(self, destination_dir: str) -> list[Callback]:
        """
        Sets up and returns a list of Keras callbacks for model training.

        Args:
            destination_dir (str): The directory where model checkpoints and logs will be saved.

        Returns:
            list[Callback]: A list of Keras callbacks including ModelCheckpoint, EarlyStopping, TensorBoard, 
                            and a custom CosineAnnealingScheduler.
        """
        callbacks = [
            tf.keras.callbacks.ModelCheckpoint(os.path.join(destination_dir, "best_model"),
                                               save_best_only=True,
                                               monitor='val_loss',
                                               mode='min',
                                               save_format='tf'),
            tf.keras.callbacks.EarlyStopping(patience=self.patience,
                                             monitor='val_loss',
                                             restore_best_weights=True),
            tf.keras.callbacks.TensorBoard(log_dir=os.path.join(destination_dir, 'logs'), update_freq='batch'),
            CosineAnnealingScheduler(T_max=self.epochs, eta_max=self.initial_learning_rate, eta_min=self.initial_learning_rate/100)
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

    def train(self, train_dataset: tf.data.Dataset, validation_dataset: tf.data.Dataset, destination_dir: str = 'train_0') -> tuple[float, float]:
        """
        Trains the model using the provided training and validation datasets.

        Args:
            train_dataset (tf.data.Dataset): The dataset used for training the model.
            validation_dataset (tf.data.Dataset): The dataset used for validating the model during training.
            destination_dir (str, optional): The directory where the model summary and hyperparameters will be saved. Defaults to 'train_0'.

        Returns:
            tuple[float, float]: A tuple containing the validation loss and validation dice coefficient.

        """
        self.model.compile(optimizer=tf.keras.optimizers.Adam(),
                           loss=self.combined_loss,
                           metrics=[self.dice_coefficient])

        self.save_model_summary(destination_dir)
        self.save_hyperparameters(destination_dir)

        callbacks = self.set_callbacks(destination_dir)

        history = self.model.fit(train_dataset,
                                 validation_data=validation_dataset,
                                 epochs=self.epochs,
                                 callbacks=callbacks)

        validation_loss, validation_dice = self.model.evaluate(validation_dataset)
        print(f"Validation Loss: {validation_loss:.4f}")
        print(f"Validation Dice Coefficient: {validation_dice:.4f}")

        K.clear_session()

        return validation_loss, validation_dice

def create_dataset(image_dir: str, mask_dir: str, batch_size: int) -> tuple[tf.data.Dataset, tf.data.Dataset]:
    """
    Creates TensorFlow datasets for training and validation from directories of images and masks.

    Args:
        image_dir (str): Directory containing image files with '.png' extension.
        mask_dir (str): Directory containing mask files with '.png' extension.
        batch_size (int): Number of samples per batch.

    Returns:
        tuple[tf.data.Dataset, tf.data.Dataset]: A tuple containing the training dataset and validation dataset.
    """
    image_files = sorted([
        os.path.join(image_dir, f) for f in os.listdir(image_dir)
        if f.endswith('.png')
    ])
    mask_files = sorted([
        os.path.join(mask_dir, f) for f in os.listdir(mask_dir)
        if f.endswith('.png')
    ])

    print("Number of images found: ", len(image_files))
    print("Number of masks found: ", len(mask_files))

    dataset = tf.data.Dataset.from_tensor_slices((image_files, mask_files))
    dataset = dataset.map(load_image_and_mask, num_parallel_calls=tf.data.AUTOTUNE).cache()
    dataset = dataset.shuffle(buffer_size=len(image_files))

    num_samples = len(image_files)
    train_size = int(0.8 * num_samples)
    val_size = int(0.2 * num_samples)

    train_dataset = dataset.take(train_size).batch(batch_size).prefetch(tf.data.AUTOTUNE)
    validation_dataset = dataset.skip(train_size).take(val_size).batch(batch_size).prefetch(tf.data.AUTOTUNE)

    return train_dataset, validation_dataset

def augment_image_and_mask(image: tf.Tensor, mask: tf.Tensor) -> tuple[tf.Tensor, tf.Tensor]:
    """
    Apply random augmentations to an image and its corresponding mask.

    The following augmentations are applied with a 50% chance each:
    - Flip the image and mask left to right.
    - Flip the image and mask up and down.
    - Adjust the brightness of the image.
    - Adjust the contrast of the image.

    Args:
        image (tf.Tensor): The input image tensor.
        mask (tf.Tensor): The corresponding mask tensor.

    Returns:
        tuple[tf.Tensor, tf.Tensor]: The augmented image and mask tensors.
    """
    if tf.random.uniform(()) > 0.5:
        image = tf.image.flip_left_right(image)
        mask = tf.image.flip_left_right(mask)
    if tf.random.uniform(()) > 0.5:
        image = tf.image.flip_up_down(image)
        mask = tf.image.flip_up_down(mask)
    if tf.random.uniform(()) > 0.5:
        image = tf.image.adjust_brightness(image, 0.1)
    if tf.random.uniform(()) > 0.5:
        image = tf.image.adjust_contrast(image, 1.2)
    return image, mask

def load_image_and_mask(image_file: tf.Tensor, mask_file: tf.Tensor) -> tuple[tf.Tensor, tf.Tensor]:
    """
    Loads and preprocesses an image and its corresponding mask.

    Args:
        image_file (tf.Tensor): A tensor representing the file path of the image.
        mask_file (tf.Tensor): A tensor representing the file path of the mask.

    Returns:
        tuple[tf.Tensor, tf.Tensor]: A tuple containing the preprocessed image and mask tensors.
            - image (tf.Tensor): The preprocessed image tensor with shape (1024, 512, 3) and pixel values normalized to [0, 1].
            - mask (tf.Tensor): The preprocessed mask tensor with shape (1024, 512, 1) and binary values (0 or 1).
    """
    image = tf.io.read_file(image_file)
    image = tf.image.decode_png(image, channels=3)
    image = tf.image.resize(image, (1024, 512))
    image = tf.cast(image, tf.float32) / 255.0

    mask = tf.io.read_file(mask_file)
    mask = tf.image.decode_png(mask, channels=1)
    mask = tf.image.resize(mask, (1024, 512))
    mask = tf.cast(mask > 127, tf.uint8)

    image, mask = augment_image_and_mask(image, mask)

    return image, mask

if __name__ == "__main__":
    min_loss = 1
    best_model = None

    image_dir = "/mnt/3dh/ai-share/users/dani/regular_segmentor/samples"
    mask_dir = "/mnt/3dh/ai-share/users/dani/regular_segmentor/annots"

    parameters = ModelParameters()

    train_dataset, validation_dataset = create_dataset(image_dir, mask_dir, parameters.batch_size)

    initial_learning_rates = [0.001, 0.0009, 0.0008, 0.0007, 0.0006, 0.0005]

    for initial_learning_rate in initial_learning_rates:
        current_time = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
        destination_dir = f"train_{current_time}"
        os.makedirs(destination_dir, exist_ok=True)
        log_file = os.path.join(destination_dir, 'log.txt')

        parameters.initial_learning_rate = initial_learning_rate

        try:
            unet_model = UNetModel(parameters)
            validation_loss, validation_dice = unet_model.train(train_dataset, validation_dataset, destination_dir)

            if validation_loss < min_loss:
                min_loss = validation_loss
                min_dice = validation_dice
                best_model = destination_dir

        except Exception as e:
            with open(log_file, 'a') as log:
                log.write(f"Error message: {str(e)}\n")
            print(f"Error occurred. Logged and continuing after a short delay.")

    print(f'Best model: {best_model}, Loss: {min_loss:.4f}, Dice: {min_dice:.4f}')
