import tensorflow as tf
from common import SPLIT_DIR, IMAGE_SIZE, BATCH_SIZE, SEED

augmentation = tf.keras.Sequential([
    tf.keras.layers.RandomFlip("horizontal"),
    tf.keras.layers.RandomRotation(0.05),
    tf.keras.layers.RandomZoom(0.10),
], name="data_augmentation")

def load_data(data_dir=SPLIT_DIR, augment=False):
    data_dir = str(data_dir)
    train_ds = tf.keras.utils.image_dataset_from_directory(
        f"{data_dir}/Train", image_size=IMAGE_SIZE, batch_size=BATCH_SIZE,
        label_mode="int", shuffle=True, seed=SEED
    )
    val_ds = tf.keras.utils.image_dataset_from_directory(
        f"{data_dir}/Validation", image_size=IMAGE_SIZE, batch_size=BATCH_SIZE,
        label_mode="int", shuffle=False
    )
    test_ds = tf.keras.utils.image_dataset_from_directory(
        f"{data_dir}/Test", image_size=IMAGE_SIZE, batch_size=BATCH_SIZE,
        label_mode="int", shuffle=False
    )

    class_names = train_ds.class_names
    if val_ds.class_names != class_names or test_ds.class_names != class_names:
        raise ValueError("Class folder order differs between Train, Validation, and Test.")

    if augment:
        train_ds = train_ds.map(
            lambda images, labels: (augmentation(images, training=True), labels),
            num_parallel_calls=tf.data.AUTOTUNE
        )

    return (
        train_ds.prefetch(tf.data.AUTOTUNE),
        val_ds.prefetch(tf.data.AUTOTUNE),
        test_ds.prefetch(tf.data.AUTOTUNE),
        class_names
    )
