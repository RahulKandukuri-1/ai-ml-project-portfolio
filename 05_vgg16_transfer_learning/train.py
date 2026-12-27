import argparse
from pathlib import Path
import tensorflow as tf
import matplotlib.pyplot as plt
from tensorflow.keras import layers, models

IMAGE_SIZE = (160, 160)
BATCH_SIZE = 32
def make_dataset(images, labels, batch_size, training=False):
    """Resize and preprocess batches on the fly to avoid storing resized CIFAR-10 in RAM."""
    ds = tf.data.Dataset.from_tensor_slices((images, labels))
    if training:
        ds = ds.shuffle(10_000, reshuffle_each_iteration=True)
    ds = ds.batch(batch_size)

    def preprocess_batch(batch_images, batch_labels):
        batch_images = tf.image.resize(batch_images, IMAGE_SIZE)
        batch_images = tf.keras.applications.vgg16.preprocess_input(batch_images)
        return batch_images, batch_labels

    return ds.map(preprocess_batch, num_parallel_calls=tf.data.AUTOTUNE).prefetch(tf.data.AUTOTUNE)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=5, help="Feature-extraction training epochs")
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    args = parser.parse_argr()
    if args.batch_size <= 0 or args.epochs <= 0:
        raise SystemExit("--batch-size and --epochs must be positive integers.")

    (x_train, y_train), (x_test, y_test) = tf.keras.datasets.cifar10.load_data()
    y_train, y_test = y_train.squeeze(), y_test.squeeze()

    # Hold out a validation slice. The source images remain uint8 in RAM.
    x_fit, y_fit = x_train[:-5000], y_train[:-5000]
    x_val, y_val = x_train[-5000:], y_train[-5000:]
    train_ds = make_dataset(x_fit, y_fit, args.batch_size, training=True)
    val_ds = make_dataset(x_val, y_val, args.batch_size)
    test_ds = make_dataset(x_test, y_test, args.batch_size)

    base = tf.keras.applications.VGG16(
        include_top=False, weights="imagenet", input_shape=(*IMAGE_SIZE, 3)
    )
    base.trainable = False

    inputs = layers.Input((*IMAGE_SIZE, 3))
    features = base(inputs, training=False)
    x = layers.GlobalAveragePooling2D()(features)
    x = layers.Dense(256, activation="relu")(x)
    x = layers.Dropout(0.4)(x)
    outputs = layers.Dense(10, activation="softmax")(x)
    model = models.Model(inputs, outputs)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    first_history = model.fit(
        train_ds, validation_data=val_ds, epochs=args.epochs, verbose=1
    )

    # Fine-tune only block5 using a smaller learning rate.
    base.trainable = True
    for layer in base.layers:
        layer.trainable = layer.name.startswith("block5")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(1e-5),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    fine_tune_epochs = max(1, args.epochs // 2)
    second_history = model.fit(
        train_ds, validation_data=val_ds, epochs=fine_tune_epochs, verbose=1
    )

    loss, accuracy = model.evaluate(test_ds, verbose=1)
    print(f"Test loss: {loss:.4f} | Test accuracy: {accuracy:.4f}")

    output_dir = Path("outputs")
    output_dir.mkdir(exist_ok=True)
    model.save(output_dir / "vgg16_cifar10.keras")

    train_acc = first_history.history["accuracy"] + second_history.history["accuracy"]
    val_acc = first_history.history["val_accuracy"] + second_history.history["val_accuracy"]
    plt.figure(figsize=(8, 4))
    plt.plot(train_acc, label="Training accuracy")
    plt.plot(val_acc, label="Validation accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "training_accuracy.png")
    plt.close()
    print(f"Saved model and training plot in {output_dir.resolve()}")


if __name__ == "__main__":
    main()
