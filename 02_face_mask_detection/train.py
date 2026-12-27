import argparse
from pathlib import Path
import tensorflow as tf
from tensorflow.keras import layers, models

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data")
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=32)
    args = p.parse_argr()
    if args.epochs <= 0 or args.batch_size <= 0:
        raise SystemExit("--epochs and --batch-size must be positive integers.")
    root = Path(args.data)
    train_dir, val_dir = root / "train", root / "validation"
    for folder in [train_dir / "with_mask", train_dir / "without_mask",
                   val_dir / "with_mask", val_dir / "without_mask"]:
        if not folder.exists():
            raise SystemExit(f"Missing dataset folder: {folder}")

    train = tf.keras.utils.image_dataset_from_directory(
        train_dir, image_size=(128, 128), batch_size=args.batch_size,
        label_mode="binary", seed=42)
    val = tf.keras.utils.image_dataset_from_directory(
        val_dir, image_size=(128, 128), batch_size=args.batch_size,
        label_mode="binary", shuffle=False)
    class_names = train.class_names
    print("Class order:", class_names)

    aug = tf.keras.Sequential([
        layers.RandomFlip("horizontal"),
        layers.RandomRotation(0.08),
        layers.RandomZoom(0.1),
    ])
    model = models.Sequential([
        layers.Input((128, 128, 3)),
        aug,
        layers.Rescaling(1./255),
        layers.Conv2D(32, 3, activation="relu"), layers.MaxPooling2D(),
        layers.Conv2D(64, 3, activation="relu"), layers.MaxPooling2D(),
        layers.Conv2D(128, 3, activation="relu"), layers.MaxPooling2D(),
        layers.Flatten(), layers.Dense(128, activation="relu"),
        layers.Dropout(0.4), layers.Dense(1, activation="sigmoid")
    ])
    model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
    Path("outputs").mkdir(exist_ok=True)
    callbacks = [
        tf.keras.callbacks.EarlyStopping(patience=3, restore_best_weights=True),
        tf.keras.callbacks.ModelCheckpoint("outputs/face_mask_cnn.keras", save_best_only=True)
    ]
    model.fit(train, validation_data=val, epochs=args.epochs, callbacks=callbacks)
    loss, acc = model.evaluate(val)
    print(f"Validation accuracy: {acc:.4f}")

if __name__ == "__main__":
    main()
