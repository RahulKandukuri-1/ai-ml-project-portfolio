import argparse
from pathlib import Path
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
from tensorflow.keras import layers

LATENT = 100
def make_generator():
    return tf.keras.Sequential([
        layers.Input((LATENT,)),
        layers.Dense(7*7*256, use_bias=False),
        layers.BatchNormalization(), layers.LeakyReLU(),
        layers.Reshape((7, 7, 256)),
        layers.Conv2DTranspose(128, 5, strides=1, padding="same", use_bias=False),
        layers.BatchNormalization(), layers.LeakyReLU(),
        layers.Conv2DTranspose(64, 5, strides=2, padding="same", use_bias=False),
        layers.BatchNormalization(), layers.LeakyReLU(),
        layers.Conv2DTranspose(1, 5, strides=2, padding="same", activation="tanh")
    ])

def make_discriminator():
    return tf.keras.Sequential([
        layers.Input((28, 28, 1)),
        layers.Conv2D(64, 5, strides=2, padding="same"),
        layers.LeakyReLU(), layers.Dropout(0.3),
        layers.Conv2D(128, 5, strides=2, padding="same"),
        layers.LeakyReLU(), layers.Dropout(0.3),
        layers.Flatten(), layers.Dense(1)
    ])

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch-size", type=int, default=256)
    args = p.parse_args()
    if args.epochs <= 0 or args.batch_size <= 0 or args.batch_size > 60000:
        raise SystemExit("--epochs must be positive and --batch-size must be between 1 and 60000.")
    (x_train, _), _ = tf.keras.datasets.mnist.load_data()
    x_train = (x_train.astype("float32") - 127.5) / 127.5
    x_train = x_train[..., None]
    ds = tf.data.Dataset.from_tensor_slices(x_train).shuffle(60000).batch(args.batch_size, drop_remainder=True)

    gen, disc = make_generator(), make_discriminator()
    bce = tf.keras.losses.BinaryCrossentropy(from_logits=True)
    g_opt, d_opt = tf.keras.optimizers.Adam(1e-4), tf.keras.optimizers.Adam(1e-4)

    @tf.function
    def train_step(real):
        noise = tf.random.normal([args.batch_size, LATENT])
        with tf.GradientTape() as gt, tf.GradientTape() as dt:
            fake = gen(noise, training=True)
            real_out = disc(real, training=True)
            fake_out = disc(fake, training=True)
            g_loss = bce(tf.ones_like(fake_out), fake_out)
            d_loss = bce(tf.ones_like(real_out), real_out) + bce(tf.zeros_like(fake_out), fake_out)
        g_grad = gt.gradient(g_loss, gen.trainable_variables)
        d_grad = dt.gradient(d_loss, disc.trainable_variables)
        g_opt.apply_gradients(zip(g_grad, gen.trainable_variables))
        d_opt.apply_gradients(zip(d_grad, disc.trainable_variables))
        return g_loss, d_loss

    out = Path("outputs"); out.mkdir(exist_ok=True)
    for epoch in range(args.epochs):
        gl, dl = [], []
        for batch in ds:
            g, d = train_step(batch)
            gl.append(float(g)); dl.append(float(d))
        print(f"Epoch {epoch+1}/{args.epochs} | G loss {np.mean(gl):.4f} | D loss {np.mean(dl):.4f}")
        if (epoch + 1) % 5 == 0 or epoch == 0:
            noise = tf.random.normal([16, LATENT])
            samples = gen(noise, training=False).numpy()
            fig, axes = plt.subplots(4, 4, figsize=(5, 5))
            for ax, img in zip(axes.flat, samples):
                ax.imshow(img.squeeze(), cmap="gray", vmin=-1, vmax=1); ax.axis("off")
            fig.savefig(out / f"samples_epoch_{epoch+1:03d}.png", bbox_inches="tight")
            plt.close(fig)
    gen.save(out / "generator.keras")
    print("Saved generator and sample grids in outputs/")

if __name__ == "__main__":
    main()
