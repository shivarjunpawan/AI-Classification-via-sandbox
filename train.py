import argparse, os, math, pathlib
import numpy as np
from tqdm import tqdm
import tensorflow as tf

AUTOTUNE = tf.data.AUTOTUNE

def build_datasets_from_dir(root, img_size, batch_size):
    def make_ds(sub):
        return tf.keras.preprocessing.image_dataset_from_directory(
            os.path.join(root, sub),
            image_size=(img_size, img_size),
            batch_size=batch_size,
            label_mode="binary",
            shuffle=True
        )
    train_ds = make_ds("train")
    val_ds   = make_ds("val")
    class_names = train_ds.class_names
    # cache + prefetch
    train_ds = train_ds.map(lambda x,y: (tf.keras.applications.mobilenet_v2.preprocess_input(tf.image.resize(x, (img_size, img_size))), y), num_parallel_calls=AUTOTUNE).cache().prefetch(AUTOTUNE)
    val_ds   = val_ds.map(lambda x,y: (tf.keras.applications.mobilenet_v2.preprocess_input(tf.image.resize(x, (img_size, img_size))), y), num_parallel_calls=AUTOTUNE).cache().prefetch(AUTOTUNE)
    return train_ds, val_ds, class_names

def build_datasets_from_tfds(img_size, batch_size):
    import tensorflow_datasets as tfds
    (train_split, val_split) = ("train[:80%]", "train[80%:]")
    ds_train = tfds.load("cats_vs_dogs", split=train_split, as_supervised=True)
    ds_val   = tfds.load("cats_vs_dogs", split=val_split, as_supervised=True)
    def prep(image, label):
        image = tf.image.resize(image, (img_size, img_size))
        image = tf.keras.applications.mobilenet_v2.preprocess_input(image)
        label = tf.cast(tf.equal(label, 1), tf.float32)  # 1=dog -> positive class
        return image, tf.expand_dims(label, -1)
    ds_train = ds_train.map(prep, num_parallel_calls=AUTOTUNE).shuffle(2048).batch(batch_size).prefetch(AUTOTUNE)
    ds_val   = ds_val.map(prep, num_parallel_calls=AUTOTUNE).batch(batch_size).prefetch(AUTOTUNE)
    class_names = ["cat","dog"]
    return ds_train, ds_val, class_names

def build_model(img_size, unfreeze=False):
    base = tf.keras.applications.MobileNetV2(
        input_shape=(img_size, img_size, 3),
        include_top=False,
        weights="imagenet"
    )
    base.trainable = False
    inputs = tf.keras.Input(shape=(img_size, img_size, 3))
    x = base(inputs, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(0.2)(x)
    outputs = tf.keras.layers.Dense(1, activation="sigmoid")(x)
    model = tf.keras.Model(inputs, outputs)

    model.compile(
        optimizer=tf.keras.optimizers.Adam(),
        loss="binary_crossentropy",
        metrics=[tf.keras.metrics.BinaryAccuracy(name="acc"),
                 tf.keras.metrics.AUC(name="auc")]
    )
    if unfreeze:
        # Fine-tune last 20% of layers
        for layer in base.layers[int(len(base.layers)*0.8):]:
            if not isinstance(layer, tf.keras.layers.BatchNormalization):
                layer.trainable = True
        model.compile(
            optimizer=tf.keras.optimizers.Adam(1e-5),
            loss="binary_crossentropy",
            metrics=[tf.keras.metrics.BinaryAccuracy(name="acc"),
                     tf.keras.metrics.AUC(name="auc")]
        )
    return model

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset-dir", default="dataset", help="root dataset folder with train/ val/ subfolders")
    ap.add_argument("--use-tfds", action="store_true", help="use TFDS cats_vs_dogs (internet on first run)")
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--img-size", type=int, default=224)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--unfreeze", action="store_true", help="unfreeze part of the base model to fine-tune")
    ap.add_argument("--outdir", default="checkpoints")
    args = ap.parse_args()

    tf.keras.backend.clear_session()
    tf.random.set_seed(42)

    os.makedirs(args.outdir, exist_ok=True)

    if args.use_tfds:
        train_ds, val_ds, class_names = build_datasets_from_tfds(args.img_size, args.batch_size)
    else:
        if not os.path.exists(os.path.join(args.dataset_dir, "train")):
            raise SystemExit(f"Expected '{args.dataset_dir}/train' etc. Please create the folder structure or use --use-tfds.")
        train_ds, val_ds, class_names = build_datasets_from_dir(args.dataset_dir, args.img_size, args.batch_size)

    model = build_model(args.img_size, unfreeze=args.unfreeze)
    # Set learning rate
    model.optimizer.learning_rate.assign(args.lr)

    ckpt_path = os.path.join(args.outdir, "best_model.keras")
    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(ckpt_path, monitor="val_auc", save_best_only=True, mode="max"),
        tf.keras.callbacks.EarlyStopping(patience=3, restore_best_weights=True, monitor="val_auc", mode="max")
    ]

    history = model.fit(train_ds, validation_data=val_ds, epochs=args.epochs, callbacks=callbacks)
    # Save a SavedModel copy too
    saved_dir = os.path.join(args.outdir, "best_model")
    model.export(saved_dir)
    print(f"Saved best Keras model to: {ckpt_path}")
    print(f"SavedModel exported to: {saved_dir}")
    print(f"Class names: {class_names}")

if __name__ == "__main__":
    main()
