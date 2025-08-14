import argparse, os, glob, pathlib
import numpy as np
from PIL import Image
import tensorflow as tf

def load_model(model_path):
    if model_path.endswith('.keras'):
        return tf.keras.models.load_model(model_path)
    # else assume SavedModel directory
    return tf.keras.models.load_model(model_path)

def prepare_image(path, img_size):
    img = Image.open(path).convert("RGB").resize((img_size, img_size))
    arr = np.array(img).astype("float32")
    arr = tf.keras.applications.mobilenet_v2.preprocess_input(arr)
    return np.expand_dims(arr, 0)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--saved-model", default="checkpoints/best_model.keras", help="Path to .keras file or SavedModel dir")
    ap.add_argument("--image", help="Single image path")
    ap.add_argument("--folder", help="Folder to scan for images (jpg/png)")
    ap.add_argument("--img-size", type=int, default=224)
    ap.add_argument("--threshold", type=float, default=0.5, help="probability threshold for positive class (dog)")
    ap.add_argument("--limit", type=int, default=0, help="limit number of files when using --folder")
    args = ap.parse_args()

    model = load_model(args.saved_model)
    class_names = ["cat","dog"]

    paths = []
    if args.image:
        paths = [args.image]
    elif args.folder:
        exts = ("*.jpg","*.jpeg","*.png")
        for ext in exts:
            paths.extend(glob.glob(os.path.join(args.folder, "**", ext), recursive=True))
        if args.limit and len(paths) > args.limit:
            paths = paths[:args.limit]
    else:
        raise SystemExit("Provide --image or --folder")

    for p in paths:
        x = prepare_image(p, args.img_size)
        prob = float(model.predict(x, verbose=0)[0][0])
        pred = class_names[1] if prob >= args.threshold else class_names[0]
        print(f"{p}: {pred} (dog_prob={prob:.3f})")

if __name__ == "__main__":
    main()
