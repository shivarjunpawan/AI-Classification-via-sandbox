import argparse, os
import tensorflow as tf

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--saved-model", default="checkpoints/best_model", help="SavedModel directory to convert")
    ap.add_argument("--out", default="checkpoints/model.tflite")
    args = ap.parse_args()

    converter = tf.lite.TFLiteConverter.from_saved_model(args.saved_model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    tflite_model = converter.convert()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "wb") as f:
        f.write(tflite_model)
    print(f"Exported: {args.out}")

if __name__ == "__main__":
    main()
