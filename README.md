# Cats vs Dogs — Transfer Learning Starter (TensorFlow / Keras)

This starter trains a binary image classifier (cat vs dog) using **MobileNetV2** transfer learning.
It expects your data in the following structure (JPEG/PNG images):

```
dataset/
  train/
    cats/
    dogs/
  val/
    cats/
    dogs/
  test/
    cats/
    dogs/
```

## Quickstart

1) Create and activate a virtual environment, then install requirements:
```
python -m venv .venv && source .venv/bin/activate  # (On Windows: .venv\Scripts\activate)
pip install -r requirements.txt
```

2) Put your images into the `dataset/` folder as shown above (or let the script auto-download TFDS).

3) Train the model:
```
python train.py --epochs 5 --img-size 224 --batch-size 32 --lr 0.0005
```

- Add `--use-tfds` to download and use the TFDS "cats_vs_dogs" dataset (requires internet on first run):
```
python train.py --use-tfds --epochs 3
```

4) Evaluate / predict on a folder or single image:
```
python predict.py --image path/to/image.jpg
python predict.py --folder dataset/test --limit 20
```

5) (Optional) Export a TensorFlow Lite model:
```
python export_tflite.py --saved-model checkpoints/best_model
```

Artifacts:
- Best Keras model: `checkpoints/best_model.keras`
- SavedModel dir: `checkpoints/best_model/`
- TFLite model (if exported): `checkpoints/model.tflite`

## Notes
- For small datasets, start with 3–5 epochs to sanity-check the pipeline.
- Unfreeze more layers (`--unfreeze`) after a few epochs to fine-tune.
- If you run out of VRAM/CPU, lower `--batch-size` or `--img-size`.
