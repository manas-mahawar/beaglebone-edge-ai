#!/usr/bin/env python3
"""Turn the trained network into an 8-bit TensorFlow Lite model for the BeagleBone.

    python training/export.py --run runs/person --data data --out models/person.tflite

Quantization stores every number as a whole number from -128 to 127 with a scale. The
model gets 4 times smaller, and the processor calculates several numbers at once. The
converter needs sample photos, to see which range of values each layer produces.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import tensorflow as tf
from tensorflow.python.framework.convert_to_constants import convert_variables_to_constants_v2

from train import average_precision, build

from detector import decode_people  # train.py makes the vision folder importable


def samples(folder, size, count=300):
    images = np.load(folder / "train2017_images.npy", mmap_mode="r")
    for i in np.linspace(0, len(images) - 1, count).astype(int):
        yield [tf.image.resize(images[i:i + 1], [size, size], antialias=True) / 127.5 - 1.0]


def accuracy(path, folder, size):
    """AP50 of a .tflite file on the test photos: everyone, and people over 5% of the photo."""
    runner = tf.lite.Interpreter(model_path=str(path), num_threads=4)
    runner.allocate_tensors()
    source, outputs = runner.get_input_details()[0], runner.get_output_details()
    images = np.load(folder / "val2017_images.npy", mmap_mode="r")
    info = np.load(folder / "val2017_boxes.npz")
    results = []
    for i in range(len(images)):
        x = (tf.image.resize(images[i:i + 1], [size, size], antialias=True) / 127.5 - 1.0).numpy()
        if source["dtype"] == np.int8:
            scale, zero = source["quantization"]
            x = np.clip(np.round(x / scale + zero), -128, 127).astype(np.int8)
        runner.set_tensor(source["index"], x)
        runner.invoke()
        raw = {}
        for output in outputs:
            values = runner.get_tensor(output["index"]).astype(np.float32)
            if output["dtype"] == np.int8:
                scale, zero = output["quantization"]
                values = (values - zero) * scale
            raw[values.shape[-1]] = values
        boxes, scores = decode_people(raw[1], raw[4], size, 0.01)
        results.append((boxes, scores, info["boxes"][i, :info["counts"][i]]))
    return average_precision(results), average_precision(results, 0.05)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    settings = json.loads((args.run / "settings.json").read_text())
    model = build(settings["size"])
    model.load_weights(str(args.run / "person.weights.h5"))

    # Fix the batch to one photo, so that every size is known in advance. If any size is left
    # open, XNNPACK refuses the whole model and it silently runs on slower code.
    run = tf.function(lambda photo: model(photo, training=False),
                      input_signature=[tf.TensorSpec([1, *model.input_shape[1:]], tf.float32)])
    frozen = convert_variables_to_constants_v2(run.get_concrete_function())
    for name, whole in (("float", False), ("8-bit", True)):
        converter = tf.lite.TFLiteConverter.from_concrete_functions([frozen])
        path = args.out.with_suffix(".float.tflite")
        if whole:
            path = args.out
            converter.optimizations = [tf.lite.Optimize.DEFAULT]
            converter.representative_dataset = lambda: samples(args.data, settings["size"])
            converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
            converter.inference_input_type = converter.inference_output_type = tf.int8
        path.write_bytes(converter.convert())
        everyone, large = accuracy(path, args.data, settings["size"])
        print(f"{name:6} {path.stat().st_size / 1e6:.2f} MB  AP50 {everyone:.1%}  "
              f"people over 5% of the photo {large:.1%}", flush=True)


if __name__ == "__main__":
    main()
