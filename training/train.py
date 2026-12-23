#!/usr/bin/env python3
"""Train our own small person detector.

    python training/train.py --data data --out runs/person --start ssd/model.ckpt

The first part of the network is MobileNetV2. It starts from Google's SSD detector, which
already learned from COCO photos (transfer learning). On top of it sit two small detection
heads of our own, for middle-sized and for large people, which start from nothing.
If training is stopped, the same command continues from the last finished epoch.

Get the starting point first (188 MB), and unpack it:
https://storage.googleapis.com/download.tensorflow.org/models/object_detection/ssd_mobilenet_v2_coco_2018_03_29.tar.gz
"""
import argparse
import json
import math
import re
import sys
import time
from pathlib import Path

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

PROJECT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT / "vision"))
from detector import STRIDES, cell_centres, decode_people  # noqa: E402

STORED = 256  # the size of the photos that prepare.py saves
# The longest side of the people that each head learns, as a share of the picture. They overlap.
RANGES = {16: (0.0, 0.5), 32: (0.35, 2.0)}


# ---------------------------------------------------------------- the network

def block(x, channels, name):
    """A depthwise separable convolution, which needs far fewer multiplications."""
    x = layers.DepthwiseConv2D(3, padding="same", use_bias=False, name=name + "_dw")(x)
    x = layers.BatchNormalization(name=name + "_dw_bn")(x)
    x = layers.ReLU(6.0, name=name + "_dw_relu")(x)
    return point(x, channels, name + "_pw")


def point(x, channels, name):
    x = layers.Conv2D(channels, 1, use_bias=False, name=name)(x)
    x = layers.BatchNormalization(name=name + "_bn")(x)
    return layers.ReLU(6.0, name=name + "_relu")(x)


def build(size, channels=128):
    base = keras.applications.MobileNetV2(input_shape=(size, size, 3), include_top=False, weights=None)
    middle = base.get_layer("block_13_expand_relu").output  # cells of 16 pixels
    deep = base.output                                      # cells of 32 pixels
    p32 = point(deep, channels, "p32")
    p16 = layers.Add(name="p16_add")([point(middle, channels, "p16"),
                                      layers.UpSampling2D(2, name="p32_up")(p32)])
    scores, distances = [], []
    for stride, x in ((16, p16), (32, p32)):
        x = block(x, channels, f"head{stride}_a")
        x = block(x, channels, f"head{stride}_b")
        # Start with a low score everywhere, because most cells hold no person.
        score = layers.Conv2D(1, 1, bias_initializer=keras.initializers.Constant(-4.0),
                              name=f"head{stride}_score")(x)
        distance = layers.Conv2D(4, 1, bias_initializer=keras.initializers.Constant(1.0),
                                 name=f"head{stride}_distance")(x)
        scores.append(layers.Reshape((-1, 1), name=f"head{stride}_score_flat")(score))
        distances.append(layers.Reshape((-1, 4), name=f"head{stride}_distance_flat")(distance))
    return keras.Model(base.input, [
        layers.Concatenate(axis=1, name="scores")(scores),
        layers.Concatenate(axis=1, name="distances")(distances)])


def load_start(model, checkpoint):
    """Copy the MobileNetV2 weights out of Google's detector. Its layers have other names."""
    reader = tf.train.load_checkpoint(str(checkpoint))
    parts = {"kernel": "weights", "gamma": "BatchNorm/gamma", "beta": "BatchNorm/beta",
             "moving_mean": "BatchNorm/moving_mean", "moving_variance": "BatchNorm/moving_variance"}
    copied = 0
    for layer in model.layers:
        name = layer.name.removesuffix("_BN")
        if name in ("Conv1", "bn_Conv1"):
            source = "Conv"
        elif name in ("Conv_1", "Conv_1_bn"):
            source = "Conv_1"
        elif found := re.fullmatch(r"expanded_conv_(depthwise|project)", name):
            source = f"expanded_conv/{found[1]}"
        elif found := re.fullmatch(r"block_(\d+)_(expand|depthwise|project)", name):
            source = f"expanded_conv_{found[1]}/{found[2]}"
        else:
            continue
        for weight in layer.weights:
            part = parts[weight.name]
            if isinstance(layer, layers.DepthwiseConv2D):
                part = "depthwise_weights"
            weight.assign(reader.get_tensor(f"FeatureExtractor/MobilenetV2/{source}/{part}"))
            copied += 1
    assert copied == 260, copied


# ---------------------------------------------------------------- the photos

def augment(images, boxes, counts, size):
    """Random crops, zooms, mirror images and light changes, so that no photo is seen twice."""
    n = tf.shape(images)[0]
    # A window of 45% to 130% of the photo. Above 100% it adds a grey border.
    scale = tf.random.uniform([n], 0.45, 1.3)
    stretch = tf.exp(tf.random.uniform([n], -0.25, 0.25))
    w, h = scale * stretch, scale / stretch
    x = tf.random.uniform([n]) * (1 - w)
    y = tf.random.uniform([n]) * (1 - h)
    images = tf.image.crop_and_resize(tf.cast(images, tf.float32), tf.stack([y, x, y + h, x + w], 1),
                                      tf.range(n), [size, size], extrapolation_value=114.0)
    left = (boxes[..., 0] - x[:, None]) / w[:, None]
    top = (boxes[..., 1] - y[:, None]) / h[:, None]
    right = (boxes[..., 2] - x[:, None]) / w[:, None]
    bottom = (boxes[..., 3] - y[:, None]) / h[:, None]
    whole = (right - left) * (bottom - top)

    flip = tf.random.uniform([n]) < 0.5
    images = tf.where(flip[:, None, None, None], images[:, :, ::-1], images)
    left, right = (tf.where(flip[:, None], 1 - right, left), tf.where(flip[:, None], 1 - left, right))
    left, top, right, bottom = (tf.clip_by_value(v, 0.0, 1.0) for v in (left, top, right, bottom))
    visible = (right - left) * (bottom - top) / tf.maximum(whole, 1e-6)
    # Do not teach people who are mostly cut off by the crop.
    ignore = tf.maximum(boxes[..., 4], tf.cast(visible < 0.3, tf.float32))
    boxes = tf.stack([left, top, right, bottom, ignore], -1)

    # Brightness is changed as a power curve, which also makes convincing dark rooms.
    gamma = tf.exp(tf.random.uniform([n, 1, 1, 1], -0.7, 0.9))
    images = tf.pow(tf.clip_by_value(images / 255.0, 0.0, 1.0), gamma)
    grey = tf.reduce_mean(images, -1, keepdims=True)
    images = grey + (images - grey) * tf.random.uniform([n, 1, 1, 1], 0.4, 1.5)
    average = tf.reduce_mean(images, [1, 2, 3], keepdims=True)
    images = average + (images - average) * tf.random.uniform([n, 1, 1, 1], 0.6, 1.4)
    images = images * tf.random.uniform([n, 1, 1, 3], 0.9, 1.1)  # slight colour cast
    return tf.clip_by_value(images, 0.0, 1.0) * 2 - 1, boxes, counts


def batches(folder, split, size, batch):
    images = np.load(folder / f"{split}_images.npy", mmap_mode="r")
    info = np.load(folder / f"{split}_boxes.npz")
    usable = np.flatnonzero(info["good"])
    boxes, counts = info["boxes"], info["counts"]

    def load(index):
        return images[np.sort(index)], boxes[np.sort(index)], counts[np.sort(index)]

    def read(index):
        x, b, c = tf.numpy_function(load, [index], [tf.uint8, tf.float32, tf.int32])
        x.set_shape([batch, STORED, STORED, 3])
        b.set_shape([batch, boxes.shape[1], 5])
        c.set_shape([batch])
        return augment(x, b, c, size)

    data = tf.data.Dataset.from_tensor_slices(usable).shuffle(len(usable)).repeat()
    data = data.batch(batch, drop_remainder=True).map(read, num_parallel_calls=2)
    return data.prefetch(4), len(usable) // batch


# ---------------------------------------------------------------- what to learn

def overlap(a, b):
    """Return IoU and GIoU for boxes given as (left, top, right, bottom)."""
    shared = (tf.maximum(tf.minimum(a[..., 2], b[..., 2]) - tf.maximum(a[..., 0], b[..., 0]), 0)
              * tf.maximum(tf.minimum(a[..., 3], b[..., 3]) - tf.maximum(a[..., 1], b[..., 1]), 0))
    total = ((a[..., 2] - a[..., 0]) * (a[..., 3] - a[..., 1])
             + (b[..., 2] - b[..., 0]) * (b[..., 3] - b[..., 1]) - shared)
    around = ((tf.maximum(a[..., 2], b[..., 2]) - tf.minimum(a[..., 0], b[..., 0]))
              * (tf.maximum(a[..., 3], b[..., 3]) - tf.minimum(a[..., 1], b[..., 1])))
    iou = shared / tf.maximum(total, 1e-6)
    return iou, iou - (around - total) / tf.maximum(around, 1e-6)


def make_loss(size):
    centres, strides = cell_centres(size)
    low = tf.constant([RANGES[int(s)][0] * size for s in strides], tf.float32)
    high = tf.constant([RANGES[int(s)][1] * size for s in strides], tf.float32)
    centres, strides = tf.constant(centres), tf.constant(strides)

    def loss(boxes, counts, logits, distances):
        real = tf.sequence_mask(counts, tf.shape(boxes)[1])               # photos x people
        ignore = boxes[..., 4] > 0
        boxes = boxes[..., :4] * size
        x, y = centres[None, :, None, 0], centres[None, :, None, 1]       # cells in the middle axis
        left, top, right, bottom = (boxes[:, None, :, i] for i in range(4))
        inside = (x > left) & (x < right) & (y > top) & (y < bottom) & real[:, None]
        reach = 1.5 * strides[None, :, None]
        near = (tf.abs(x - (left + right) / 2) < reach) & (tf.abs(y - (top + bottom) / 2) < reach)
        longest = tf.maximum(right - left, bottom - top)
        fits = (longest >= low[None, :, None]) & (longest <= high[None, :, None])
        match = inside & near & fits & ~ignore[:, None]
        # A cell that could belong to several people belongs to the smallest one.
        area = tf.where(match, (right - left) * (bottom - top), 1e12)
        owner = tf.argmin(area, -1)
        positive = tf.reduce_any(match, -1)
        skip = tf.reduce_any(inside & ignore[:, None], -1) & ~positive

        truth = tf.gather(boxes, owner, batch_dims=1)
        sides = tf.nn.softplus(distances) * strides[None, :, None]
        guess = tf.concat([centres[None] - sides[..., :2], centres[None] + sides[..., 2:]], -1)
        iou, giou = overlap(guess, truth)
        chosen = tf.cast(positive, tf.float32)
        # The score learns how well the box fits, so that good boxes win in suppress().
        target = tf.stop_gradient(tf.maximum(iou, 0.0)) * chosen
        logits = logits[..., 0]
        focus = tf.square(tf.abs(tf.sigmoid(logits) - target))
        score_loss = focus * tf.nn.sigmoid_cross_entropy_with_logits(target, logits)
        score_loss *= tf.cast(~skip, tf.float32)
        amount = tf.maximum(tf.reduce_sum(chosen), 1.0)
        return tf.reduce_sum(score_loss) / amount, 2 * tf.reduce_sum((1 - giou) * chosen) / amount

    return loss


# ---------------------------------------------------------------- how good it is

def average_precision(results, minimum_share=0.0):
    """AP50 for people that cover at least minimum_share of the photo.

    results holds (boxes, scores, truth) for each photo. Smaller and ignored people count
    neither for nor against the model.
    """
    judged, positives = [], 0
    for boxes, scores, truth in results:
        share = (truth[:, 2] - truth[:, 0]) * (truth[:, 3] - truth[:, 1])
        ignore = (truth[:, 4] > 0) | (share < minimum_share)
        positives += int((~ignore).sum())
        used = np.zeros(len(truth), bool)
        for box, score in zip(boxes, scores):  # best score first
            w = np.minimum(box[2], truth[:, 2]) - np.maximum(box[0], truth[:, 0])
            h = np.minimum(box[3], truth[:, 3]) - np.maximum(box[1], truth[:, 1])
            shared = np.maximum(w, 0) * np.maximum(h, 0)
            own = (box[2] - box[0]) * (box[3] - box[1])
            iou = shared / np.maximum(own + share - shared, 1e-9)
            free = np.where(used | ignore, -1, iou)
            if len(truth) and free.max() >= 0.5:
                used[free.argmax()] = True
                judged.append((score, True))
            elif len(truth) and ((iou >= 0.5) & ignore).any():
                continue
            elif len(truth) and (shared / max(own, 1e-9))[truth[:, 4] > 0].max(initial=0) > 0.5:
                continue  # inside a crowd or an ignored person
            elif own < minimum_share:
                continue
            else:
                judged.append((score, False))
    judged.sort(key=lambda j: -j[0])
    correct = np.cumsum([j[1] for j in judged])
    recall = correct / max(positives, 1)
    precision = np.maximum.accumulate((correct / np.arange(1, len(judged) + 1))[::-1])[::-1]
    return float(np.sum(np.diff(np.concatenate([[0], recall])) * precision))


def evaluate(model, folder, size, limit=None):
    images = np.load(folder / "val2017_images.npy", mmap_mode="r")[:limit]
    info = np.load(folder / "val2017_boxes.npz")
    results = []
    for start in range(0, len(images), 50):
        batch = tf.image.resize(images[start:start + 50], [size, size], antialias=True)
        logits, distances = model(batch / 127.5 - 1.0, training=False)
        for i in range(len(batch)):
            boxes, scores = decode_people(logits[i].numpy(), distances[i].numpy(), size, 0.01)
            j = start + i
            results.append((boxes, scores, info["boxes"][j, :info["counts"][j]]))
    return average_precision(results), average_precision(results, 0.05)


# ---------------------------------------------------------------- training

def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--size", type=int, default=192)
    parser.add_argument("--start", type=Path, required=True, help="Google's SSD checkpoint")
    parser.add_argument("--epochs", type=int, default=7)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--rate", type=float, default=1e-3)
    parser.add_argument("--freeze-before", default="block_6_expand", help="first layer that learns")
    parser.add_argument("--steps", type=int, help="stop after this many steps, for a speed test")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    model = build(args.size)
    load_start(model, args.start)
    # The first layers find edges and textures, which the starting point already knows.
    # Leaving them as they are doubles the training speed on a computer without a GPU.
    for layer in model.layers:
        if layer.name == args.freeze_before:
            break
        layer.trainable = False
    data, per_epoch = batches(args.data, "train2017", args.size, args.batch)
    total = per_epoch * args.epochs
    loss = make_loss(args.size)
    # MobileNetV2 already knows a lot, so it learns 10 times more carefully than the new heads.
    new = [v for v in model.trainable_variables if v.path.startswith(("head", "p16", "p32"))]
    known = [v for v in model.trainable_variables if not v.path.startswith(("head", "p16", "p32"))]
    optimizers = []
    for variables in (new, known):
        optimizer = keras.optimizers.AdamW(args.rate, weight_decay=5e-4)
        optimizer.exclude_from_weight_decay(var_names=["bias", "gamma", "beta"])
        optimizer.build(variables)
        optimizers.append(optimizer)
    # A running average of the weights is steadier than the newest weights.
    average = build(args.size)
    average.set_weights(model.get_weights())
    step = tf.Variable(0, dtype=tf.int64)
    checkpoint = tf.train.Checkpoint(model=model, average=average, step=step,
                                     new=optimizers[0], known=optimizers[1])
    manager = tf.train.CheckpointManager(checkpoint, str(args.out / "checkpoints"), max_to_keep=2)
    if manager.latest_checkpoint:
        checkpoint.restore(manager.latest_checkpoint)
        print("continuing at step", int(step), flush=True)

    @tf.function
    def train(images, boxes, counts, keep):
        with tf.GradientTape() as tape:
            logits, distances = model(images, training=True)
            score_loss, box_loss = loss(boxes, counts, logits, distances)
            both = score_loss + box_loss
        gradients, _ = tf.clip_by_global_norm(tape.gradient(both, new + known), 10.0)
        optimizers[0].apply(gradients[:len(new)], new)
        optimizers[1].apply(gradients[len(new):], known)
        for slow, fast in zip(average.variables, model.variables):
            slow.assign(slow * keep + tf.cast(fast, slow.dtype) * (1 - keep))
        return score_loss, box_loss

    started, history = time.time(), []
    for images, boxes, counts in data:
        now = int(step)
        if now >= total or (args.steps and now >= args.steps):
            break
        warm = min(1.0, (now + 1) / 500)
        rate = args.rate * warm * (0.02 + 0.98 * (1 + math.cos(math.pi * now / total)) / 2)
        optimizers[0].learning_rate, optimizers[1].learning_rate = rate, rate / 10
        keep = min(0.9995, (1 + now) / (10 + now))
        history.append([float(v) for v in train(images, boxes, counts, tf.constant(keep, tf.float32))])
        step.assign_add(1)
        now += 1
        if now % 100 == 0:
            a, b = np.mean(history[-100:], 0)
            speed = len(history) * args.batch / (time.time() - started)
            print(f"step {now}/{total}  score {a:.3f}  box {b:.3f}  {speed:.0f} photos/s", flush=True)
        if now % per_epoch == 0 or now == total:
            manager.save()
            everyone, large = evaluate(average, args.data, args.size, None if now == total else 800)
            line = {"epoch": now / per_epoch, "ap50": round(everyone, 4), "ap50_large": round(large, 4)}
            print(line, flush=True)
            with open(args.out / "history.jsonl", "a") as f:
                f.write(json.dumps(line) + "\n")
    average.save_weights(str(args.out / "person.weights.h5"))
    (args.out / "settings.json").write_text(json.dumps({"size": args.size}))
    print("saved", args.out / "person.weights.h5")


if __name__ == "__main__":
    main()
