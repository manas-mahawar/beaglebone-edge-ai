"""Object detection with TensorFlow Lite. Used by the other scripts.

It runs two kinds of model: SSD models, which do every step themselves, and our own person
detector (see training/), which leaves the last steps to decode_people below.
"""
import numpy as np
from PIL import Image, ImageDraw

try:  # the current name of the TensorFlow Lite runtime
    from ai_edge_litert.interpreter import Interpreter
except ImportError:  # the older package
    from tflite_runtime.interpreter import Interpreter


STRIDES = (16, 32)  # our model looks at the picture in cells of 16 and of 32 pixels


def cell_centres(size):
    """Return the centre of every cell in pixels, and the width of its cell."""
    centres, strides = [], []
    for stride in STRIDES:
        line = (np.arange(size // stride) + 0.5) * stride
        x, y = np.meshgrid(line, line)
        centres.append(np.stack([x.ravel(), y.ravel()], 1))
        strides.append(np.full(x.size, stride))
    return np.concatenate(centres).astype(np.float32), np.concatenate(strides).astype(np.float32)


def suppress(boxes, scores, limit=0.55):
    """Non-maximum suppression: of boxes that overlap a lot, keep the one with the best score."""
    left, top, right, bottom = boxes.T
    areas = (right - left) * (bottom - top)
    order, keep = np.argsort(-scores), []
    while order.size:
        best, rest = order[0], order[1:]
        keep.append(best)
        width = np.minimum(right[best], right[rest]) - np.maximum(left[best], left[rest])
        height = np.minimum(bottom[best], bottom[rest]) - np.maximum(top[best], top[rest])
        shared = np.maximum(width, 0) * np.maximum(height, 0)
        order = rest[shared / (areas[best] + areas[rest] - shared) < limit]
    return keep


def decode_people(logits, distances, size, threshold):
    """Turn the raw output of our model into boxes (left, top, right, bottom, from 0 to 1).

    For every cell the model gives a score, and the distances from the centre of the cell
    to the four sides of the person, measured in cells.
    """
    scores = 1 / (1 + np.exp(-logits.reshape(-1).astype(np.float32)))
    chosen = scores >= max(threshold, 0.01)
    if not chosen.any():
        return np.zeros((0, 4), np.float32), np.zeros(0, np.float32)
    centres, strides = cell_centres(size)
    centres, strides, scores = centres[chosen], strides[chosen], scores[chosen]
    # softplus keeps every distance above zero
    sides = np.logaddexp(0, distances.reshape(-1, 4)[chosen].astype(np.float32)) * strides[:, None]
    boxes = np.concatenate([centres - sides[:, :2], centres + sides[:, 2:]], 1)
    boxes = np.clip(boxes / size, 0, 1)
    keep = suppress(boxes, scores)
    return boxes[keep], scores[keep]


class Detector:
    def __init__(self, model_path, labels_path):
        # One thread, because the BeagleBone Black has a single core.
        self.interpreter = Interpreter(model_path=str(model_path), num_threads=1)
        self.interpreter.allocate_tensors()
        self.input = self.interpreter.get_input_details()[0]
        self.outputs = self.interpreter.get_output_details()
        _, self.height, self.width, _ = self.input["shape"]
        with open(labels_path, encoding="utf-8") as f:
            self.labels = [line.strip() for line in f]
        self.people_only = len(self.outputs) == 2  # our own model, with its two raw outputs
        if self.people_only:
            self.labels = ["person"]

    def detect(self, image, threshold=0.5):
        """Return [(label, score, (left, top, right, bottom)), ...] in image pixels."""
        small = image.convert("RGB").resize((self.width, self.height))
        tensor = np.expand_dims(np.asarray(small), 0)
        # uint8 models take the raw 0-255 pixels. The others expect values from -1 to 1,
        # which int8 models store as whole numbers with a scale and a zero point.
        if self.input["dtype"] == np.float32:
            tensor = tensor.astype(np.float32) / 127.5 - 1.0
        elif self.input["dtype"] == np.int8:
            scale, zero_point = self.input["quantization"]
            table = np.round((np.arange(256) / 127.5 - 1.0) / scale + zero_point)
            tensor = np.clip(table, -128, 127).astype(np.int8)[tensor]
        if self.people_only:
            return self._people(tensor, image, threshold)
        self.interpreter.set_tensor(self.input["index"], tensor)
        self.interpreter.invoke()

        boxes, classes, scores = (
            self.interpreter.get_tensor(self.outputs[i]["index"])[0] for i in range(3)
        )
        results = []
        for (top, left, bottom, right), class_id, score in zip(boxes, classes, scores):
            if score >= threshold:
                box = (left * image.width, top * image.height,
                       right * image.width, bottom * image.height)
                results.append((self.labels[int(class_id)], float(score), tuple(map(float, box))))
        return results

    def _people(self, tensor, image, threshold):
        self.interpreter.set_tensor(self.input["index"], tensor)
        self.interpreter.invoke()
        raw = {}
        for output in self.outputs:
            values = self.interpreter.get_tensor(output["index"])
            if output["dtype"] == np.int8:
                scale, zero_point = output["quantization"]
                values = (values.astype(np.float32) - zero_point) * scale
            raw[values.shape[-1]] = values  # 1 value per cell is the score, 4 are the distances
        boxes, scores = decode_people(raw[1], raw[4], self.width, threshold)
        area = np.array([image.width, image.height, image.width, image.height])
        return [("person", float(score), tuple(map(float, box * area)))
                for box, score in zip(boxes, scores)]


def draw(image, detections):
    image = image.convert("RGB")
    canvas = ImageDraw.Draw(image)
    for label, score, box in detections:
        canvas.rectangle(box, outline=(0, 220, 90), width=3)
        text = f"{label} {score:.0%}"
        corner = (box[0] + 4, max(0, box[1] + 3))
        canvas.rectangle(canvas.textbbox(corner, text), fill=(0, 0, 0))
        canvas.text(corner, text, fill=(255, 255, 255))
    return image
