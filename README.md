# Local AI assistant and edge vision on a BeagleBone Black

A small, private AI system: a language model on a laptop controls a BeagleBone Black in plain English, and the board finds people in a live camera picture with its own 1 GHz ARM processor. Nothing is sent to a cloud service.

**Main result:** a person detector trained for this project runs live on the board in 183 ms per picture, against 634 ms for the ready-made MobileNetV2-SSD. For people who fill more than 5% of the photo it is almost as accurate (AP50 91.6% against 93.1%). It misses more people who are far away. [Section 9](#9-our-own-person-detector) has the details.

It has two halves:

- **Assistant:** you type a request, Llama 3.2:1B (running in Ollama on the laptop) turns it into a command, and SSH carries that command to the BeagleBone, which switches its LEDs.
- **Vision:** a MobileNetV2-SSD model finds objects in photos with TensorFlow Lite. It runs on the laptop and on the board.

Run every command from this folder, in PowerShell.

## 1. Set up the laptop

Install [Python 3.11 or newer](https://www.python.org/downloads/) and [Ollama](https://ollama.com/download), then run this. Change `3.12` to the version you installed. `py` picks the python.org version even when another `python` comes first.

```powershell
py -3.12 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python vision\download.py
ollama pull llama3.2:1b
```

## 2. Try the assistant on a simulated board

```powershell
.venv\Scripts\python host\assistant.py --board sim
```

Add `--llm rules` to try it without Ollama.

To check how well Llama understands requests, run `.venv\Scripts\python host\test_assistant.py`. It sends nothing to the board.

## 3. Use the real BeagleBone

Over USB the board is normally at `192.168.7.2`, with the user `debian`. The assistant signs in with an SSH key, so set that up once. Skip `ssh-keygen` if you already have a key.

```powershell
ssh-keygen -t ed25519
type $env:USERPROFILE\.ssh\id_ed25519.pub | ssh debian@192.168.7.2 "mkdir -p ~/.ssh && cat >> ~/.ssh/authorized_keys"
.venv\Scripts\python host\assistant.py --board ssh --install "turn on all lights"
```

- For another address, add `--target user@address`.
- If the board answers "Permission denied" for an LED file, add `--sudo`. This works only if the board allows sudo without a password.

`board/led_control.c` is a small C program that blinks the LEDs. The simplest way to build it is on the board: `gcc -Wall -O2 led_control.c -o led_control`, then `./led_control 5`.

## 4. Object detection

```powershell
.venv\Scripts\python vision\detect.py images\000000001584.jpg
.venv\Scripts\python vision\evaluate.py
.venv\Scripts\python vision\stream.py --skip 1
.venv\Scripts\python vision\stream.py --skip 3
```

## 5. Object detection on the BeagleBone

The board needs Python 3.11, NumPy and Pillow, which its Debian 12 image has. Copy the files, unpack the TensorFlow Lite package from `board_packages`, and run:

```powershell
ssh debian@192.168.7.2 "mkdir -p edge-ai"
scp -r vision models images board_packages debian@192.168.7.2:edge-ai/
ssh debian@192.168.7.2 "cd edge-ai && python3 -m zipfile -e board_packages/*xnnpack*.whl libx"
ssh debian@192.168.7.2 "cd edge-ai && PYTHONPATH=libx python3 vision/detect.py images/000000001584.jpg"
```

A "kernel_max" error line at the start is harmless.

There are four models to choose from with `--model models/<name>.tflite`. Measured on the board, on 100 photos:

| Model | Time per photo | mAP50 |
|---|---|---|
| `model` (the default, MobileNetV2-SSD) | 702 ms | 46.5% |
| `mobilenet_v3_small` | 625 ms | 39.7% |
| `mobiledet` (use `--threshold 0.6`) | 988 ms | 55.5% |
| `efficientdet_lite0` | 1076 ms | 55.2% |

`board_packages/BUILD.md` explains why the official package does not work on this board.

## 6. Light an LED when the board sees a person

Copy the program to the board, then check one photo:

```powershell
scp -r vision board debian@192.168.7.2:edge-ai/
scp photo.jpg debian@192.168.7.2:edge-ai/
ssh debian@192.168.7.2 "cd edge-ai && PYTHONPATH=libx python3 vision/alert.py photo.jpg"
```

LED 3 turns on if the photo has a person in it, and off if not. To look for something else, add for example `--object bottle`.

The board can also keep watching a folder. Start it in one window (Ctrl+C stops it):

```powershell
ssh -t debian@192.168.7.2 "cd edge-ai && PYTHONPATH=libx python3 vision/alert.py --watch inbox"
```

Then send it photos from a second window:

```powershell
scp photo.jpg debian@192.168.7.2:edge-ai/inbox/
```

## 7. Give the board internet through the laptop

Sharing the laptop's connection with NAT would need administrator rights on the laptop and a new route on the board. An SSH tunnel does the job without either. The board can use the internet only while the command runs, and only for programs told to use the tunnel.

First set the board's clock from the laptop. The board can start with a wrong date, and then secure sites and `apt` refuse to work. This asks for the board's password:

```powershell
ssh -t debian@192.168.7.2 "sudo date -u -s @$([DateTimeOffset]::UtcNow.ToUnixTimeSeconds())"
```

Then test the connection:

```powershell
ssh -R 1080 debian@192.168.7.2 "curl -sSI --proxy socks5h://127.0.0.1:1080 https://deb.debian.org/"
```

An answer that starts with `HTTP` means that it works. To work on the board with internet, open a session and use the same `--proxy` option there:

```powershell
ssh -R 1080 debian@192.168.7.2
```

To install a Debian package from that session, for example `tree` (it asks for the board's password):

```bash
sudo apt-get -o Acquire::http::Proxy=socks5h://127.0.0.1:1080 -o Acquire::https::Proxy=socks5h://127.0.0.1:1080 update
sudo apt-get -o Acquire::http::Proxy=socks5h://127.0.0.1:1080 -o Acquire::https::Proxy=socks5h://127.0.0.1:1080 install tree
```

## 8. Live camera detection

The laptop's webcam takes the pictures. The board finds the objects and lights LED 3 when it sees a person. The first time, install OpenCV and copy the programs to the board:

```powershell
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python host\camera.py --board ssh --install
```

After that, leave out `--install`. Press Q in the video window to stop.

- `--object bottle` looks for something else.
- `--source 1` uses a second camera, and `--source clip.mp4` uses a video file.
- `--board sim` runs without the board.

You can also ask Llama. The webcam turns on only when you ask, for a few seconds, and the board checks up to three pictures:

```powershell
.venv\Scripts\python host\assistant.py --board ssh --install --camera
```

Then type "is anyone there?" or "what can you see?". Leave out `--install` after the first time.

In live detection, the laptop sends the board a new picture only when the board has finished the last one. The video therefore stays smooth, and the board never falls behind. Pictures are not saved, and they go only to the board.

## 9. Our own person detector

`models/person.tflite` is a small model trained for this project. It only looks for people, and is made for this board. The first time, `--install` copies it there:

```powershell
.venv\Scripts\python host\camera.py --board ssh --install --model models/person.tflite
```

**The network.** MobileNetV2 turns a 192 x 192 picture into features. Two small heads of our own then look at a grid of cells: 12 x 12 for middle-sized people and 6 x 6 for large ones. For each cell they give a score, and the distances to the four sides of the person. `decode_people` in `vision/detector.py` turns those into boxes.

**The training.** It used 46,000 photos from COCO train2017, 16,000 of them without people, for 7 rounds on a computer with 4 processor cores and no graphics card. MobileNetV2 started from Google's SSD detector, which had already learned from COCO (transfer learning), and our two heads started from nothing. The model was then converted from 32-bit decimals to 8-bit whole numbers, which cost 0.3 points of accuracy or less.

**The result.** Both models were tested on the same 2,000 photos from COCO val2017, which our training did not use:

| | MobileNetV2-SSD | Our model |
|---|---|---|
| Time per picture in the live camera program | 634 ms | 183 ms |
| Time for the network alone | 622 ms | 169 ms |
| File size | 6.2 MB | 3.1 MB |
| AP50, people over 5% of the photo | 93.1% | 91.6% |
| AP50, everyone | 68.2% | 62.3% |
| Precision at threshold 0.5, over 5% | 94.0% | 91.8% |
| Recall at threshold 0.5, over 5% | 83.8% | 81.0% |

- People smaller than 0.4% of the photo count neither for nor against a model.
- Our model misses many people who are far away. For those, use the default model.
- Google does not say exactly which COCO photos its detector learned from. It may have seen some of these test photos, which would flatter both models.

- On the 100 street photos of `evaluate.py`, where many people are far away, the difference is larger: 22.1% against 32.4% mAP50 (`--only person`).

**Two things that went wrong, and why**

A first attempt started from a network that had only learned to name pictures (ImageNet), with fewer photos without people. It put boxes in the right places but saw people where there were none, so it was stopped after 2 rounds.

The first converted file took 361 ms instead of 169 ms. It still contained sizes that are only worked out while it runs, so XNNPACK, the fast maths library, refused the whole model. TensorFlow Lite then used slower code without a warning. `export.py` now fixes every size in advance. TensorFlow Lite's own benchmark program, built for this board, shows where the time goes:

```powershell
scp board_packages/benchmark_model debian@192.168.7.2:edge-ai/board_packages/
ssh debian@192.168.7.2 "cd edge-ai && chmod +x board_packages/benchmark_model && ./board_packages/benchmark_model --graph=models/person.tflite --num_threads=1 --use_xnnpack=true --enable_op_profiling=true"
```

To train it again, get the two downloads named at the top of `prepare.py` and `train.py`, and install TensorFlow (`pip install tensorflow`) in a separate environment. The photos need about 10 GB, and training took about 1.7 hours.

```powershell
python training\prepare.py --annotations annotations --out data
python training\train.py --data data --out runs\person --start ssd\model.ckpt --epochs 7
python training\export.py --run runs\person --data data --out models\person.tflite
python training\compare.py --data data --photos photos models\model.tflite models\person.tflite
```

## Files

| File | Runs on | Purpose |
|---|---|---|
| `host/assistant.py` | laptop | asks the model, checks its answer, sends the command |
| `host/board.py` | laptop | the real board (SSH) and the simulated one |
| `host/camera.py` | laptop | live camera: shows the video, sends pictures to the board |
| `host/test_assistant.py` | laptop | counts how many requests the model understands |
| `board/led_agent.py` | board | switches the LEDs through sysfs |
| `board/led_control.c` | board | blinks the LEDs from C |
| `board_packages/` | board | TensorFlow Lite built for the board's processor |
| `training/` | a stronger computer | prepares photos, trains, converts and compares our own model |
| `vision/detector.py` | either | loads the model and finds objects |
| `vision/detect.py` | either | one photo in, one annotated photo out |
| `vision/alert.py` | board | lights an LED when a photo has a person in it |
| `vision/live.py` | board | the board's half of the live camera |
| `vision/stream.py` | either | the frame-skipping experiment |
| `vision/evaluate.py` | either | accuracy, and the threshold experiment |

Photos and labels come from the [COCO dataset](https://cocodataset.org) (annotations CC BY 4.0). The ready-made models come from [Google Coral's test data](https://github.com/google-coral/test_data) (Apache 2.0). The files in `board_packages/` are built from [TensorFlow](https://github.com/tensorflow/tensorflow) (Apache 2.0).
