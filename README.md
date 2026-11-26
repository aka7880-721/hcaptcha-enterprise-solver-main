# hCaptcha Tile Classifier — jumping / sitting

Scores hCaptcha challenge tiles and returns the indices matching a target pose.
Binary classifier, TensorFlow, 128×128 input, ~2M params, CPU inference.

This is the **tile-selection core** of an hCaptcha solve, not a full token
solver. It does not drive a browser or produce a token. You feed it tiles,
it gives you indices to click, your driver does the rest.

## Why it exists

hCaptcha's jumping/sitting challenge is a coin flip per tile. Random clicking
is ~30% pass. At 0.85 threshold this gets the tile set right most of the time
and fails loudly rather than silently clicking the wrong ones.

## Install

    python -m venv .venv && . .venv/bin/activate
    pip install -r requirements.txt

Pretrained weights are committed at `models/pose_detection_model.h5`.
You do not need to train.

## Use — one image

    python predict.py --image samples/tile_03.png

    File: samples/tile_03.png
    Prediction: sitting
    Confidence sitting: 0.9412, jumping: 0.0588

## Use — a challenge tile set

    python predict.py --tiles-dir samples/challenge_01/ --target sitting --threshold 0.85

    Target pose: sitting (threshold=0.85)
    Selected 3 tile(s):
      index=0  score=0.9612  file=tile_00.png
      index=4  score=0.9034  file=tile_04.png
      index=7  score=0.8711  file=tile_07.png

`index` is the position in the sorted directory listing — map it to your
click selector. Raise `--threshold` for precision, lower it for recall.

## Wiring it into a driver

```python
from pathlib import Path
from src.inference import load_classifier, select_matching_tiles

model = load_classifier()
tiles = await page.query_selector_all(".challenge-tile")   # your driver
await download_all(tiles, Path("/tmp/ch/"))

for idx, _, score in select_matching_tiles(model, Path("/tmp/ch/"), "sitting", 0.85):
    await tiles[idx].click()
