# Footage Finder

Finds the steady parts of your video clips and lets you search them by description, such as "bedroom" or "hotel logo". It runs on your own PC and only reads your clips. It never changes them.

## What it does

- Scores camera shake through every clip and pulls out the steady stretches. Smooth pans count as steady.
- Searches your footage by what's in the picture, and labels weak matches.
- Plays only the moment you click.
- Turns sideways footage upright in the app.

## Setup

You need Python 3.13 (the version it was built with) and [FFmpeg](https://ffmpeg.org/) on your PATH.

```
pip install -r requirements.txt
python app.py
```

On Windows you can also double-click `Footage Finder.bat`. An NVIDIA GPU is optional and makes preparing search faster. For that, install the CUDA build of [PyTorch](https://pytorch.org/).

The first time you open a folder, the app scans every clip and downloads the search model, [SigLIP](https://huggingface.co/google/siglip-base-patch16-224). Results are saved in `cache/`, so the folder opens quickly after that.

## How it works

| File | Job |
| --- | --- |
| `motion.py` | Tracks the camera between frames and separates shake from intended movement |
| `index.py` | Scans a folder and saves the results and thumbnails |
| `search.py` | Picks steady moments and ranks them against a text search |
| `app.py` | The window |

## Known limits

- Search can miss or misjudge things. Results are ranked guesses, not facts.
- The weak match cutoff is a rough guess, so some wrong results will not be labelled.
- It has only been tested on Windows. Tested formats: 1080p H.264, 4K 10-bit HEVC, MKV and rotated phone-style clips.

## Tests

```
python test_motion.py
python test_app.py FOLDER screenshot.png "bedroom"
python test_edges.py MIXED_FOLDER EMPTY_FOLDER BIG_FOLDER screenshot.png
python check.py FOLDER OUTPUT_FOLDER "bedroom" "a person"
```

`test_motion.py` needs no footage. `check.py` saves image sheets for judging results by eye.

## Next

- Export picks to Premiere Pro as a timeline
