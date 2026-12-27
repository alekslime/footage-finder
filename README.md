# Footage Finder

Finds the steady parts of your video clips and lets you search them for anything: what is in the picture, what people say, sounds, signs, camera moves, or a person or place you have named. It runs on your own PC and only reads your clips. It never changes them.

## What you can type

| Kind | Examples |
| --- | --- |
| Anything you can see | `golden hour`, `red car at night`, `close-up of hands` |
| Something said | `happy birthday`, or `"happy birthday"` for speech only |
| A sound | `sound of rain`, `dog barking sound` |
| A sign or logo | `exit`, or `sign that says exit` for writing only |
| A camera move | `pan left`, `tilt up`, `zoom in`, `static shot` |
| Someone or somewhere you named | `Ana`, `Ana by the pool`, `pan left Grandma's house` |

Every result says why it matched, and weak matches are labelled. The menu beside the search box limits where it looks.

To name something, play a shot of it, press **Name this** and type the name. If there is a face, it asks whether that is who you mean. Otherwise it remembers how the shot looks. Name a few different shots for better results.

To start an edit, select shots, press **Add to edit**, then **Send to Premiere**. The Beat Cuts panel for Premiere Pro places them on the beat of your music.

It also scores camera shake through every clip and pulls out the steady stretches. Smooth pans count as steady. Sideways footage can be turned upright in the app.

## Setup

You need Python 3.13 (the version it was built with) and [FFmpeg](https://ffmpeg.org/) on your PATH.

```
pip install -r requirements.txt
python app.py
```

On Windows you can also double-click `Footage Finder.bat`. An NVIDIA GPU is optional and makes preparing search faster. For that, install the CUDA build of [PyTorch](https://pytorch.org/).

The first time you open a folder, the app scans every clip. You can then search the picture while it listens for sounds and speech, reads signs and looks for faces in the background, which is slow on long folders. Results are saved in `cache/`, so the folder opens quickly after that, even if you move or rename the clips. Names and the numbers describing faces are also kept there, on your PC only.

The first run downloads about 2 GB of models: [SigLIP](https://huggingface.co/google/siglip-base-patch16-224) for pictures, [CLAP](https://huggingface.co/laion/clap-htsat-unfused) for sounds, [Whisper small](https://huggingface.co/Systran/faster-whisper-small) for speech, and [YuNet](https://huggingface.co/opencv/face_detection_yunet) and [SFace](https://huggingface.co/opencv/face_recognition_sface) for faces. [RapidOCR](https://github.com/RapidAI/RapidOCR) reads writing.

## How it works

| File | Job |
| --- | --- |
| `motion.py` | Tracks the camera between frames and separates shake from intended movement |
| `index.py` | Scans a folder and saves the results and thumbnails |
| `senses.py` | Sounds, speech, writing, faces and camera moves |
| `search.py` | Picks steady moments and ranks them against a search |
| `app.py` | The window |

## Known limits

- Actions are judged from single frames, so it can find someone on a stage but not tell sitting down from standing up.
- Speech is skipped when the language is not clear, because the model then invents sentences. In testing that ruled out all the background talk in one Albanian shoot. It does not translate.
- Picture and sound searches work best in English.
- Small or blurred writing and faces are missed.
- Search can miss or misjudge things. Results are ranked guesses, not facts.
- The weak match cutoff is a rough guess, so some wrong results will not be labelled.
- It has only been tested on Windows. Tested formats: 1080p H.264, 4K 10-bit HEVC, MKV and rotated phone-style clips.

## Tests

```
python test_motion.py
python test_search.py
python test_app.py FOLDER screenshot.png "bedroom"
python test_edges.py MIXED_FOLDER EMPTY_FOLDER BIG_FOLDER screenshot.png
python test_edit.py FOLDER out.json screenshot.png "bedroom" "bathroom"
python test_anything.py FOLDER screenshot.png "words spoken in it" "a sound in it"
python check.py FOLDER OUTPUT_FOLDER "bedroom" "a person"
```

`test_motion.py` and `test_search.py` need no footage. `check.py` saves image sheets for judging results by eye.
