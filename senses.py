"""What the picture search cannot see: sounds, speech, written text, faces and camera moves."""
import difflib
import json
import re
import subprocess
import unicodedata

import numpy as np

from motion import NO_WINDOW

CLAP = "laion/clap-htsat-unfused"
SURE = 0.85                  # how certain the spoken language must be
HOP, SPAN = 5, 10            # a sound is described every 5 s, from 10 s of audio
ANGLES = (0, 90, 180, 270)   # faces are looked for every way up, for sideways footage


def fetch(repo, name):
    from huggingface_hub import hf_hub_download
    try:
        return hf_hub_download(repo, name, local_files_only=True)
    except OSError:
        return hf_hub_download(repo, name)


def audio(path, rate):
    """Mono samples, or an empty array if the clip has no sound."""
    p = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-vn", "-map", "0:a:0", "-ac", "1",
                        "-ar", str(rate), "-f", "f32le", "-"], capture_output=True, creationflags=NO_WINDOW)
    return np.frombuffer(p.stdout[:len(p.stdout) // 4 * 4], np.float32)


class Sounds:
    file = "sounds.npz"

    def __init__(self):
        import torch
        from transformers import ClapModel, ClapProcessor
        self.torch, self.dev = torch, "cuda" if torch.cuda.is_available() else "cpu"
        try:
            parts = [c.from_pretrained(CLAP, local_files_only=True) for c in (ClapProcessor, ClapModel)]
        except OSError:
            parts = [c.from_pretrained(CLAP) for c in (ClapProcessor, ClapModel)]
        self.prep, self.model = parts[0], parts[1].to(self.dev).eval()

    def _unit(self, x):
        return self.torch.nn.functional.normalize(x, dim=-1).cpu().numpy()

    def learn(self, path, folder, stop):
        a, times, out = audio(path, 48000), [], []
        for t in range(0, max(1, int(np.ceil(len(a) / 48000)) - HOP + 1), HOP):
            part = a[t * 48000:(t + SPAN) * 48000]
            if len(part) < 24000 or np.sqrt((part ** 2).mean()) < 1e-4:     # silent
                continue
            if stop():
                return None
            x = self.prep(audios=part, sampling_rate=48000, return_tensors="pt").to(self.dev)
            with self.torch.inference_mode():
                out.append(self._unit(self.model.get_audio_features(**x))[0])
            times.append(t)
        return dict(times=np.array(times, float), emb=np.array(out, np.float32).reshape(len(out), 512))

    def text(self, query):
        x = self.prep(text=[query], return_tensors="pt", padding=True).to(self.dev)
        with self.torch.inference_mode():
            return self._unit(self.model.get_text_features(**x))[0]


class Speech:
    file = "speech.json"

    def __init__(self):
        from faster_whisper import WhisperModel
        # On the processor: this library does not support older graphics cards.
        self.model = WhisperModel("small", device="cpu", compute_type="int8", cpu_threads=4)

    def learn(self, path, folder, stop):
        from faster_whisper.vad import get_speech_timestamps
        a = audio(path, 16000)
        if not len(a) or sum(x["end"] - x["start"] for x in get_speech_timestamps(a)) < 16000:
            return []
        words = []
        parts, about = self.model.transcribe(a, vad_filter=True, word_timestamps=True, temperature=0,
                                             condition_on_previous_text=False)
        if about.language_probability < SURE:     # mumbling or a language it does not know: it would make things up
            return []
        for s in parts:
            if stop():
                return None
            if s.avg_logprob > -1 and s.compression_ratio < 2.4:     # otherwise likely invented
                words += [[round(w.start, 2), w.word.strip()] for w in s.words]
        return words


class Text:
    file = "text.json"

    def __init__(self):
        import logging
        from rapidocr import RapidOCR
        self.read = RapidOCR()
        logging.getLogger("RapidOCR").setLevel(logging.ERROR)

    def learn(self, path, folder, stop):
        import cv2
        emb, last, out = np.load(folder / "siglip.npy"), None, []
        for k in range(0, len(emb), 2):
            if last is not None and emb[k] @ emb[last] > 0.95:     # same view as the one just read
                continue
            if stop():
                return None
            last, r = k, self.read(cv2.imread(str(folder / f"{k:05d}.jpg")))
            for words, sure in zip(r.txts or (), r.scores or ()):
                if sure > 0.7 and len(plain(words)) > 1:
                    out.append([k, words])
        return out


class Faces:
    file = "faces.npz"

    def __init__(self):
        import cv2
        self.cv = cv2
        self.find = cv2.FaceDetectorYN.create(
            fetch("opencv/face_detection_yunet", "face_detection_yunet_2023mar.onnx"), "", (480, 480), 0.8)
        self.know = cv2.FaceRecognizerSF.create(
            fetch("opencv/face_recognition_sface", "face_recognition_sface_2021dec.onnx"), "")

    def look(self, img):
        """[(width, numbers describing the face, cropped picture)], biggest first."""
        found = []
        for a in ANGLES:
            x = np.ascontiguousarray(np.rot90(img, -a // 90))
            self.find.setInputSize((x.shape[1], x.shape[0]))
            _, rows = self.find.detect(x)
            for r in rows if rows is not None else ():
                if r[2] >= 24:              # smaller faces are too vague to compare
                    crop = self.know.alignCrop(x, r)
                    e = self.know.feature(crop).ravel()
                    e /= np.linalg.norm(e)
                    if all(e @ f[1] < 0.8 for f in found):      # the same face seen at another angle
                        found.append((float(r[2]), e, crop))
        return sorted(found, key=lambda f: -f[0])

    def learn(self, path, folder, stop):
        frames, out = [], []
        for f in sorted(folder.glob("*.jpg")):
            if stop():
                return None
            for _, e, _ in self.look(self.cv.imread(str(f))):
                frames.append(int(f.stem))
                out.append(e)
        return dict(frames=np.array(frames, int), emb=np.array(out, np.float32).reshape(len(out), 128))


SENSES = {"sounds": Sounds, "text": Text, "faces": Faces, "speech": Speech}


def save(folder, name, data):
    f = folder / SENSES[name].file
    tmp = folder / ("partial_" + f.name)
    if f.suffix == ".json":
        tmp.write_text(json.dumps(data, ensure_ascii=False), "utf8")
    else:
        np.savez_compressed(tmp, **data)
    tmp.replace(f)


def load(folder, name):
    f = folder / SENSES[name].file
    if not f.exists():
        return None
    if f.suffix == ".json":
        return json.loads(f.read_text("utf8"))
    with np.load(f) as z:
        return {k: z[k] for k in z.files}


# --- words -------------------------------------------------------------------------------------

def plain(s):
    """Lower case, no accents or punctuation, so "Është" matches "eshte"."""
    s = unicodedata.normalize("NFKD", s.lower())
    return " ".join(re.sub(r"[^\w\s]", " ", "".join(c for c in s if not unicodedata.combining(c))).split())


def alike(a, b):
    """Same word, forgiving small mistakes in longer ones."""
    return a == b or (min(len(a), len(b)) >= 6 and difflib.SequenceMatcher(None, a, b).ratio() >= 0.85)


def find_words(query, words):
    """Where the query appears in [[place, text], ...]: [(place, text found)]."""
    q = plain(query).split()
    flat = [(place, w) for place, text in words for w in plain(text).split()]
    return [(flat[i][0], " ".join(w for _, w in flat[i:i + len(q)]))
            for i in range(len(flat) - len(q) + 1) if q and all(alike(a, b[1]) for a, b in zip(q, flat[i:]))]


# --- camera moves ------------------------------------------------------------------------------

MOVES = [   # words, name, direction as (right, down, in)
    (r"(camera )?pan(s|ning)?( to)?( the)? left", "camera pans left", (-1, 0, 0)),
    (r"(camera )?pan(s|ning)?( to)?( the)? right", "camera pans right", (1, 0, 0)),
    (r"(camera )?tilt(s|ing)? up(wards)?", "camera tilts up", (0, -1, 0)),
    (r"(camera )?tilt(s|ing)? down(wards)?", "camera tilts down", (0, 1, 0)),
    (r"(camera )?(zoom|push|dolly)(e?s|ing)? in|camera moves? (in|forwards?)", "camera moves in", (0, 0, 1)),
    (r"(camera )?(zoom|pull|dolly)(e?s|ing)? (out|back)|camera moves? (out|back(wards?)?)", "camera moves out", (0, 0, -1)),
    (r"(static|still|locked[ -]off|tripod) (shot|camera)|camera (is )?(still|not moving)|on a tripod", "camera still", None),
]
MOVING = 3.0    # % of the frame per second
STILL = 0.8


def find_move(query):
    """(move, query without those words), or (None, query)."""
    for words, name, way in MOVES:
        m = re.search(rf"\b({words})\b", query, re.I)
        if m:
            return (name, way), " ".join((query[:m.start()] + " " + query[m.end():]).split())
    return None, query


def move_strength(camera, way, rotation=0):
    """Per frame, above 0 where the camera makes this move. rotation: how the clip is turned in the app."""
    x, y, z = camera.T
    for _ in range(rotation // 90 % 4):
        x, y = -y, x
    if way is None:
        return (STILL - np.sqrt(x * x + y * y + z * z)) / STILL
    c = np.stack([x, y, z], 1)
    along = c @ np.array(way, float)
    side = np.sqrt(np.maximum((c ** 2).sum(1) - along ** 2, 0))
    return np.where(along > side, along / MOVING - 1, -1.0)     # mostly this way, and clearly
