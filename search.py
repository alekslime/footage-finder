"""Find moments: steady stretches of each clip, optionally ranked by a search."""
import json
import re
import threading
from dataclasses import dataclass
from pathlib import Path

import numpy as np

import senses
from index import CACHE, Stopped, cache_dir, find_videos
from motion import analyze

MODEL = "google/siglip-base-patch16-224"
MIN_SECONDS = 2.0
BLURRY = 50          # sharpness below this is smeared or out of focus
BLUR_PENALTY = 0.03  # enough to drop a blurry frame below a sharp one that fits
# Every kind of match is put on one scale: below 0 is weak, about 1 is as good as it gets.
WEAK = 0.0
PICTURE = (0.055, 0.06)   # score that counts as 0, and how much more makes 1. Set from test
SOUND = (0.42, 0.25)      # searches on clips, photos and sound recordings, so a rough guide.
PLACE = (0.80, 0.15)
FACE = (0.40, 0.40)
NAMES = CACHE / "names.json"
LOOK_IN = ["Everything", "Picture", "Speech", "Sound", "Written text"]
ASKS = [                  # ways of asking for one kind only
    (r"^(?:sign|text|words?|writing) (?:that )?(?:says?|saying|reads?|reading) (.+)$", "Written text"),
    (r"^(?:someone |somebody |person |people )?(?:says?|saying) (.+)$", "Speech"),
    (r'^["\u201c](.+)["\u201d]$', "Speech"),
    (r"^(?:the )?(?:sounds?|noise) of (.+)$", "Sound"),
    (r"^(.+) (?:sounds?|noise)$", "Sound"),
]


def steadiness(shake):
    """0-100. A tripod is 100, careful handheld about 75-90, a bumped camera under 20."""
    return 100 / (1 + (np.asarray(shake) / 8) ** 1.5)


@dataclass
class Moment:
    path: Path
    start: float
    end: float
    steady: float
    best: float      # time of the frame to show
    thumb: Path
    match: float = 0.0
    why: str = ""


LEARNING = {"sounds": "listening for sounds", "text": "reading signs", "faces": "finding faces",
            "speech": "listening for speech"}


def scale(value, zero_and_span):
    return (value - zero_and_span[0]) / zero_and_span[1]


def understand(query, look_in="Everything"):
    """(what to look for, where)."""
    q = " ".join(query.split())
    if look_in == "Everything":
        for pattern, kind in ASKS:
            if m := re.match(pattern, q, re.I):
                return m[1], kind
    return q.strip('"\u201c\u201d'), look_in


def saved_names():
    return json.loads(NAMES.read_text("utf8")) if NAMES.exists() else {}


class Library:
    def __init__(self, folder):
        self.clips = []
        for p in find_videos(folder):
            d = cache_dir(p)
            if (d / "signals.npz").exists():
                with np.load(d / "signals.npz") as z:
                    self.clips.append((p, d, {k: z[k] for k in z.files}))
                self.clips[-1][2].update({name: senses.load(d, name) for name in senses.SENSES})
        self.model = self.sound_model = None
        self.hidden = 0
        self.lock = threading.Lock()

    def _load(self):
        with self.lock:
            if self.model is not None:
                return
            import torch
            from transformers import SiglipImageProcessor, SiglipModel, SiglipTokenizer
            self.torch = torch
            self.dev = "cuda" if torch.cuda.is_available() else "cpu"
            parts = (SiglipImageProcessor, SiglipTokenizer, SiglipModel)
            try:       # already downloaded: no internet needed
                pics, words, model = (c.from_pretrained(MODEL, local_files_only=True) for c in parts)
            except OSError:
                pics, words, model = (c.from_pretrained(MODEL) for c in parts)
            self.pics, self.words, self.model = pics, words, model.to(self.dev).eval()

    def warm_up(self):
        threading.Thread(target=self._load, daemon=True).start()

    def embed(self, progress=lambda m: None, stop=lambda: False):
        """Describe every thumbnail numerically. Cached per clip."""
        from PIL import Image
        for i, (p, d, s) in enumerate(self.clips, 1):
            if stop():
                raise Stopped
            f = d / "siglip.npy"
            if not f.exists():
                self._load()
                files = [d / f"{k:05d}.jpg" for k in range(len(s["thumb_times"]))]
                out = []
                for b in range(0, len(files), 16):
                    imgs = [Image.open(x).convert("RGB") for x in files[b:b + 16]]
                    x = self.pics(images=imgs, return_tensors="pt").to(self.dev)
                    with self.torch.inference_mode():
                        e = self.model.get_image_features(**x)
                    out.append(self.torch.nn.functional.normalize(e, dim=-1).cpu().numpy())
                np.save(f, np.concatenate(out))
                progress(f"{i}/{len(self.clips)} {p.name}")
            s["emb"] = np.load(f)

    def text(self, query):
        self._load()
        q = re.sub(r"\s+", " ", query.strip().lower())
        x = self.words([f"a photo of {q}", q], padding="max_length", truncation=True,
                      return_tensors="pt").to(self.dev)
        with self.torch.inference_mode():
            e = self.model.get_text_features(**x)
        v = self.torch.nn.functional.normalize(e, dim=-1).mean(0).cpu().numpy()
        return v / np.linalg.norm(v)

    # --- everything the picture alone cannot tell ---

    def learn(self, status=lambda m: None, stop=lambda: False):
        """Listen to, read and look for faces in every clip. Slow the first time, then cached.
        Whatever is known so far can already be searched."""
        failed = {}
        for name, make in senses.SENSES.items():
            todo = [c for c in self.clips if c[2][name] is None]
            tool = None
            for i, (p, d, s) in enumerate(todo, 1):
                if stop():
                    raise Stopped
                status(f"{LEARNING[name]} {i}/{len(todo)}")
                try:
                    tool = tool or (self._sounds() if name == "sounds" else make())
                    data = tool.learn(p, d, stop)
                except Exception as e:
                    failed.setdefault(name, str(e))
                    if tool is None:        # cannot start at all, e.g. no internet for the download
                        break
                    continue
                if data is None:
                    raise Stopped
                senses.save(d, name, data)
                s[name] = data
        old = [c for c in self.clips if "camera" not in c[2]]     # scanned before camera moves were measured
        for i, (p, d, s) in enumerate(old, 1):
            status(f"finding camera moves {i}/{len(old)}")

            def check(t, picture):
                if stop():
                    raise Stopped
            r = analyze(p, check)
            tmp = d / "partial.npz"
            np.savez_compressed(tmp, thumb_times=s["thumb_times"], **r)
            tmp.replace(d / "signals.npz")
            s["camera"] = r["camera"]
        return failed

    def _sounds(self):
        with self.lock:
            if self.sound_model is None:
                self.sound_model = senses.Sounds()
            return self.sound_model

    def name(self, name, moment_path, t, face=None):
        """Remember a face, or else how this frame looks, under a name."""
        names = saved_names()
        kind = "faces" if face is not None else "places"
        if face is None:
            d, s = next((d, s) for p, d, s in self.clips if p == moment_path)
            face = s["emb"][int(np.abs(s["thumb_times"] - t).argmin())]
        names.setdefault(name, {}).setdefault(kind, []).append([round(float(x), 5) for x in face])
        NAMES.write_text(json.dumps(names, ensure_ascii=False), "utf8")

    def _hits(self, query, look_in, rotation):
        """Per clip, a list of (time, strength, why). Then what narrows the picture search,
        the words left for it, and whether only the hits may be shown."""
        look, kind = understand(query, look_in)
        hits = [[] for _ in self.clips]
        only = kind not in ("Everything", "Picture")
        if kind in ("Everything", "Speech"):
            for h, (_, _, s) in zip(hits, self.clips):
                h += [(t, 1.2, f"says \u201c{w}\u201d") for t, w in senses.find_words(look, s.get("speech") or [])]
        if kind in ("Everything", "Written text"):
            for h, (_, _, s) in zip(hits, self.clips):
                h += [(s["thumb_times"][k], 1.2, f"text \u201c{w}\u201d")
                      for k, w in senses.find_words(look, s.get("text") or [])]
        if kind in ("Everything", "Sound") and any(s.get("sounds") for _, _, s in self.clips):
            e = self._sounds().text(look)
            for h, (_, _, s) in zip(hits, self.clips):
                if s.get("sounds") and len(s["sounds"]["times"]):
                    for t, v in zip(s["sounds"]["times"], scale(s["sounds"]["emb"] @ e, SOUND)):
                        if v >= 0 or kind == "Sound":
                            h.append((t, min(float(v), 1.0), "sound"))
        if only:
            return hits, None, None, True

        # Names and camera moves narrow things down; any other words are looked for in what is left.
        # One list per clip of (thumbnail strength, why), or None if nothing narrows it.
        rest, narrow = look, None
        for name, known in sorted(saved_names().items(), key=lambda n: -len(n[0])):
            m = re.search(rf"(?<!\w){re.escape(name)}(?!\w)", rest, re.I)
            if not m:
                continue
            rest, narrow = " ".join((rest[:m.start()] + " " + rest[m.end():]).split()), []
            for _, _, s in self.clips:
                v = np.full(len(s["emb"]), -9.0)
                if "places" in known:
                    v = np.maximum(v, scale((s["emb"] @ np.array(known["places"]).T).max(1), PLACE))
                if "faces" in known and s.get("faces") and len(s["faces"]["frames"]):
                    f = scale((s["faces"]["emb"] @ np.array(known["faces"]).T).max(1), FACE)
                    np.maximum.at(v, s["faces"]["frames"], f)
                narrow.append((v, name))
            break
        move, rest = senses.find_move(rest)
        if move:
            for i, (_, _, s) in enumerate(self.clips):
                v = np.full(len(s["emb"]), -9.0)
                if "camera" in s:
                    v = senses.move_strength(s["camera"], move[1], rotation)
                    v = np.minimum(v[np.minimum((s["thumb_times"] * s["fps"]).round().astype(int), len(v) - 1)], 1.0)
                if i == 0 and narrow is None:
                    narrow = [None] * len(self.clips)
                old = narrow[i]
                narrow[i] = (v, move[0]) if old is None else (np.minimum(old[0], v), f"{old[1]}, {move[0]}")
        rest = re.sub(r"^(and|in|at|by|on|with|of|the|a|shot|\W)+\b|\b(and|in|at|by|on|with|of|shot|shots|\W)+$", "",
                      rest.strip(), flags=re.I).strip() if narrow else rest
        if narrow:                   # "pan left" or a name is not a sound
            hits = [[x for x in h if x[2] != "sound"] for h in hits]
        return hits, narrow, rest, False

    def moments(self, min_steady=60, query="", look_in="Everything", rotation=0):
        self.hidden = 0       # exact matches left out because the camera shakes there
        if not query.strip():
            return self._moments(min_steady)
        hits, narrow, rest, only = self._hits(query, look_in, rotation)
        q = self.text(rest) if rest else None
        found = self._moments(min_steady, True, hits, narrow, q, only)
        if not found and narrow and min_steady > 0:     # say so if it is only in shaky parts
            self.hidden = sum(m.match >= WEAK for m in self._moments(0, True, hits, narrow, q, only))
        return found

    def _moments(self, min_steady, searching=False, hits=None, narrow=None, q=None, only=False):
        found = []
        for i, (p, d, s) in enumerate(self.clips):
            fps, tt = float(s["fps"]), s["thumb_times"]
            st = steadiness(s["shake"])
            good = (st >= min_steady) & (s["tracked"] | (min_steady <= 0))
            sharp = s["sharp"][np.minimum((tt * fps).round().astype(int), len(st) - 1)]
            here = hits[i] if searching else []
            shown = set()
            if searching and not only:
                if q is not None:
                    looks = scale(s["emb"] @ q - BLUR_PENALTY * (sharp < BLURRY), PICTURE)
                if narrow:
                    must, why = narrow[i]
                    looks = np.where(must >= 0, must if q is None else looks, -9.0)
            edges = np.flatnonzero(np.diff(np.r_[0, good.astype(int), 0]))
            for a, b in zip(edges[::2], edges[1::2]):
                if (b - a) / fps < MIN_SECONDS:
                    continue
                inside = np.flatnonzero((tt >= a / fps) & (tt < b / fps))
                if not len(inside):
                    continue
                m = Moment(p, a / fps, b / fps, float(st[a:b].mean()), 0, None, -9.0)
                k = inside[int(np.argmax(sharp[inside]))]
                m.best = float(tt[k])
                if not searching:
                    m.match = 0.0
                elif not only:
                    k = inside[looks[inside].argmax()]
                    m.best, m.match, m.why = float(tt[k]), float(looks[k]), why if narrow else ""
                for t, strength, reason in here:
                    # A sound is spread over several seconds, so it only has to overlap.
                    if t < m.end and t + (senses.SPAN if reason == "sound" else 0) >= m.start:
                        shown.add((t, reason))
                        if strength > m.match:
                            m.best, m.match, m.why = float(np.clip(t, m.start, m.end)), strength, reason
                if m.match <= -9:           # ruled out
                    continue
                m.thumb = d / f"{inside[np.abs(tt[inside] - m.best).argmin()]:05d}.jpg"
                found.append(m)
            self.hidden += len({(t, r) for t, v, r in here if v >= 0} - shown)
        found.sort(key=lambda m: -(m.match if searching else m.steady))
        return found
