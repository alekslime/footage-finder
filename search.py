"""Find moments: steady stretches of each clip, optionally ranked by a text search."""
import re
import threading
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from index import Stopped, cache_dir, find_videos

MODEL = "google/siglip-base-patch16-224"
MIN_SECONDS = 2.0
BLURRY = 50          # sharpness below this is smeared or out of focus
BLUR_PENALTY = 0.03  # enough to drop a blurry frame below a sharp one that fits
WEAK = 0.055         # rough guide, set from test searches on clips and photos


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


class Library:
    def __init__(self, folder):
        self.clips = []
        for p in find_videos(folder):
            d = cache_dir(p)
            if (d / "signals.npz").exists():
                with np.load(d / "signals.npz") as z:
                    self.clips.append((p, d, {k: z[k] for k in z.files}))
        self.model = None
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

    def moments(self, min_steady=60, query=""):
        q = self.text(query) if query.strip() else None
        found = []
        for p, d, s in self.clips:
            fps, tt = float(s["fps"]), s["thumb_times"]
            st = steadiness(s["shake"])
            good = (st >= min_steady) & (s["tracked"] | (min_steady <= 0))
            edges = np.flatnonzero(np.diff(np.r_[0, good.astype(int), 0]))
            for a, b in zip(edges[::2], edges[1::2]):
                if (b - a) / fps < MIN_SECONDS:
                    continue
                inside = np.flatnonzero((tt >= a / fps) & (tt < b / fps))
                if not len(inside):
                    continue
                sharp = s["sharp"][np.minimum((tt[inside] * fps).round().astype(int), len(st) - 1)]
                if q is not None:
                    sims = s["emb"][inside] @ q - BLUR_PENALTY * (sharp < BLURRY)
                    k, match = inside[sims.argmax()], float(sims.max())
                else:
                    k, match = inside[int(np.argmax(sharp))], 0.0
                found.append(Moment(p, a / fps, b / fps, float(st[a:b].mean()), float(tt[k]),
                                    d / f"{k:05d}.jpg", match))
        found.sort(key=lambda m: -(m.match if q is not None else m.steady))
        return found
