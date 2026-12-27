"""Words, camera directions and ways of asking. Needs no footage or models."""
import os
import tempfile
from pathlib import Path

import cv2
import numpy as np

import motion
from index import cache_dir
from search import understand
from senses import find_move, find_words, move_strength

# Speech and signs: accents, small mistakes, whole phrases only.
said = [[1.0, "Happy"], [1.4, "birthday,"], [2.0, "Është"], [3.0, "restaurant"]]
assert [t for t, _ in find_words("happy birthday", said)] == [1.0]
assert [t for t, _ in find_words("eshte", said)] == [2.0]
assert [t for t, _ in find_words("restaurants", said)] == [3.0]
assert not find_words("birthday happy", said) and not find_words("art", said) and not find_words("!", said)

# Ways of asking.
assert understand("sound of rain") == ("rain", "Sound")
assert understand("engine sound") == ("engine", "Sound")
assert understand("someone saying happy birthday") == ("happy birthday", "Speech")
assert understand('"happy birthday"') == ("happy birthday", "Speech")
assert understand("sign that says exit") == ("exit", "Written text")
assert understand("golden hour") == ("golden hour", "Everything")
assert understand("engine sound", "Picture") == ("engine sound", "Picture")

assert find_move("pan left across a bedroom")[1] == "across a bedroom"
assert find_move("a frying pan")[0] is None and find_move("woman pushing a pram")[0] is None

# Camera directions, from made-up camera paths over a texture.
rng = np.random.default_rng(1)
tex = cv2.GaussianBlur(rng.integers(0, 256, (1200, 1600), np.uint8), (0, 0), 3)
tex = cv2.cvtColor(cv2.normalize(tex, None, 0, 255, cv2.NORM_MINMAX), cv2.COLOR_GRAY2BGR)
N, fps = 75, 25.0
motion.probe = lambda p: (1920, 1080, fps, N / fps)
paths = {"pan right": (2, 0, 1), "pan left": (-2, 0, 1), "tilt down": (0, 2, 1), "tilt up": (0, -2, 1),
         "zoom in": (0, 0, 1.004), "zoom out": (0, 0, 1 / 1.004), "static shot": (0, 0, 1)}
signal = {}
for name, (dx, dy, grow) in paths.items():
    def fake(p, w, h, f):
        for i in range(N):
            z = grow ** i
            m = np.array([[1 / z, 0, 800 + dx * i], [0, 1 / z, 600 + dy * i]]) @ np.array(
                [[1, 0, -w / 2], [0, 1, -h / 2], [0, 0, 1]])
            yield cv2.warpAffine(tex, m, (w, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
    motion.frames = fake
    signal[name] = motion.analyze(name)["camera"]
for name in paths:
    best = {q: float(np.median(move_strength(signal[name], find_move(q)[0][1]))) for q in paths}
    assert [q for q, v in best.items() if v >= 0] == [name], (name, best)
# Footage shot sideways and turned a quarter clockwise in the app: right becomes down.
assert np.median(move_strength(signal["pan right"], (0, 1, 0), 90)) > 0

# A clip moved, renamed or copied elsewhere is still known; a different one is not.
with tempfile.TemporaryDirectory() as t:
    a, b = Path(t, "a.mp4"), Path(t, "sub", "b.mp4")
    b.parent.mkdir()
    a.write_bytes(rng.bytes(900_000))
    first = cache_dir(a)
    a.rename(b)
    os.utime(b, (1, 1))
    assert cache_dir(b) == first
    a.write_bytes(rng.bytes(900_000))
    assert cache_dir(a) != first
print("PASS")
