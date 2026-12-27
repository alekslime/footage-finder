"""Synthetic check: known camera paths must be scored in the right order."""
import sys, time
import cv2, numpy as np
import motion
rng = np.random.default_rng(1)
tex = cv2.GaussianBlur(rng.integers(0, 256, (900, 2400), np.uint8), (0, 0), 3)
tex = cv2.normalize(tex, None, 0, 255, cv2.NORM_MINMAX)
N, fps = 150, 25.0
t = np.arange(N) / fps
hand = np.cumsum(rng.normal(0, 1.5, (N, 2)), 0)
hand -= cv2.GaussianBlur(hand, (1, 51), 0)
paths = {"tripod": np.zeros((N, 2)),
         "smooth pan": np.c_[t * 120, t * 0],
         "handheld": hand,
         "pan + handheld": hand + np.c_[t * 120, t * 0]}
motion.probe = lambda p: (1920, 1080, fps, N / fps)
res = {}
for name, path in paths.items():
    def fake(p, w, h, f, path=path):
        for x, y in path:
            yield cv2.cvtColor(cv2.getRectSubPix(tex, (w, h), (float(500 + x + w / 2), float(300 + y + h / 2))), cv2.COLOR_GRAY2BGR)
    motion.frames = fake
    t0 = time.time()
    r = motion.analyze(name)
    res[name] = np.median(r["shake"])
    print(f"{name:15} shake {res[name]:6.2f}  speed {np.median(r['speed']):6.2f}  ({(time.time()-t0)/N*1000:.1f} ms/frame)")
assert max(res["tripod"], res["smooth pan"]) * 5 < min(res["handheld"], res["pan + handheld"])
print("PASS")
