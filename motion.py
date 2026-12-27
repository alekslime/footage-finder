"""Camera-stability analysis. Reads video files only; never modifies them."""
import json
import subprocess
from fractions import Fraction

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d, uniform_filter1d

W = 480          # analysis width in pixels
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
MAX_FPS = 25.0   # enough to see hand shake (roughly 2-12 Hz)


def probe(path):
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
         "stream=width,height,avg_frame_rate:stream_side_data=rotation:format=duration",
         "-of", "json", str(path)], capture_output=True, text=True, creationflags=NO_WINDOW).stdout
    d = json.loads(out or "{}")
    if not d.get("streams") or "duration" not in d.get("format", {}):
        raise ValueError("not a readable video")
    s = d["streams"][0]
    w, h = s["width"], s["height"]
    rot = next((x["rotation"] for x in s.get("side_data_list", []) if "rotation" in x), 0)
    if abs(int(rot)) % 180 == 90:
        w, h = h, w
    return w, h, float(Fraction(s["avg_frame_rate"])), float(d["format"]["duration"])


def frames(path, w, h, fps):
    """Yield small BGR frames."""
    cmd = ["ffmpeg", "-v", "error", "-threads", "2", "-skip_loop_filter", "all", "-i", str(path), "-map", "0:v:0",
           "-vf", f"fps={fps},scale={w}:{h}:flags=area,format=bgr24", "-f", "rawvideo", "-"]
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, creationflags=NO_WINDOW)
    done = False
    try:
        while len(b := p.stdout.read(w * h * 3)) == w * h * 3:
            yield np.frombuffer(b, np.uint8).reshape(h, w, 3)
        done = True
    finally:
        p.stdout.close()
        if not done:
            p.kill()
        if p.wait() and done:
            raise RuntimeError(f"ffmpeg could not fully decode {path}")


def analyze(path, on_thumb=None):
    """Per-frame signals: shake and speed (% of frame width), camera move (right, down, in), sharpness, brightness."""
    cv2.setNumThreads(1)
    sw, sh, src_fps, duration = probe(path)
    fps = min(src_fps, MAX_FPS)
    h = int(round(W * sh / sw / 2)) * 2
    centre = np.array([W / 2, h / 2])
    prev, moves, tracked, sharp, luma = None, [], [], [], []
    for i, colour in enumerate(frames(path, W, h, fps)):
        if on_thumb and i % int(round(fps)) == 0:   # about one thumbnail per second
            on_thumb(i / fps, colour)
        f = cv2.cvtColor(colour, cv2.COLOR_BGR2GRAY)
        sharp.append(cv2.Laplacian(f, cv2.CV_32F).var())
        luma.append(f.mean())
        move, ok = (0.0, 0.0, 0.0, 0.0), prev is None
        if prev is not None:
            pts = cv2.goodFeaturesToTrack(prev, 200, 0.01, 12)
            if pts is not None and len(pts) >= 12:
                nxt, st, _ = cv2.calcOpticalFlowPyrLK(prev, f, pts, None, winSize=(21, 21), maxLevel=3)
                a, b = pts[st.ravel() == 1], nxt[st.ravel() == 1]
                if len(a) >= 12:
                    m, inl = cv2.estimateAffinePartial2D(a, b, ransacReprojThreshold=1.5)
                    if m is not None and inl.mean() > 0.3:
                        d = m[:, :2] @ centre + m[:, 2] - centre
                        move = (d[0], d[1], np.arctan2(m[1, 0], m[0, 0]) * W / 2,
                                np.log(np.hypot(m[0, 0], m[1, 0])) * W / 2)
                        ok = True
        moves.append(move)
        tracked.append(ok)
        prev = f
    if not moves:
        raise ValueError("no frames could be decoded")
    v = np.array(moves) * 100 / W                    # % of frame width per frame
    smooth = gaussian_filter1d(v, 0.4 * fps, axis=0)  # intended movement
    win = max(3, int(fps))
    shake = np.sqrt(uniform_filter1d(((v - smooth) ** 2).sum(1), win)) * fps
    speed = np.hypot(smooth[:, 0], smooth[:, 1]) * fps
    slow = gaussian_filter1d(v, fps, axis=0) * fps    # the picture slides the opposite way to the camera
    camera = np.stack([-slow[:, 0], -slow[:, 1], slow[:, 3]], 1).astype(np.float32)
    return dict(fps=fps, duration=duration, shake=shake, speed=speed, camera=camera,
                sharp=np.array(sharp), luma=np.array(luma), tracked=np.array(tracked))
