"""Scan a folder once and cache the results. Usage: python index.py FOLDER"""
import hashlib
import os
import sys
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from motion import analyze

CACHE = Path(os.environ.get("FOOTAGE_FINDER_CACHE") or Path(__file__).parent / "cache")
PIECE = 256 * 1024
VIDEO = {".mp4", ".mov", ".mkv", ".avi", ".mxf", ".m4v", ".mts"}
WORKERS = max(1, (os.cpu_count() or 4) // 2 - 1)   # leave the PC usable


def find_videos(folder):
    return sorted(p for p in Path(folder).rglob("*")
                  if p.suffix.lower() in VIDEO and ".PRV" not in str(p) and p.is_file())


@lru_cache(maxsize=None)
def fingerprint(path, size, changed):
    """From the file's size and pieces of its contents, so a moved, copied or renamed clip is still known."""
    h = hashlib.sha1(str(size).encode())
    with open(path, "rb") as f:
        for at in (0, size // 2, max(0, size - PIECE)):
            f.seek(at)
            h.update(f.read(PIECE))
    return h.hexdigest()[:20]


def cache_dir(path):
    st = Path(path).stat()
    return CACHE / fingerprint(str(path), st.st_size, st.st_mtime_ns)


def low_priority():
    if os.name == "nt":
        import ctypes
        k = ctypes.windll.kernel32
        k.GetCurrentProcess.restype = ctypes.c_void_p
        k.SetPriorityClass(ctypes.c_void_p(k.GetCurrentProcess()), 0x4000)  # below normal


def index_one(path):
    out = cache_dir(path)
    if (out / "signals.npz").exists():
        return path
    out.mkdir(parents=True, exist_ok=True)
    times = []

    def thumb(t, img):
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])
        (out / f"{len(times):05d}.jpg").write_bytes(buf.tobytes())
        times.append(t)

    r = analyze(path, thumb)
    tmp = out / "partial.npz"
    np.savez_compressed(tmp, thumb_times=np.array(times), **r)
    tmp.replace(out / "signals.npz")     # only finished clips count as cached
    return path


class Stopped(Exception):
    pass


def index_folder(folder, progress=print, stop=lambda: False):
    clips = {cache_dir(p): p for p in find_videos(folder)}      # copies of a clip are scanned once
    todo = [p for d, p in clips.items() if not (d / "signals.npz").exists()]
    todo.sort(key=lambda p: -p.stat().st_size)
    failed = []
    if todo:
        with ProcessPoolExecutor(min(WORKERS, len(todo)), initializer=low_priority) as ex:
            jobs = {ex.submit(index_one, p): p for p in todo}
            left, i = set(jobs), 0
            progress(f"0/{len(todo)}")
            while left:
                done, left = wait(left, timeout=0.2, return_when=FIRST_COMPLETED)
                if stop():
                    workers = list(ex._processes.values())
                    ex.shutdown(wait=False, cancel_futures=True)
                    for w in workers:
                        w.terminate()      # their ffmpeg exits when its pipe closes
                    raise Stopped
                for j in done:
                    p, i, err = jobs[j], i + 1, j.exception()
                    if err:
                        failed.append((p, str(err)))
                    progress(f"{i}/{len(todo)} {p.name}" + (f" FAILED: {err}" if err else ""))
    return failed


if __name__ == "__main__":
    bad = index_folder(sys.argv[1], lambda m: print(m, flush=True))
    print("done,", len(bad), "failed")
