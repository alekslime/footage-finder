"""Awkward cases in the real window. python test_edges.py MIXED EMPTY BIG_UNSCANNED SCREENSHOT"""
import os, sys, time
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication
import app as A, index


def main():
    mixed, empty, big, shot = sys.argv[1:]
    q = QApplication([]); q.setStyleSheet(A.STYLE)
    w = A.Window(empty); w.audio.setMuted(True); w.setAttribute(Qt.WA_ShowWithoutActivating); w.show()
    def until(f, s):
        t = time.time()
        while not f():
            q.processEvents(); time.sleep(.01)
            assert time.time() - t < s, "timed out: " + w.state.text()
        return round(time.time() - t, 1)
    until(lambda: "No readable" in w.state.text(), 10); print("empty folder ok")
    w.open(mixed); until(lambda: w.found, 90); print("mixed:", len(w.found), "moments,", w.state.text().encode("ascii", "replace").decode())
    assert "broken.mp4" in w.state.text()
    w.slider.setValue(0); until(lambda: any("phone" in m.path.name for m in w.found) and len(w.found) >= 5, 10)
    played = []
    for i, m in enumerate(w.found):
        w.play(w.grid.item(i)); until(lambda: w.player.isPlaying() and w.player.position() > w.seek + 200, 15); played.append(m.path.suffix)
        if "phone" in m.path.name: w.grab().save(shot); print("rotated clip native size", w.video.item.nativeSize().toTuple())
    print("played", played)
    w.query.setText("race car on a track"); until(lambda: any(m.match for m in w.found), 60)
    print("race car ->", [(m.path.name.encode("ascii", "replace").decode(), round(m.match, 3)) for m in w.found]); assert w.found[0].path.name.startswith(("golden", "4k"))
    from pathlib import Path
    index.CACHE = Path(shot).resolve().parent / "cancel_cache"      # force a real scan
    os.environ["FOOTAGE_FINDER_CACHE"] = str(index.CACHE)           # for the scanning processes
    w.open(big); until(lambda: "Scanning" in w.state.text(), 20); 
    t = time.time()
    while time.time() - t < 4: q.processEvents()
    t = time.time(); w.close(); print("closed mid-scan in", round(time.time() - t, 1), "s"); assert time.time() - t < 5
    print("PASS")


if __name__ == "__main__":      # scanning starts new processes that import this file
    main()
