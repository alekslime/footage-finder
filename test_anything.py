"""The real window: learning, sounds, speech, naming. Muted.
python test_anything.py FOLDER SCREENSHOT "words spoken in it" "a sound in it"
Use a throwaway folder. Its cache and names are kept apart from yours."""
import os, sys, time
from pathlib import Path
if __name__ == "__main__":        # scanning processes inherit this
    os.environ["FOOTAGE_FINDER_CACHE"] = str(Path(sys.argv[2]).resolve().parent / "anything_cache")
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication
import app as A, search


def main():
    folder, shot, words, noise = sys.argv[1:]
    search.NAMES.unlink(missing_ok=True)
    q = QApplication([]); q.setStyleSheet(A.STYLE)
    w = A.Window(folder); w.audio.setMuted(True); w.setAttribute(Qt.WA_ShowWithoutActivating); w.show()
    done = []; w.worker.learning.connect(lambda m: done.append(1) if not m else None)
    def until(f, s):
        t = time.time()
        while not f():
            q.processEvents(); time.sleep(.01)
            assert time.time() - t < s, f"timed out: {w.state.text()} | {w.extra.text()}"
    def ask(text, look_in="Everything"):
        got = []; w.worker.results.connect(lambda t, m, h: got.append(t))
        w.look_in.setCurrentText(look_in); w.query.setText(text); w.wait.stop(); w.search(); n = w.ticket
        until(lambda: n in got, 300); q.processEvents(); return w.found
    w.slider.setValue(0)
    until(lambda: w.worker.lib, 900); print("search usable; still learning:", w.extra.text())
    until(lambda: done, 1200); print("learned everything")
    r = ask(words); print(words, "->", r[0].path.name, r[0].why.encode("ascii", "replace").decode()); assert r[0].why.startswith("says")
    w.grid.itemClicked.emit(w.grid.item(0)); until(lambda: w.player.isPlaying() and w.player.position() > w.seek + 200, 60)
    assert abs(w.player.position() / 1000 - r[0].best) < 2.5
    r = ask(noise, "Sound"); print(noise, "->", r[0].path.name); assert r[0].match >= 0 and r[0].why == "sound"
    assert not ask("xylophone zebra", "Speech") and "Nothing found" in w.state.text()
    # Name what is in a shot, then find it by that name, alone and with other words.
    r = ask(noise, "Sound"); target = r[0].path
    w.play(w.grid.item(0)); until(lambda: w.player.isPlaying(), 60); w.player.pause()
    w.is_this = lambda name, crop: True
    A.QInputDialog.getText = staticmethod(lambda *a: ("Zorblax", True))
    w.name_this(); print(w.state.text())
    r = ask("zorblax"); print("zorblax ->", r[0].path.name, round(r[0].match, 2)); assert r[0].match > 0 and target in [m.path for m in r]
    ask("zorblax"); w.grab().save(shot)
    t = time.time(); w.close(); assert time.time() - t < 6; print("PASS")


if __name__ == "__main__":
    main()
