"""Collect shots across searches in the real window and send them. Muted.
python test_edit.py SCANNED_FOLDER OUT.json SCREENSHOT.png "search" "another search" ..."""
import json, sys, time
from pathlib import Path
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication
import app as A


def main():
    folder, out, shot, *searches = sys.argv[1:]
    A.EDIT = Path(out)
    q = QApplication([]); q.setStyleSheet(A.STYLE)
    w = A.Window(folder); w.audio.setMuted(True); w.setAttribute(Qt.WA_ShowWithoutActivating); w.show()
    def until(f, s=300):
        t = time.time()
        while not f():
            q.processEvents(); time.sleep(.01)
            assert time.time() - t < s, "timed out: " + w.state.text()
    until(lambda: w.found); assert not w.send.isEnabled()
    wanted = []
    for text in searches:
        got = []; w.worker.results.connect(lambda t, m, h: got.append(t))
        w.query.setText(text); w.wait.stop(); w.search(); n = w.ticket; until(lambda: n in got); q.processEvents()
        w.grid.clearSelection()
        for i in range(min(3, w.grid.count())): w.grid.item(i).setSelected(True)
        wanted += [m for m in w.found[:3] if not w.in_edit(m)]
        w.add.click(); w.add.click()                 # twice adds nothing new
        assert len(w.edit) == len(wanted) and "\u2713" in w.grid.item(0).text()
    w.grab().save(shot); w.send.click(); print(w.state.text())
    shots = json.loads(Path(out).read_text("utf8"))["shots"]
    assert [(s["path"], s["start"]) for s in shots] == [(m.path.as_posix(), m.start) for m in wanted]
    assert all(s["width"] and s["start"] <= s["best"] <= s["end"] for s in shots)
    w.clear.click(); assert not w.edit and not w.send.isEnabled() and "\u2713" not in w.grid.item(0).text()
    w.close(); print(len(shots), "shots PASS")


if __name__ == "__main__":
    main()
