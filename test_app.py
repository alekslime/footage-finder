"""Drives the real window: load, filter, search, play. Muted. Needs a scanned folder."""
import sys, time
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication
import app as A
q = QApplication([]); q.setStyleSheet(A.STYLE)
w = A.Window(sys.argv[1]); w.audio.setMuted(True)
w.setAttribute(Qt.WA_ShowWithoutActivating); w.show()
def until(f, s):
    t = time.time()
    while not f():
        q.processEvents(); time.sleep(.01)
        assert time.time() - t < s, "timed out: " + w.state.text()
    return round(time.time() - t, 1)
print("ready", until(lambda: w.grid.count() > 0, 40), "s,", w.state.text())
n = w.grid.count()
w.slider.setValue(85); until(lambda: w.grid.count() not in (0, n), 10); print("85+:", w.state.text())
w.slider.setValue(60); until(lambda: w.grid.count() == n, 10)
first = w.found[0]; w.query.setText(sys.argv[3])
print("search", until(lambda: w.found and w.found[0] != first, 100), "s ->", w.grid.item(0).text().replace("\n", " ").encode("ascii", "replace").decode(), "|", w.state.text())
w.turn(270)
w.grid.itemClicked.emit(w.grid.item(0))
until(lambda: w.player.isPlaying() and w.player.position() > w.seek + 500, 20)
m = w.moment; pos = w.player.position() / 1000
print("playing", m.path.name, "at", pos, "moment", m.start, m.end); assert m.start <= pos <= m.end + .3
w.grab().save(sys.argv[2])
w.player.setPosition(int(m.end * 1000) - 300); until(lambda: not w.player.isPlaying(), 10)
print("stopped at", w.player.position() / 1000); assert abs(w.player.position() / 1000 - m.end) < .5
w.close(); print("PASS")
