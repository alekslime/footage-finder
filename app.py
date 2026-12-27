"""Footage Finder. Usage: python app.py [FOLDER]"""
import json
import os
import queue
import sys
import threading
import traceback
from pathlib import Path

from PySide6.QtCore import QObject, QSize, QSizeF, Qt, QTimer, QUrl, Signal
from PySide6.QtGui import QIcon, QImage, QPixmap, QTransform
from PySide6.QtMultimedia import QAudioOutput, QMediaPlayer
from PySide6.QtMultimediaWidgets import QGraphicsVideoItem
from PySide6.QtWidgets import (QApplication, QComboBox, QFileDialog, QGraphicsScene, QGraphicsView, QHBoxLayout,
                               QInputDialog, QLabel, QLineEdit, QListWidget, QListWidgetItem, QMainWindow, QMessageBox, QPushButton, QSlider, QSplitter,
                               QVBoxLayout, QWidget)

from index import CACHE, Stopped, index_folder
from motion import probe
from search import LOOK_IN, WEAK, Library

SHOWN = 200
ROTATIONS = CACHE / "rotations.json"
EDIT = Path(os.environ.get("APPDATA") or Path.home()) / "Footage Finder" / "edit.json"   # read by Beat Cuts
STYLE = """
* { font-family: 'Segoe UI'; font-size: 10pt; color: #e6e4e0; }
QMainWindow, QWidget { background: #181818; }
QLineEdit { background: #242424; border: 1px solid #3a3a3a; border-radius: 4px; padding: 8px; }
QLineEdit:focus { border-color: #e0a458; }
QPushButton, QComboBox { background: #2c2c2c; border: 1px solid #3a3a3a; border-radius: 4px; padding: 8px 14px; }
QPushButton:hover { background: #383838; }
QListWidget { border: none; outline: none; }
QListWidget::item { padding: 6px; border-radius: 4px; }
QListWidget::item:selected { background: #4a3a24; }
"""


def clock(t):
    return f"{int(t // 60)}:{t % 60:04.1f}"


def saved_rotations():
    return json.loads(ROTATIONS.read_text("utf8")) if ROTATIONS.exists() else {}


def send(edit, to=None):
    """Hand the chosen shots to the Beat Cuts panel in Premiere Pro. edit: [(Moment, rotation)]"""
    to = to or EDIT
    shots = []
    for m, rotation in edit:
        w, h, _, _ = probe(m.path)
        shots.append(dict(path=m.path.as_posix(), name=m.path.stem, start=m.start, end=m.end, best=m.best,
                          rotation=rotation, width=w, height=h))
    to.parent.mkdir(parents=True, exist_ok=True)
    tmp = to.with_suffix(".tmp")
    tmp.write_text(json.dumps({"shots": shots}, ensure_ascii=False), "utf8")
    tmp.replace(to)


class Preview(QGraphicsView):
    """Video that can be turned upright."""

    def __init__(self):
        super().__init__()
        self.setScene(QGraphicsScene(self))
        self.item = QGraphicsVideoItem()
        self.scene().addItem(self.item)
        self.setFrameShape(QGraphicsView.NoFrame)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.item.nativeSizeChanged.connect(self.fit)

    def turn(self, degrees):
        self.item.setRotation(degrees)
        self.fit()

    def fit(self, *_):
        size = self.item.nativeSize()
        if size.isValid() and not size.isEmpty():
            self.item.setSize(QSizeF(size))
            box = self.item.sceneBoundingRect()
            self.setSceneRect(box)
            self.fitInView(box, Qt.KeepAspectRatio)

    def resizeEvent(self, e):
        super().resizeEvent(e)
        self.fit()


class Worker(QObject):
    """Slow work lives here, off the window's thread.
    A plain Python thread, because PyTorch can crash in a QThread on Python 3.13."""
    status = Signal(str)
    ready = Signal()
    results = Signal(int, object, int)
    learning = Signal(str)     # what is still being learned, empty when done

    def __init__(self):
        super().__init__()
        self.lib = None
        self.note = ""
        self.wanted = None     # set by the window; a change stops the current scan
        self.learner = None
        self.jobs = queue.Queue()
        self.thread = threading.Thread(target=self.run, daemon=True)
        self.thread.start()

    def run(self):
        while job := self.jobs.get():
            job[0](*job[1:])

    def finish(self):
        self.wanted = None
        self.jobs.put(None)
        self.thread.join()
        if self.learner:
            self.learner.join(4)

    def open(self, folder):
        try:
            self.lib = None
            stop = lambda: self.wanted != folder
            if stop():
                return
            self.status.emit("Looking for clips…")
            failed = index_folder(folder, lambda m: self.status.emit("Scanning " + m), stop)
            lib = Library(folder)
            self.status.emit("Preparing search…")
            lib.embed(lambda m: self.status.emit("Preparing search " + m), stop)
            if not lib.clips:
                self.status.emit("No readable video clips in this folder")
                return
            self.lib = lib
            self.note = "" if not failed else ("  ·  Could not read: " + ", ".join(p.name for p, _ in failed[:3])
                                               + (f" and {len(failed) - 3} more" if len(failed) > 3 else ""))
            self.ready.emit()
            lib.warm_up()        # so the first search is quick
            self.learner = threading.Thread(target=self.learn, args=(lib, stop), daemon=True)
            self.learner.start()
        except Stopped:
            pass
        except Exception as e:
            traceback.print_exc()
            self.status.emit(f"Something went wrong: {e}")

    def learn(self, lib, stop):
        """Sounds, speech, signs and faces take longer, so searching already works meanwhile."""
        try:
            failed = lib.learn(self.learning.emit, stop)
            for name, why in failed.items():
                print(name, "failed:", why, file=sys.stderr)
            self.learning.emit("could not search " + ", ".join(failed) if failed else "")
        except Stopped:
            pass
        except Exception as e:
            traceback.print_exc()
            self.learning.emit(f"stopped learning: {e}")

    def search(self, ticket, query, steady, look_in, rotation):
        if self.lib is None:
            return
        try:
            if query.strip() and self.lib.model is None:
                self.status.emit("Starting search, the first one takes a moment…")
            found = self.lib.moments(steady, query, look_in, rotation)
            self.results.emit(ticket, found, self.lib.hidden)
        except Exception as e:
            traceback.print_exc()
            self.status.emit(f"Search failed: {e}")


class Window(QMainWindow):
    def __init__(self, folder=None):
        super().__init__()
        self.setWindowTitle("Footage Finder")
        self.resize(1280, 760)
        self.ticket, self.moment = 0, None
        self.folder, self.rotation, self.found, self.edit = folder, 0, [], []

        pick = QPushButton("Open folder")
        pick.clicked.connect(self.choose)
        self.query = QLineEdit(placeholderText="Search for anything: things, places, sounds, words, camera moves")
        self.query.setClearButtonEnabled(True)
        self.look_in = QComboBox()
        self.look_in.addItems(LOOK_IN)
        self.look_in.setToolTip("Where to look for your words")
        self.look_in.currentTextChanged.connect(lambda: self.wait.start())
        self.slider = QSlider(Qt.Horizontal, minimum=0, maximum=95, value=60)
        self.slider.setFixedWidth(180)
        self.slider_label = QLabel()
        self.slider_label.setFixedWidth(130)
        top = QHBoxLayout()
        rotate = QPushButton("Rotate view")
        rotate.setToolTip("Turn sideways footage upright. Your files are not changed.")
        rotate.clicked.connect(lambda: self.turn((self.rotation + 90) % 360, save=True))
        for w in (pick, self.query, self.look_in, self.slider_label, self.slider, rotate):
            top.addWidget(w)

        self.grid = QListWidget(viewMode=QListWidget.IconMode, resizeMode=QListWidget.Adjust,
                                movement=QListWidget.Static, uniformItemSizes=True, spacing=4,
                                selectionMode=QListWidget.ExtendedSelection)
        self.grid.itemClicked.connect(self.play)

        self.video = Preview()
        self.audio = QAudioOutput()
        self.player = QMediaPlayer(self)
        self.player.setVideoOutput(self.video.item)
        self.player.setAudioOutput(self.audio)
        self.player.positionChanged.connect(self.stop_at_end)
        self.player.mediaStatusChanged.connect(self.loaded)
        self.info = QLabel("Click a moment to play it", alignment=Qt.AlignCenter)
        self.info.setWordWrap(True)
        again = QPushButton("Play whole moment")
        again.clicked.connect(lambda: self.play_from(self.moment and self.moment.start))
        name = QPushButton("Name this")
        name.setToolTip("Name the person, place or thing in this shot, then search for that name")
        name.clicked.connect(self.name_this)
        buttons = QHBoxLayout()
        buttons.addWidget(again)
        buttons.addWidget(name)
        self.add = QPushButton("Add to edit")
        self.add.setToolTip("Collect the selected shots. Ctrl or Shift+click selects several.")
        self.add.clicked.connect(self.add_to_edit)
        self.clear = QPushButton("Clear edit")
        self.clear.clicked.connect(lambda: self.set_edit([]))
        self.send = QPushButton()
        self.send.setToolTip("Then press Build rough cut in the Beat Cuts panel in Premiere Pro")
        self.send.clicked.connect(self.send_edit)
        collect = QHBoxLayout()
        for b in (self.add, self.clear, self.send):
            collect.addWidget(b)
        side = QWidget()
        sl = QVBoxLayout(side)
        sl.addWidget(self.video, 1)
        sl.addWidget(self.info)
        sl.addLayout(buttons)
        sl.addLayout(collect)

        split = QSplitter()
        split.addWidget(self.grid)
        split.addWidget(side)
        split.setSizes([760, 520])
        self.state = QLabel("Open a folder of clips to start")
        body = QWidget()
        lay = QVBoxLayout(body)
        lay.addLayout(top)
        lay.addWidget(split, 1)
        self.extra = QLabel(alignment=Qt.AlignRight)
        foot = QHBoxLayout()
        foot.addWidget(self.state, 1)
        foot.addWidget(self.extra)
        lay.addLayout(foot)
        self.setCentralWidget(body)

        self.wait = QTimer(self, singleShot=True, interval=350)
        self.wait.timeout.connect(self.search)
        self.query.textChanged.connect(lambda: self.wait.start())
        self.slider.valueChanged.connect(self.slid)
        self.slid(60)

        self.worker = Worker()
        self.worker.status.connect(self.state.setText)
        self.worker.ready.connect(self.search)
        self.worker.results.connect(self.show_results)
        self.worker.learning.connect(self.learned)
        self.turn(0)
        self.set_edit([])
        if folder:
            self.open(folder)

    def open(self, folder):
        self.player.stop()
        self.moment, self.folder, self.found = None, folder, []
        self.turn(saved_rotations().get(folder.replace("\\", "/"), 0))
        self.extra.setText("")
        self.worker.wanted = folder
        self.worker.jobs.put((self.worker.open, folder))

    def turn(self, degrees, save=False):
        self.rotation = degrees
        upright = degrees % 180 == 0
        self.grid.setIconSize(QSize(216, 122) if upright else QSize(136, 242))
        self.grid.setGridSize(QSize(236, 180) if upright else QSize(180, 306))
        self.video.turn(degrees)
        self.fill()
        if save and self.folder:
            ROTATIONS.parent.mkdir(exist_ok=True)
            ROTATIONS.write_text(json.dumps({**saved_rotations(), self.folder.replace("\\", "/"): degrees}), "utf8")
        if save and self.query.text().strip():
            self.search()          # left and right may have changed

    def choose(self):
        d = QFileDialog.getExistingDirectory(self, "Choose a folder of clips")
        if d:
            self.open(d)

    def slid(self, v):
        self.slider_label.setText(f"Steadiness {v}+" if v else "Steadiness: any")
        self.wait.start()

    def search(self):
        self.ticket += 1
        self.worker.jobs.put((self.worker.search, self.ticket, self.query.text(), self.slider.value(),
                              self.look_in.currentText(), self.rotation))

    def learned(self, what):
        self.extra.setText(f"Still {what}" if what.startswith(("listening", "reading", "finding")) else what.capitalize())
        if not what and self.query.text().strip() and not self.player.isPlaying():
            self.search()          # there may be more to find now

    def show_results(self, ticket, moments, hidden):
        if ticket != self.ticket:      # a newer search is on its way
            return
        self.found = moments
        self.fill()
        asked = self.query.text().strip()
        more = f", showing the first {SHOWN}" if len(moments) > SHOWN else ""
        shaky = f"  ·  {hidden} more in shaky parts, lower Steadiness to see them" if hidden and asked else ""
        if not moments:
            text = "Nothing found" if asked else "No moments this steady"
        elif asked and moments[0].match < WEAK:
            text = "No strong matches. These are the closest."
        else:
            text = f"{len(moments)} moments{more}{self.worker.note}"
        self.state.setText(text + shaky)

    def in_edit(self, m):
        return any(e.path == m.path and e.start < m.end and m.start < e.end for e, _ in self.edit)

    def add_to_edit(self):
        items = sorted(self.grid.selectedItems(), key=self.grid.row)
        new = [it.data(Qt.UserRole) for it in items]
        new = [m for m in new if not self.in_edit(m)]
        if not items:
            self.state.setText("Click a shot first. Ctrl or Shift+click selects several.")
        self.set_edit(self.edit + [(m, self.rotation) for m in new])

    def set_edit(self, edit):
        self.edit = edit
        n = len(edit)
        self.send.setText(f"Send {n} to Premiere" if n else "Send to Premiere")
        self.send.setEnabled(n > 0)
        self.clear.setEnabled(n > 0)
        for i in range(self.grid.count()):
            self.label(self.grid.item(i))

    def send_edit(self):
        try:
            send(self.edit)
            self.state.setText(f"Sent {len(self.edit)} shots. In Premiere, open Window > Extensions > Beat Cuts and press Build rough cut.")
        except Exception as e:
            traceback.print_exc()
            self.state.setText(f"Could not send the shots: {e}")

    def label(self, it):
        m = it.data(Qt.UserRole)
        why = ("weak match" if m.match < WEAK else m.why) if self.query.text().strip() else ""
        it.setText(f"{'\u2713 ' if self.in_edit(m) else ''}{m.path.stem}  {clock(m.start)}\u2013{clock(m.end)}\n"
                   f"{why or f'steady {m.steady:.0f}'}")

    def fill(self):
        turn = QTransform().rotate(self.rotation)
        self.grid.clear()
        for m in self.found[:SHOWN]:
            it = QListWidgetItem(QIcon(QPixmap(str(m.thumb)).transformed(turn)), "")
            it.setData(Qt.UserRole, m)
            self.label(it)
            self.grid.addItem(it)

    def name_this(self):
        lib, m = self.worker.lib, self.moment
        if lib is None or m is None:
            self.state.setText("Click a moment first, then name who or what is in it")
            return
        self.player.pause()
        t = self.player.position() / 1000
        name, ok = QInputDialog.getText(self, "Name this", "Who or what is in this shot?")
        name = " ".join(name.split())
        if not ok or not name:
            return
        try:
            self.state.setText(self.remember(lib, m, t, name))
        except Exception as e:
            traceback.print_exc()
            self.state.setText(f"Could not save the name: {e}")
            return
        self.query.setText(name)
        self.search()

    def remember(self, lib, m, t, name):
        import cv2
        from senses import Faces
        self.faces = getattr(self, "faces", None) or Faces()
        s = next(s for p, _, s in lib.clips if p == m.path)
        k = int(abs(s["thumb_times"] - t).argmin())
        for _, face, crop in self.faces.look(cv2.imread(str(m.thumb.parent / f"{k:05d}.jpg"))):
            if self.is_this(name, crop):
                lib.name(name, m.path, t, face)
                return f"Saved. Search for {name} to find them."
        lib.name(name, m.path, t)
        return f"Saved. Search for {name} to find shots that look like this."

    def is_this(self, name, crop):
        h, w = crop.shape[:2]
        box = QMessageBox(QMessageBox.NoIcon, "Name this", f"Is this {name}?", QMessageBox.Yes | QMessageBox.No, self)
        box.setIconPixmap(QPixmap.fromImage(QImage(crop.tobytes(), w, h, w * 3, QImage.Format_BGR888)))
        return box.exec() == QMessageBox.Yes

    def play(self, item):
        if item is None:
            return
        m = self.moment = item.data(Qt.UserRole)
        self.info.setText(f"{m.path.name}   {clock(m.start)} to {clock(m.end)}   steady {m.steady:.0f}")
        # With a search, begin just before the matching frame; otherwise at the start.
        self.play_from(max(m.start, m.best - 1) if self.query.text().strip() else m.start)

    def play_from(self, t):
        if t is None or self.moment is None:
            return
        self.seek = int(t * 1000)
        url = QUrl.fromLocalFile(str(self.moment.path))
        if self.player.source() != url:
            self.player.setSource(url)     # loaded() starts playback
        else:
            self.player.setPosition(self.seek)
            self.player.play()

    def loaded(self, status):
        if status == QMediaPlayer.LoadedMedia:
            self.player.setPosition(self.seek)
            self.player.play()

    def stop_at_end(self, ms):
        if self.moment and ms >= self.moment.end * 1000 and self.player.isPlaying():
            self.player.pause()

    def closeEvent(self, e):
        self.player.stop()
        self.hide()
        self.worker.finish()
        super().closeEvent(e)


if __name__ == "__main__":
    app = QApplication(sys.argv)
    app.setStyleSheet(STYLE)
    w = Window(sys.argv[1] if len(sys.argv) > 1 else None)
    w.show()
    sys.exit(app.exec())
