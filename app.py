"""Footage Finder. Usage: python app.py [FOLDER]"""
import json
import sys
import traceback

from PySide6.QtCore import QObject, QSize, QSizeF, Qt, QThread, QTimer, QUrl, Signal, Slot
from PySide6.QtGui import QIcon, QPixmap, QTransform
from PySide6.QtMultimedia import QAudioOutput, QMediaPlayer
from PySide6.QtMultimediaWidgets import QGraphicsVideoItem
from PySide6.QtWidgets import (QApplication, QFileDialog, QGraphicsScene, QGraphicsView, QHBoxLayout, QLabel, QLineEdit, QListWidget,
                               QListWidgetItem, QMainWindow, QPushButton, QSlider, QSplitter,
                               QVBoxLayout, QWidget)

from index import CACHE, Stopped, index_folder
from search import WEAK, Library

SHOWN = 200
ROTATIONS = CACHE / "rotations.json"
STYLE = """
* { font-family: 'Segoe UI'; font-size: 10pt; color: #e6e4e0; }
QMainWindow, QWidget { background: #181818; }
QLineEdit { background: #242424; border: 1px solid #3a3a3a; border-radius: 4px; padding: 8px; }
QLineEdit:focus { border-color: #e0a458; }
QPushButton { background: #2c2c2c; border: 1px solid #3a3a3a; border-radius: 4px; padding: 8px 14px; }
QPushButton:hover { background: #383838; }
QListWidget { border: none; outline: none; }
QListWidget::item { padding: 6px; border-radius: 4px; }
QListWidget::item:selected { background: #4a3a24; }
"""


def clock(t):
    return f"{int(t // 60)}:{t % 60:04.1f}"


def saved_rotations():
    return json.loads(ROTATIONS.read_text("utf8")) if ROTATIONS.exists() else {}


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
    """Slow work lives here, off the window's thread."""
    status = Signal(str)
    ready = Signal()
    results = Signal(int, object)

    def __init__(self):
        super().__init__()
        self.lib = None
        self.note = ""
        self.wanted = None     # set by the window; a change stops the current scan

    @Slot(str)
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
        except Stopped:
            pass
        except Exception as e:
            traceback.print_exc()
            self.status.emit(f"Something went wrong: {e}")

    @Slot(int, str, int)
    def search(self, ticket, query, steady):
        if self.lib is None:
            return
        try:
            if query.strip() and self.lib.model is None:
                self.status.emit("Starting search, the first one takes a moment…")
            self.results.emit(ticket, self.lib.moments(steady, query))
        except Exception as e:
            traceback.print_exc()
            self.status.emit(f"Search failed: {e}")


class Window(QMainWindow):
    do_open = Signal(str)
    do_search = Signal(int, str, int)

    def __init__(self, folder=None):
        super().__init__()
        self.setWindowTitle("Footage Finder")
        self.resize(1280, 760)
        self.ticket, self.moment = 0, None
        self.folder, self.rotation, self.found = folder, 0, []

        pick = QPushButton("Open folder")
        pick.clicked.connect(self.choose)
        self.query = QLineEdit(placeholderText="Search your footage, e.g. golden hour")
        self.query.setClearButtonEnabled(True)
        self.slider = QSlider(Qt.Horizontal, minimum=0, maximum=95, value=60)
        self.slider.setFixedWidth(180)
        self.slider_label = QLabel()
        self.slider_label.setFixedWidth(130)
        top = QHBoxLayout()
        rotate = QPushButton("Rotate view")
        rotate.setToolTip("Turn sideways footage upright. Your files are not changed.")
        rotate.clicked.connect(lambda: self.turn((self.rotation + 90) % 360, save=True))
        for w in (pick, self.query, self.slider_label, self.slider, rotate):
            top.addWidget(w)

        self.grid = QListWidget(viewMode=QListWidget.IconMode, resizeMode=QListWidget.Adjust,
                                movement=QListWidget.Static, uniformItemSizes=True, spacing=4)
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
        side = QWidget()
        sl = QVBoxLayout(side)
        sl.addWidget(self.video, 1)
        sl.addWidget(self.info)
        sl.addWidget(again)

        split = QSplitter()
        split.addWidget(self.grid)
        split.addWidget(side)
        split.setSizes([760, 520])
        self.state = QLabel("Open a folder of clips to start")
        body = QWidget()
        lay = QVBoxLayout(body)
        lay.addLayout(top)
        lay.addWidget(split, 1)
        lay.addWidget(self.state)
        self.setCentralWidget(body)

        self.wait = QTimer(self, singleShot=True, interval=350)
        self.wait.timeout.connect(self.search)
        self.query.textChanged.connect(lambda: self.wait.start())
        self.slider.valueChanged.connect(self.slid)
        self.slid(60)

        self.thread = QThread(self)
        self.worker = Worker()
        self.worker.moveToThread(self.thread)
        self.do_open.connect(self.worker.open)
        self.do_search.connect(self.worker.search)
        self.worker.status.connect(self.state.setText)
        self.worker.ready.connect(self.search)
        self.worker.results.connect(self.show_results)
        self.thread.start()
        self.turn(0)
        if folder:
            self.open(folder)

    def open(self, folder):
        self.player.stop()
        self.moment, self.folder, self.found = None, folder, []
        self.turn(saved_rotations().get(folder.replace("\\", "/"), 0))
        self.worker.wanted = folder
        self.do_open.emit(folder)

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

    def choose(self):
        d = QFileDialog.getExistingDirectory(self, "Choose a folder of clips")
        if d:
            self.open(d)

    def slid(self, v):
        self.slider_label.setText(f"Steadiness {v}+" if v else "Steadiness: any")
        self.wait.start()

    def search(self):
        self.ticket += 1
        self.do_search.emit(self.ticket, self.query.text(), self.slider.value())

    def show_results(self, ticket, moments):
        if ticket != self.ticket:      # a newer search is on its way
            return
        self.found = moments
        self.fill()
        weak = moments and self.query.text().strip() and moments[0].match < WEAK
        more = f", showing the first {SHOWN}" if len(moments) > SHOWN else ""
        self.state.setText("No strong matches. These are the closest." if weak
                           else f"{len(moments)} moments{more}{self.worker.note}")

    def fill(self):
        turn = QTransform().rotate(self.rotation)
        self.grid.clear()
        for m in self.found[:SHOWN]:
            weak = "  ·  weak match" if self.query.text().strip() and m.match < WEAK else ""
            it = QListWidgetItem(QIcon(QPixmap(str(m.thumb)).transformed(turn)),
                                 f"{m.path.stem}  {clock(m.start)}–{clock(m.end)}\nsteady {m.steady:.0f}{weak}")
            it.setData(Qt.UserRole, m)
            self.grid.addItem(it)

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
        self.worker.wanted = None
        self.thread.quit()
        self.thread.wait()
        super().closeEvent(e)


if __name__ == "__main__":
    app = QApplication(sys.argv)
    app.setStyleSheet(STYLE)
    w = Window(sys.argv[1] if len(sys.argv) > 1 else None)
    w.show()
    sys.exit(app.exec())
