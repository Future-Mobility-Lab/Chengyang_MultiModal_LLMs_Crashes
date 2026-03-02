import sys, os, cv2
import json
from PyQt5.QtCore import Qt, QTimer
from PyQt5.QtWidgets import (
    QApplication, QWidget, QHBoxLayout, QVBoxLayout,
    QLabel, QSlider, QPushButton, QFileDialog
)
from PyQt5.QtGui import QImage, QPixmap
from PyQt5.QtWidgets import QLineEdit
from PyQt5.QtWidgets import QTableWidget, QTableWidgetItem, QComboBox
from PyQt5.QtWidgets import QRadioButton, QButtonGroup, QWidget, QHBoxLayout
from PyQt5.QtGui import QKeySequence
from PyQt5.QtWidgets import QShortcut
from PyQt5.QtWidgets import QSizePolicy



VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv"}

class VideoPlayer(QWidget):
    def __init__(self, label_text):
        super().__init__()
        # UI
        self.tag = QLabel(label_text, alignment=Qt.AlignCenter)
        self.video = QLabel(alignment=Qt.AlignCenter)
        self.slider = QSlider(Qt.Horizontal)
        self.slider.sliderMoved.connect(self.on_seek)

        btn_prev = QPushButton("◀frame")
        btn_next = QPushButton("frame▶")
        btn_prev.clicked.connect(lambda: self.step(-1))
        btn_next.clicked.connect(lambda: self.step(+1))

        btn_play = QPushButton("▶/Ⅱ")
        btn_play.setCheckable(True)
        btn_play.toggled.connect(self.on_play_toggled)

        ctrl = QHBoxLayout()
        ctrl.addWidget(btn_prev); ctrl.addWidget(btn_play); ctrl.addWidget(btn_next)

        layout = QVBoxLayout()
        layout.addWidget(self.tag)
        layout.addWidget(self.video, stretch=1)
        layout.addWidget(self.slider)
        layout.addLayout(ctrl)
        self.setLayout(layout)
        
        # Timer for playback
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.next_frame)

        # placeholders
        self.cap = None
        self.total_frames = 0
        self.fps = 25
        self.cur_frame = 0

    def load(self, path):
        """(Re)load a new video file"""
        if self.cap:
            self.cap.release()
        self.cap = cv2.VideoCapture(path)
        if not self.cap.isOpened():
            raise IOError(f"无法打开视频 {path}")
        self.total_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 25
        self.slider.setRange(0, max(0, self.total_frames - 1))
        self.show_frame(0)

    def show_frame(self, idx):
        idx = max(0, min(self.total_frames - 1, idx))
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = self.cap.read()
        if not ret:
            return
        self.cur_frame = idx
        self.slider.setValue(idx)
        h, w, _ = frame.shape
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        img = QImage(rgb.data, w, h, 3*w, QImage.Format_RGB888)
        pix = QPixmap.fromImage(img)
        self.video.setPixmap(pix.scaled(
            self.video.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))

    def next_frame(self):
        self.show_frame(self.cur_frame + 1)

    def step(self, delta):
        self.show_frame(self.cur_frame + delta)

    def on_seek(self, idx):
        self.show_frame(idx)

    def on_play_toggled(self, playing):
        if playing:
            interval = int(1000 / self.fps)
            self.timer.start(interval)
        else:
            self.timer.stop()

    def set_frame(self, idx):
        self.show_frame(idx)

    def current_frame(self):
        return self.cur_frame


class TriplePlayer(QWidget):
    def __init__(self):
        super().__init__()
        self.video_list = []
        self.current_idx = -1
        self.current_path = ""

        btn_open = QPushButton("Open")
        btn_prev_file = QPushButton("←")
        btn_next_file = QPushButton("→")
        self.path_label = QLabel("未选择文件", alignment=Qt.AlignCenter)

        btn_open.clicked.connect(self.open_file)
        btn_prev_file.clicked.connect(self.prev_file)
        btn_next_file.clicked.connect(self.next_file)

        top_layout = QHBoxLayout()
        top_layout.addWidget(btn_open)
        top_layout.addWidget(btn_prev_file)
        top_layout.addWidget(btn_next_file)
        top_layout.addStretch()
        top_layout.addWidget(self.path_label)

        self.pre_player  = VideoPlayer("pre")
        self.mid_player  = VideoPlayer("mid")
        self.post_player = VideoPlayer("post")

        mid_layout = QHBoxLayout()
        mid_layout.addWidget(self.pre_player)
        mid_layout.addWidget(self.mid_player)
        mid_layout.addWidget(self.post_player)

        self.gt_questions = [
            "is_daytime", "is_at_intersection", "trucks_vans_visible",
            "pedestrians_visible", "exactly_one_vehicle_involved",
            "exactly_two_vehicles_involved", "three_or_more_vehicles_involved",
            "rear_impact", "side_impact", "major_damage_visible",
            "vehicle_overturned_visible", "debris_visible"
        ]
        self.gt_table = QTableWidget(len(self.gt_questions), 3)
        self.gt_table.setHorizontalHeaderLabels(["Question", "Yes", "No"])
        for row, q in enumerate(self.gt_questions):
            item = QTableWidgetItem(q)
            item.setFlags(Qt.ItemIsEnabled)
            self.gt_table.setItem(row, 0, item)

            yes_rb = QRadioButton("Yes")
            no_rb  = QRadioButton("No")
            no_rb.setChecked(True)

            bg = QButtonGroup(self)
            bg.addButton(yes_rb)
            bg.addButton(no_rb)

            self.gt_table.setCellWidget(row, 1, yes_rb)
            self.gt_table.setCellWidget(row, 2, no_rb)
        
        players_layout = QHBoxLayout()
        players_layout.addWidget(self.pre_player)
        players_layout.addWidget(self.mid_player)
        players_layout.addWidget(self.post_player)

        mid_with_table = QHBoxLayout()
        mid_with_table.addLayout(players_layout, stretch=3)
        mid_with_table.addWidget(self.gt_table, stretch=1)

        btn_adjust = QPushButton("Adjust")
        btn_export  = QPushButton("Export")
        btn_select  = QPushButton("Output Path")
        self.output_path_edit = QLineEdit(alignment=Qt.AlignLeft)
        self.output_path_edit.setReadOnly(True)

        btn_adjust.clicked.connect(self.adjust)
        btn_export.clicked.connect(self.export)
        btn_select.clicked.connect(self.select_output_dir)

        bot_layout = QHBoxLayout()
        bot_layout.addWidget(btn_adjust)
        bot_layout.addWidget(btn_export)
        bot_layout.addWidget(btn_select)
        bot_layout.addWidget(self.output_path_edit)
        bot_layout.addStretch()

        main = QVBoxLayout()
        main.addLayout(top_layout)
        main.addLayout(mid_with_table)
        main.addLayout(bot_layout)
        self.setLayout(main)
        self.setWindowTitle("Annotation tool")


        QShortcut(QKeySequence('A'), self, activated=self.prev_file)
        QShortcut(QKeySequence('D'), self, activated=self.next_file)
        QShortcut(QKeySequence('X'), self, activated=self.adjust)
        QShortcut(QKeySequence('V'), self, activated=self.export)

    def open_file(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Choose video file", "", "Video Files (*.mp4 *.avi *.mov *.mkv)")
        if not path:
            return
        folder = os.path.dirname(path)
        files = sorted([
            f for f in os.listdir(folder)
            if os.path.splitext(f)[1].lower() in VIDEO_EXTS
        ])
        self.video_list = [os.path.join(folder, f) for f in files]
        basename = os.path.basename(path)
        self.current_idx = files.index(basename)
        self.load_current()

    def prev_file(self):
        if self.current_idx > 0:
            self.current_idx -= 1
            self.load_current()

    def next_file(self):
        if self.current_idx + 1 < len(self.video_list):
            self.current_idx += 1
            self.load_current()
    
    def select_output_dir(self):
        path = QFileDialog.getExistingDirectory(self, "Choose export menu", "")
        if path:
            self.output_dir = path
            self.output_path_edit.setText(path)

    def load_current(self):
        self.current_path = self.video_list[self.current_idx]
        parent = os.path.basename(os.path.dirname(self.current_path))
        name   = os.path.basename(self.current_path)
        self.path_label.setText(f"{parent}/{name}")

        for p in (self.pre_player, self.mid_player, self.post_player):
            p.load(self.current_path)

    def adjust(self):
        mid = self.mid_player.current_frame()
        total = self.mid_player.total_frames or 1
        pre  = max(0, mid - int(0.2 * total))
        post = min(total - 1, mid + int(0.2 * total))
        self.pre_player.set_frame(pre)
        self.post_player.set_frame(post)
    
    def export(self):
        if not hasattr(self, 'output_dir'):
            print("请先指定输出目录")
            return

        video_base = os.path.splitext(os.path.basename(self.current_path))[0]
        players = {
            'pre':  self.pre_player,
            'mid':  self.mid_player,
            'post': self.post_player
        }

        for tag, player in players.items():
            folder = os.path.join(self.output_dir, tag)
            os.makedirs(folder, exist_ok=True)

            idx = player.current_frame()
            cap = cv2.VideoCapture(self.current_path)
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ret, frame = cap.read()
            cap.release()
            #img_name = f"{video_base}_{tag}_{idx}.png"
            img_name = f"{video_base}_{tag}.png"
            img_path = os.path.join(folder, img_name)
            if ret:
                cv2.imwrite(img_path, frame)

            # result.json
            result_json_path = os.path.join(folder, "result.json")
            if os.path.exists(result_json_path):
                with open(result_json_path, "r", encoding="utf-8") as f:
                    try:
                        result_data = json.load(f)
                    except json.JSONDecodeError:
                        result_data = {}
            else:
                result_data = {}

            result_data[video_base] = {"frame": idx, "image": img_name}
            with open(result_json_path, "w", encoding="utf-8") as f:
                json.dump(result_data, f, ensure_ascii=False, indent=2)

            # result_groundtruth.json
            gt_json_path = os.path.join(folder, "result_groundtruth.json")
            if os.path.exists(gt_json_path):
                with open(gt_json_path, "r", encoding="utf-8") as f:
                    try:
                        gt_data = json.load(f)
                    except json.JSONDecodeError:
                        gt_data = {}
            else:
                gt_data = {}

            # Yes/No = 0/1
            gt_vals = {}
            for row, q in enumerate(self.gt_questions):
                yes_rb = self.gt_table.cellWidget(row, 1)
                gt_vals[q] = 1 if yes_rb.isChecked() else 0

            entry = {"image": img_name}
            entry.update(gt_vals)
            gt_data[video_base] = entry

            with open(gt_json_path, "w", encoding="utf-8") as f:
                json.dump(gt_data, f, ensure_ascii=False, indent=2)

        print(f"完成导出：{self.output_dir}/{{pre,mid,post}} 下的截图与两份 JSON")



if __name__ == "__main__":
    app = QApplication(sys.argv)
    win = TriplePlayer()
    win.resize(1200, 700)
    win.show()
    sys.exit(app.exec_())
