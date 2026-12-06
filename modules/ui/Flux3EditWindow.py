import sys
from argparse import ArgumentTypeError
from pathlib import Path

from scripts.flux3_edit import is_url, megapixels

from PySide6.QtCore import QProcess, Qt
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import (
    QCheckBox,
    QDialog,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)


class Flux3EditWindow(QDialog):
    def __init__(self, parent, remote_repo: str):
        super().__init__(parent)
        self.setWindowTitle("FLUX.3 Klein Image Editing")
        self.resize(700, 750)
        self.repo = Path(__file__).resolve().parents[2]

        self.references = QPlainTextEdit()
        self.references.setPlaceholderText("One image path or HTTP(S) URL per line")
        self.references.setMaximumHeight(90)
        self.prompt = QPlainTextEdit()
        self.prompt.setMaximumHeight(105)
        self.resize_mp = QLineEdit()
        self.resize_mp.setPlaceholderText("Original dimensions")
        self.output = QLineEdit(str(Path.cwd() / "edit.png"))
        self.seed = QLineEdit("0")
        self.steps = QSpinBox()
        self.steps.setRange(4, 16)
        self.steps.setValue(16)
        self.offload = QCheckBox()
        self.host = QLineEdit()
        self.host.setPlaceholderText("Leave blank to run locally")
        self.remote_repo = QLineEdit(remote_repo or "/workspace/OneTrainer")
        self.remote_repo.setEnabled(False)
        self.host.textChanged.connect(lambda host: self.remote_repo.setEnabled(bool(host.strip())))

        self.form = QWidget()
        form = QFormLayout(self.form)
        form.addRow("Reference images", self.with_picker(self.references, "Add files…", self.pick_images))
        form.addRow("Edit prompt", self.prompt)
        form.addRow("Total Pixel Resize (MP)", self.resize_mp)
        form.addRow("Save image", self.with_picker(self.output, "Browse…", self.pick_output))
        form.addRow("Seed", self.seed)
        form.addRow("Denoising steps", self.steps)
        form.addRow("CPU offload", self.offload)
        form.addRow("Cloud SSH host", self.host)
        form.addRow("Cloud OneTrainer directory", self.remote_repo)

        self.run_button = QPushButton("Generate Edit")
        self.run_button.clicked.connect(self.generate)
        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setMaximumBlockCount(500)
        self.log.setMaximumHeight(110)
        self.preview = QLabel()
        self.preview.setAlignment(Qt.AlignmentFlag.AlignCenter)

        layout = QVBoxLayout(self)
        layout.addWidget(self.form)
        layout.addWidget(self.run_button)
        layout.addWidget(self.log)
        layout.addWidget(self.preview, 1)

        self.process = QProcess(self)
        self.process.setWorkingDirectory(str(self.repo))
        self.process.setProcessChannelMode(QProcess.ProcessChannelMode.MergedChannels)
        self.process.readyReadStandardOutput.connect(self.read_log)
        self.process.finished.connect(self.finished_run)
        self.process.errorOccurred.connect(self.process_error)

    @staticmethod
    def with_picker(field, label, callback):
        widget = QWidget()
        layout = QHBoxLayout(widget)
        layout.setContentsMargins(0, 0, 0, 0)
        button = QPushButton(label)
        button.clicked.connect(callback)
        layout.addWidget(field, 1)
        layout.addWidget(button)
        return widget

    def pick_images(self):
        files, _ = QFileDialog.getOpenFileNames(self, "Add Reference Images")
        if files:
            self.references.appendPlainText("\n".join(files))

    def pick_output(self):
        path, _ = QFileDialog.getSaveFileName(self, "Save Edited Image", self.output.text(), "PNG images (*.png)")
        if path:
            self.output.setText(path)

    def generate(self):
        try:
            args = self.command_args()
        except ValueError as exc:
            QMessageBox.warning(self, "Check Edit Settings", str(exc))
            return

        self.preview.clear()
        self.log.setPlainText("Starting FLUX.3 image editing…")
        self.form.setEnabled(False)
        self.run_button.setEnabled(False)
        self.process.start(args[0], args[1:])
        self.process.closeWriteChannel()

    def command_args(self):
        references = [line.strip() for line in self.references.toPlainText().splitlines() if line.strip()]
        if not 1 <= len(references) <= 10:
            raise ValueError("Add between one and ten reference images.")
        prompt = self.prompt.toPlainText().strip()
        if not prompt:
            raise ValueError("Enter an edit prompt.")
        if not self.output.text().strip():
            raise ValueError("Enter an output image path.")
        self.output_path = Path(self.output.text().strip()).expanduser().resolve()
        if not self.output_path.suffix:
            self.output_path = self.output_path.with_suffix(".png")
        try:
            seed = int(self.seed.text())
        except ValueError:
            raise ValueError("Enter an integer seed.") from None

        try:
            size = megapixels(self.resize_mp.text())
        except ArgumentTypeError as exc:
            raise ValueError(str(exc)) from exc

        host = self.host.text().strip()
        python = sys.executable
        if not host:
            executable = "Scripts/python.exe" if sys.platform == "win32" else "bin/python"
            python = self.repo / ".venv-flux3" / executable
            if not python.is_file():
                raise ValueError("Set up the local .venv-flux3 environment (see docs/Flux3ImageEditing.md), "
                                 "or enter a cloud SSH host.")

        args = [
            str(python), "-u", str(self.repo / "scripts/flux3_edit.py"),
            "--prompt", prompt, "--output", str(self.output_path),
            "--seed", str(seed), "--steps", str(self.steps.value()),
        ]
        for reference in references:
            if not is_url(reference):
                path = Path(reference).expanduser().resolve()
                if not path.is_file():
                    raise ValueError(f"Reference image does not exist: {path}")
                reference = str(path)
            args.extend(["--image", reference])
        if size is not None:
            args.extend(["--total-pixel-resize-mp", str(size)])
        if self.offload.isChecked():
            args.append("--cpu-offload")
        if host:
            remote_repo = self.remote_repo.text().strip()
            if not remote_repo.startswith("/"):
                raise ValueError("Enter an absolute cloud OneTrainer directory.")
            args.extend(["--ssh", host, "--remote-repo", remote_repo])
        return args

    def read_log(self):
        output = bytes(self.process.readAllStandardOutput()).decode(errors="replace")
        if output.strip():
            self.log.appendPlainText(output.rstrip())

    def finished_run(self, exit_code, exit_status):
        self.read_log()
        self.form.setEnabled(True)
        self.run_button.setEnabled(True)
        if exit_status != QProcess.ExitStatus.NormalExit or exit_code:
            self.log.appendPlainText(f"Image editing failed (exit code {exit_code}).")
            return
        self.log.appendPlainText(f"Saved {self.output_path}")
        image = QPixmap(str(self.output_path))
        if not image.isNull():
            self.preview.setPixmap(image.scaled(
                self.preview.size(), Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation,
            ))

    def process_error(self, error):
        self.log.appendPlainText(self.process.errorString())
        if error == QProcess.ProcessError.FailedToStart:
            self.form.setEnabled(True)
            self.run_button.setEnabled(True)

    def reject(self):
        if self.process.state() == QProcess.ProcessState.NotRunning:
            super().reject()

    def closeEvent(self, event):
        if self.process.state() != QProcess.ProcessState.NotRunning:
            event.ignore()
        else:
            super().closeEvent(event)
