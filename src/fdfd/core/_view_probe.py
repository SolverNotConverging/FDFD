"""Nearest-sample probes on staggered, rectilinear field lattices."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class Probe:
    """Gather profiles without allocating a full 3D point cloud or a search tree."""

    axes: tuple
    coordinates: tuple
    values: np.ndarray
    label: str

    @property
    def headers(self):
        return (
            "distance (m)",
            *(f"{a} (m)" for a in self.axes),
            *(f"sample {a} (m)" for a in self.axes),
            "offset (m)",
            self.label,
        )

    def profile(self, start, end=None, count=101):
        """Columns give distance along the cut, query point, sample point, offset and value."""
        first = np.asarray(start, dtype=float)
        last = first if end is None else np.asarray(end, dtype=float)
        for point in (first, last):
            if point.shape != (len(self.axes),) or not np.isfinite(point).all():
                raise ValueError(f"Enter one finite coordinate per axis ({', '.join(self.axes)}) in metres.")
        if end is not None and not 2 <= count <= 10000:
            raise ValueError("Choose between 2 and 10,000 points on the line.")
        locations = np.linspace(first, last, 1 if end is None else count)
        distances = np.linalg.norm(locations - first, axis=1)
        indices = []
        nearest = np.empty_like(locations)
        for i, axis in enumerate(self.coordinates):
            # Search each axis independently. Use the lower sample at a midpoint.
            idx = np.searchsorted((axis[1:] + axis[:-1]) / 2, locations[:, i])
            nearest[:, i] = axis[idx]
            indices.append(idx)
        offsets = np.linalg.norm(nearest - locations, axis=1)
        return np.column_stack((distances, locations, nearest, offsets, self.values[tuple(indices)]))

    def save(self, path, data):
        np.savetxt(
            Path(path),
            data,
            delimiter=",",
            comments="",
            header=",".join(self.headers),
            fmt="%.16g",
            encoding="utf-8",
        )


def inspect_samples(parent, samples):
    """Create a modal inspector for a snapshot of the current field and phase."""
    from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
    from matplotlib.figure import Figure
    from PySide6.QtWidgets import (
        QDialog,
        QFileDialog,
        QGridLayout,
        QHBoxLayout,
        QLabel,
        QLineEdit,
        QMessageBox,
        QPushButton,
        QSpinBox,
        QVBoxLayout,
    )

    dialog = QDialog(parent)
    dialog.setWindowTitle("Probe and line cut")
    dialog.resize(690, 525)
    layout = QVBoxLayout(dialog)
    layout.addWidget(QLabel(f"{samples.label}   ·   Nearest displayed sample in metres"))
    grid = QGridLayout()
    layout.addLayout(grid)
    start, end = [], []
    for i, axis in enumerate(samples.axes):
        grid.addWidget(QLabel(f"{axis} (m)"), 0, i + 1)
        for row, (editors, bound) in enumerate(((start, np.min), (end, np.max)), 1):
            editor = QLineEdit(f"{bound(samples.coordinates[i]):.10g}")
            editors.append(editor)
            grid.addWidget(editor, row, i + 1)
    grid.addWidget(QLabel("Start / probe"), 1, 0)
    grid.addWidget(QLabel("End"), 2, 0)
    actions = QHBoxLayout()
    layout.addLayout(actions)
    probe, plot, save = QPushButton("Probe start"), QPushButton("Plot line"), QPushButton("Save CSV…")
    size = QSpinBox()
    size.setRange(2, 10000)
    size.setValue(101)
    size.setSuffix(" points")
    for control in (probe, size, plot, save):
        actions.addWidget(control)
    figure = Figure(layout="constrained")
    axes = figure.subplots()
    canvas = FigureCanvasQTAgg(figure)
    layout.addWidget(canvas)
    message = QLabel()
    message.setWordWrap(True)
    layout.addWidget(message)
    data = None

    def invalidate():
        save.setEnabled(False)
        message.setText("Select Probe start or Plot line to update the values.")

    def draw(line):
        nonlocal data
        try:
            first = [float(edit.text()) for edit in start]
            last = [float(edit.text()) for edit in end] if line else None
            data = samples.profile(first, last, size.value())
        except ValueError as error:
            message.setText(str(error))
            save.setEnabled(False)
            return
        axes.clear()
        axes.set(xlabel="Distance along cut (m)", ylabel=samples.label)
        axes.plot(data[:, 0], data[:, -1], ".-" if line else "o", markersize=4 if line else 8)
        canvas.draw_idle()
        point = ", ".join(f"{v:.6g}" for v in data[0, 1 + len(start) : -2])
        message.setText(
            f"Start value {data[0, -1]:.7g} at ({point}) m. "
            f"Largest distance to a displayed sample {data[:, -2].max():.5g} m."
        )
        save.setEnabled(True)

    def export():
        path, _ = QFileDialog.getSaveFileName(dialog, "Save displayed samples", "profile.csv", "CSV (*.csv)")
        if path:
            try:
                samples.save(path, data)
            except OSError as error:
                QMessageBox.warning(dialog, "Cannot save profile", str(error))

    for editor in start + end:
        editor.textChanged.connect(invalidate)
    size.valueChanged.connect(invalidate)
    probe.clicked.connect(lambda: draw(False))
    plot.clicked.connect(lambda: draw(True))
    save.clicked.connect(export)
    draw(True)
    dialog.exec()
    dialog.deleteLater()
