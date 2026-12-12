"""Optional Qt/PyVista window shared by all four solver families."""

import os
from importlib.util import find_spec

from ._view_model import (
    QUANTITIES,
    case_label,
    components,
    cut_plane,
    details,
    field_samples,
    follow_mode,
    summary,
    vector_component,
)
from ._view_scene import draw_scene, reset_camera
from .errors import ConfigurationError, FDFDError
from .results import FieldResult, Sweep, load

_SWEEP = {
    "waveguide": "Dispersion",
    "periodic": "Dispersion",
    "eigenfrequency": "Band diagram",
    "scattering": "Frequency sweep",
}


def missing_viewer_dependencies():
    """Check the optional packages without importing Qt or VTK."""
    return [name for name in ("PySide6", "pyvista", "pyvistaqt") if find_spec(name) is None]


class ResultViewer:
    """Inspect a solved case or sweep and compare tracked branches on the same colour scale."""

    def __init__(self, result, *, title=None):
        if not isinstance(result, (FieldResult, Sweep)):
            raise TypeError("Select a solved case, sweep or FDFD archive.")
        missing = missing_viewer_dependencies()
        if missing:
            raise ImportError(
                f"Missing {', '.join(missing)}. "
                'Install the optional viewer with python -m pip install -e ".[viewer]". '
                "Use result.plot() to create a static figure without Qt."
            )

        from PySide6.QtCore import Qt, QTimer
        from PySide6.QtWidgets import (
            QApplication,
            QCheckBox,
            QComboBox,
            QHBoxLayout,
            QLabel,
            QMainWindow,
            QPushButton,
            QSlider,
            QSpinBox,
            QVBoxLayout,
            QWidget,
        )

        self._app = QApplication.instance() or QApplication([])
        self._result = result
        self._sweep = isinstance(result, Sweep)
        self._current = result[0] if self._sweep else result
        self._chart = _SWEEP[result.family] if self._sweep else None
        self._plotter = None
        self._canvas = None
        self._limits = {}
        self._view = None
        self._update_phase = None

        class Window(QMainWindow):
            def closeEvent(window, event):
                self._timer.stop()
                if self._plotter is not None:
                    self._plotter.close()
                super().closeEvent(event)

        self._window = Window()
        self._window.setWindowTitle(title or f"FDFD viewer — {type(result).__name__}")
        self._window.resize(1100, 760)
        central = QWidget()
        self._window.setCentralWidget(central)
        layout = QVBoxLayout(central)
        selectors = QHBoxLayout()
        layout.addLayout(selectors)
        self._case = QComboBox()
        if self._sweep:
            self._case.addItems([case_label(c, i) for i, c in enumerate(result)])
            selectors.addWidget(QLabel("Case"))
            selectors.addWidget(self._case)
        self._mode = QSpinBox()
        if result.family != "scattering":
            selectors.addWidget(QLabel("Mode"))
            selectors.addWidget(self._mode)
        self._component = QComboBox()
        self._quantity = QComboBox()
        self._mesh = QCheckBox("Mesh")
        self._material = QCheckBox("Material")
        self._mesh.setChecked(True)
        self._material.setChecked(True)
        for item in (
            QLabel("Component"),
            self._component,
            QLabel("Quantity"),
            self._quantity,
            self._mesh,
            self._material,
        ):
            selectors.addWidget(item)
        selectors.addStretch()

        controls = QHBoxLayout()
        layout.addLayout(controls)
        self._phase = QSpinBox()
        self._phase.setRange(0, 359)
        self._phase.setSuffix("°")
        self._phase.setPrefix("Phase ")
        self._phase.setWrapping(True)
        self._play = QPushButton("Animate phase")
        self._play.setCheckable(True)
        self._timer = QTimer(self._window)
        self._timer.setInterval(80)
        self._timer.timeout.connect(lambda: self._phase.setValue((self._phase.value() + 10) % 360))
        self._play.toggled.connect(self._animate)
        self._phase.valueChanged.connect(self._rotate)
        controls.addWidget(self._phase)
        controls.addWidget(self._play)
        self._physical = QCheckBox("Physical Bloch field")
        if result.family == "periodic":
            controls.addWidget(self._physical)
            self._physical.toggled.connect(self._render)
        self._plane = QComboBox()
        self._slice = QSlider(Qt.Orientation.Horizontal)
        self._slice.setRange(0, 100)
        self._slice.setValue(50)
        self._position = QLabel()
        if self._current.dimension == 3:
            self._plane.addItems(["Volume", "xy", "xz", "yz"])
            for item in (self._plane, self._slice, self._position):
                controls.addWidget(item)
            self._plane.currentIndexChanged.connect(self._render)
            self._slice.valueChanged.connect(self._render)
        else:
            controls.addStretch()
        self._body = QVBoxLayout()
        layout.addLayout(self._body, 1)
        footer = QHBoxLayout()
        layout.addLayout(footer)
        self._info = QLabel()
        self._info.setWordWrap(True)
        self._info.setMinimumHeight(44)
        footer.addWidget(self._info, 1)
        self._colour_lock = QCheckBox("Lock colour scale")
        self._probe = QPushButton("Probe / line cut")
        self._details = QPushButton("Solve details")
        self._reset = QPushButton("Reset view")
        for item in (self._colour_lock, self._probe, self._details, self._reset):
            footer.addWidget(item)
        self._probe.clicked.connect(self._open_probe)
        self._details.clicked.connect(self._show_details)
        self._reset.clicked.connect(self._reset_view)
        self._colour_lock.toggled.connect(self._render)
        self._case.currentIndexChanged.connect(self._case_changed)
        self._component.currentIndexChanged.connect(self._component_changed)
        self._quantity.currentIndexChanged.connect(self._render)
        self._mode.valueChanged.connect(self._render)
        self._mesh.toggled.connect(self._render)
        self._material.toggled.connect(self._render)
        self._case_changed()

    @staticmethod
    def _choices(widget, choices, default):
        prior = widget.currentText()
        widget.blockSignals(True)
        widget.clear()
        widget.addItems(choices)
        widget.setCurrentText(prior if prior in choices else default)
        widget.blockSignals(False)

    def _case_changed(self):
        previous = self._current
        index = self._mode.value()
        if self._sweep:
            self._current = self._result[self._case.currentIndex()]
        self._mode.blockSignals(True)
        self._mode.setRange(0, len(self._current) - 1)
        self._mode.setValue(follow_mode(previous, self._current, index))
        self._mode.blockSignals(False)
        choices = components(self._current)
        if self._sweep:
            choices.append(self._chart)
        default = self._chart if self._chart == "Band diagram" else choices[0]
        self._choices(self._component, choices, default)
        self._component_changed()

    def _component_changed(self):
        component = self._component.currentText()
        chart = component == self._chart
        spatial = not chart and component != "RCS"
        self._case.setEnabled(not chart)
        self._mode.setEnabled(not chart)
        self._details.setEnabled(not chart)
        for control in (
            self._mesh,
            self._material,
            self._physical,
            self._probe,
            self._quantity,
            self._plane,
            self._colour_lock,
        ):
            control.setEnabled(spatial)
        quantities = list(QUANTITIES)
        if spatial and vector_component(self._current, component):
            quantities.remove("phase")
        if not spatial:
            quantities = [
                {"RCS": "m", "Dispersion": "neff", "Band diagram": "Frequency"}.get(component, "Sweep")
            ]
        self._choices(self._quantity, quantities, "magnitude")
        self._render()

    def _animate(self, active):
        if active:
            if self._result.family == "periodic":
                self._physical.setChecked(True)
            self._timer.start()
        else:
            self._timer.stop()

    def _rotate(self):
        if self._update_phase is not None:
            self._update_phase(self._phase.value())

    def _open_probe(self):
        from ._view_probe import Probe, inspect_samples

        self._play.setChecked(False)
        s = self._samples
        phase = self._phase.value()
        label = s.label + (f" at {phase}°" if self._phase.isEnabled() else "")
        inspect_samples(self._window, Probe(s.axes, s.coordinates, s.values(phase), label))

    def _show_details(self):
        from PySide6.QtWidgets import QDialog, QPlainTextEdit, QVBoxLayout

        dialog = QDialog(self._window)
        dialog.setWindowTitle("Solve details")
        dialog.resize(650, 430)
        text = QPlainTextEdit(details(self._current, self._mode.value()))
        text.setReadOnly(True)
        QVBoxLayout(dialog).addWidget(text)
        dialog.exec()
        dialog.deleteLater()

    def _reset_view(self):
        self._view = None
        self._render()

    def _display_chart(self, figure):
        from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg

        self._canvas = FigureCanvasQTAgg(figure)
        self._body.addWidget(self._canvas)
        if self._plotter is not None:
            self._plotter.interactor.hide()

    def _display_field(self, samples, position, limits):
        if len(samples.axes) == 1 and not samples.vector:
            from .plotting import plot_result

            figure = plot_result(
                self._current,
                mode=self._mode.value(),
                component=samples.component,
                quantity=samples.quantity,
                mesh=self._mesh.isChecked(),
                material=self._material.isChecked(),
            )
            ax = figure.axes[0]
            ax.set_ylim(limits)
            self._display_chart(figure)

            def update(angle):
                ax.lines[0].set_ydata(samples.values(angle))
                self._canvas.draw_idle()

            self._update_phase = update
            update(self._phase.value())
            return

        if self._plotter is None:
            from pyvistaqt import QtInteractor

            self._plotter = QtInteractor(self._window, auto_update=False)
            self._plotter.set_background("white")
            self._body.addWidget(self._plotter.interactor)
        plotter = self._plotter
        plotter.interactor.show()
        plotter.suppress_rendering = True
        try:
            camera = plotter.renderer.camera.copy() if self._view == samples.axes else None
            rotate = draw_scene(
                plotter,
                self._current,
                samples,
                mesh=self._mesh.isChecked(),
                material=self._material.isChecked(),
                phase=self._phase.value(),
                limits=limits,
                position=position,
            )
            if camera is not None:
                plotter.renderer.camera.DeepCopy(camera)
            else:
                reset_camera(plotter, samples.axes)
            self._view = samples.axes
        finally:
            plotter.suppress_rendering = False
        plotter.render()

        def update(angle):
            rotate(angle)
            plotter.render()
            plotter.interactor.update()

        self._update_phase = update

    def _render(self):
        if self._canvas is not None:
            self._body.removeWidget(self._canvas)
            self._canvas.deleteLater()
            self._canvas = None
        self._update_phase = None
        case, index = self._current, self._mode.value()
        component, quantity = self._component.currentText(), self._quantity.currentText()
        if quantity not in ("real", "imag"):
            self._play.setChecked(False)
        self._phase.setEnabled(quantity in ("real", "imag"))
        self._play.setEnabled(self._phase.isEnabled())
        self._position.clear()
        self._slice.setEnabled(False)
        if component in (self._chart, "RCS"):
            # A coarse grid may not resolve the near-to-far-field contour.
            # Remove the old field before reporting the failed chart.
            if self._plotter is not None:
                self._plotter.interactor.hide()
            try:
                if component == self._chart:
                    self._display_chart(self._result.plot())
                    self._info.setText(f"{len(self._result)} cases")
                else:
                    self._display_chart(case.plot(component="RCS"))
                    self._info.setText(summary(case, index))
            except FDFDError as exc:
                self._info.setText(str(exc))
            return
        self._info.setText(summary(case, index))
        samples = field_samples(case, index, component, quantity, physical=self._physical.isChecked())
        position = None
        if case.dimension == 3 and self._plane.currentText() != "Volume":
            plane = self._plane.currentText()
            cut = next(i for i, a in enumerate(case.grid.axes) if a not in plane)
            lo, hi = case.grid.bounds[cut]
            t = self._slice.value() / 100
            position = (1 - t) * lo + t * hi
            samples, position = cut_plane(case, samples, plane, position)
            self._slice.setEnabled(True)
            self._position.setText(f"{case.grid.axes[cut]} = {position:.5g} m")
        self._samples = samples
        if self._colour_lock.isChecked():
            key = (component, quantity)
            if key not in self._limits:
                self._limits[key] = samples.limits
            limits = self._limits[key]
        else:
            self._limits.clear()
            limits = samples.limits
        self._display_field(samples, position, limits)

    def show(self, *, block=True):
        """Open the window, returning immediately when block is false."""
        self._window.show()
        if block and os.environ.get("QT_QPA_PLATFORM") != "offscreen":
            self._app.exec()
        return self

    def close(self):
        """Release Qt and VTK resources."""
        self._window.close()


def show(result, *, block=True):
    """Open a solved case, sweep or HDF5 path."""
    if not isinstance(block, bool):
        raise ConfigurationError("block must be a boolean.")
    if isinstance(result, (str, os.PathLike)):
        result = load(result)
    return ResultViewer(result).show(block=block)
