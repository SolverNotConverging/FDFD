"""Static field plots and sweep charts shared by every solver."""

import numpy as np

from ._view_model import components, cut_plane, field_samples, material_labels, regions, summary
from .errors import ConfigurationError


def plot_dispersion(frequencies, neff, *, show=True, connect=True):
    """Plot Re(neff) and Im(neff), with a trace per mode on each panel.

    Frequencies are in hertz. ``neff`` has shape (frequencies, modes), with
    each column giving a mode's values through the supplied sweep. Set
    ``connect=False`` for unconnected samples when mode ordering can change.
    Return the Matplotlib figure; ``show=False`` supports saving without a window.
    """
    return _draw(frequencies, neff, show, connect)


def _draw(frequencies, neff, show, connect, labels=None, unresolved=(), periods=None):
    from matplotlib import pyplot as plt

    from .constants import C0

    frequencies = np.asarray(frequencies, dtype=float)
    values = np.ma.asarray(neff, dtype=complex)
    if values.ndim == 1:
        values = values[:, None]
    if (
        frequencies.ndim != 1
        or not len(frequencies)
        or not np.isfinite(frequencies).all()
        or np.any(frequencies <= 0)
        or values.ndim != 2
        or values.shape[0] != len(frequencies)
        or not (values.shape[1] or unresolved)
        or not np.isfinite(values.compressed()).all()
    ):
        raise ConfigurationError(
            "Use positive frequencies in Hz and finite neff with shape (frequencies, modes)."
        )
    if not isinstance(show, bool):
        raise ConfigurationError("show must be a boolean.")
    if not isinstance(connect, bool):
        raise ConfigurationError("connect must be a boolean.")
    order = np.argsort(frequencies, kind="stable")
    phase_scale = None if periods is None else 2 * np.pi * frequencies[order] * periods[order] / C0
    if show:
        figure, axes = plt.subplots(2, 1, sharex=True, figsize=(8, 7))
    else:
        from matplotlib.figure import Figure

        figure = Figure(figsize=(8, 7))
        axes = figure.subplots(2, 1, sharex=True)
    for index in range(values.shape[1]):
        label = f"Mode {index}" if labels is None else f"Branch {labels[index]}"
        if connect:
            x, y = frequencies[order] / 1e9, values[order, index].real
            if phase_scale is not None:
                # Break a first-zone wrap without losing either endpoint.
                phase = y.filled(np.nan) * phase_scale
                wraps = np.flatnonzero(abs(np.diff(phase)) > np.pi) + 1
                if wraps.size:
                    x = np.insert(x, wraps, np.nan)
                    y = np.insert(y.filled(np.nan), wraps, np.nan)
            (line,) = axes[0].plot(x, y, "o-", label=label)
            axes[1].plot(
                frequencies[order] / 1e9, values[order, index].imag, "o-", color=line.get_color(), label=label
            )
        else:
            points = axes[0].scatter(frequencies[order] / 1e9, values[order, index].real, s=24, label=label)
            axes[1].scatter(
                frequencies[order] / 1e9,
                values[order, index].imag,
                s=24,
                color=points.get_facecolor()[0],
                label=label,
            )
    if unresolved:
        indices, samples = zip(*unresolved, strict=True)
        for axis, component in zip(axes, (np.real, np.imag), strict=True):
            axis.scatter(
                frequencies[list(indices)] / 1e9,
                component(samples),
                marker="x",
                color="0.35",
                label="Unresolved",
            )
    axes[0].set(ylabel="Re(neff)", title="Mode dispersion")
    axes[1].set(xlabel="Frequency (GHz)", ylabel="Im(neff)")
    for axis in axes:
        axis.grid(alpha=0.25)
        axis.legend()
    figure.tight_layout()
    if show:
        plt.show()
    return figure


def _columns(sweep, rows):
    """Align traces by resolved branch ID. A missing ID breaks the line."""
    tracked = any(case.tracking for case in sweep)
    if tracked:
        ids = sorted({m["mode_id"] for case in sweep for m in case.tracking if m["mode_id"] is not None})
        columns = {key: i for i, key in enumerate(ids)}
    else:
        ids = None
    n = len(ids) if tracked else max(map(len, rows))
    values = np.ma.masked_all((len(sweep), n), dtype=complex)
    unresolved = []
    for i, (case, row) in enumerate(zip(sweep, rows, strict=True)):
        row = row[: len(case)]  # Remove NaN padding in sweeps with varying mode counts.
        if not tracked:
            values[i, : len(row)] = row
            continue
        for mode, y in zip(case, row, strict=True):
            if mode.mode_id is None:
                unresolved.append((i, y))
            else:
                values[i, columns[mode.mode_id]] = y
    return values, ids, unresolved


def _figure(show):
    if show:
        from matplotlib import pyplot as plt

        return plt.figure(figsize=(8, 6), layout="constrained")
    from matplotlib.figure import Figure

    return Figure(figsize=(8, 6), layout="constrained")


def _bands(sweep, connect, show):
    values, labels, unresolved = _columns(sweep, sweep.frequencies)
    figure = _figure(show)
    axis = figure.subplots()
    join = (sweep.lossless_bands or labels is not None) if connect is None else connect
    for j, trace in enumerate(values.real.T):
        label = None if labels is None else f"Branch {labels[j]}"
        axis.plot(trace, marker=".", linestyle="-" if join else "none", label=label)
    if unresolved:
        indices, samples = zip(*unresolved, strict=True)
        axis.scatter(indices, np.real(samples), marker="x", color=".35", label="Unresolved")
    if sweep.lossless_bands:
        for gap in sweep.sampled_gaps():
            axis.axhspan(
                gap.lower_frequency,
                gap.upper_frequency,
                color="seagreen",
                alpha=0.14,
                label=f"Sampled gap {gap.lower_band}–{gap.lower_band + 1} ({gap.relative_width:.1%})",
            )
    ticks = np.unique(np.linspace(0, len(sweep) - 1, min(5, len(sweep)), dtype=int))
    axes = ", ".join(f"k{a}" for a in sweep[0].periodic_axes)
    if axes:
        points = sweep.kpoints
        axis.set_xticks(ticks, ["(" + ", ".join(f"{k:.3g}" for k in points[i]) + ")" for i in ticks])
    axis.set(
        xlabel=f"Reduced wavevector ({axes}) in sweep order" if axes else "Sample index",
        ylabel="Real eigenfrequency (Hz)",
        title="Photonic bands" if sweep.lossless_bands else "Sampled resonances",
    )
    if axis.get_legend_handles_labels()[0]:
        axis.legend(fontsize="small")
    axis.grid(alpha=0.25)
    return figure


def _scattering(cases, show):
    figure = _figure(show)
    if all("RCS" in components(c) for c in cases):
        axis = figure.subplots(subplot_kw={"projection": "polar"})
        angles = np.linspace(0, 2 * np.pi, 361)
        for case in cases:
            axis.plot(angles, case.rcs(angles), label=f"{case.frequency / 1e9:.5g} GHz")
        axis.set_title("Bistatic scattering width (m)")
        axis.legend(loc="upper left", bbox_to_anchor=(1, 1))
    else:
        axis = figure.subplots()
        axis.plot([case.frequency / 1e9 for case in cases], [case.info.residuals[0] for case in cases], "o-")
        axis.set(xlabel="Frequency (GHz)", ylabel="Relative residual")
    return figure


def plot_sweep(sweep, *, show=False, connect=None):
    """Plot dispersion, a band diagram or scattering widths for a sweep."""
    if not isinstance(show, bool) or (connect is not None and not isinstance(connect, bool)):
        raise ConfigurationError("show and connect must be booleans.")
    if sweep.family == "scattering":
        figure = _scattering(sweep, show)
    elif sweep.family == "eigenfrequency":
        figure = _bands(sweep, connect, show)
    else:
        values, labels, unresolved = _columns(sweep, sweep.neff)
        periods = None
        if sweep.family == "periodic":
            periods = np.array(
                [
                    np.ptp(c.grid.bounds[-1]) if c.solve_info.get("brillouin_zone") == "first" else np.nan
                    for c in sweep
                ]
            )
        return _draw(
            sweep.frequencies,
            values,
            show,
            labels is not None if connect is None else connect,
            labels,
            unresolved,
            periods,
        )
    if show:
        from matplotlib import pyplot as plt

        plt.show()
    return figure


def _overlay(case, ax, axes, position, mesh, material):
    from matplotlib import colormaps
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch

    edges, ids = regions(case, axes, position)
    if axes == ("x", "z"):
        edges = edges[::-1]
        if ids is not None:
            ids = ids.T
    if mesh:
        ax.vlines(edges[0], 0, 1, transform=ax.get_xaxis_transform(), lw=0.4, alpha=0.3, color="black")
        if len(edges) > 1:
            ax.hlines(edges[1], 0, 1, transform=ax.get_yaxis_transform(), lw=0.4, alpha=0.3, color="black")
    if material and ids is not None:
        labels = material_labels(case)
        colors = ["#aaaaaa", *(colormaps["tab10"](i % 10) for i in range(len(labels) - 1))]
        options = dict(cmap=ListedColormap(colors), vmin=-0.5, vmax=len(labels) - 0.5, alpha=0.22)
        if len(edges) == 1:
            # The transform is in axes fractions. Keep the field's physical y scale.
            limits = ax.get_ylim()
            ax.pcolormesh(edges[0], [0, 1], ids[None, :], transform=ax.get_xaxis_transform(), **options)
            ax.set_ylim(limits)
        else:
            ax.pcolormesh(*edges, ids.T, **options)
        ax.legend(
            handles=[Patch(color=colors[i], label=labels[i], alpha=0.65) for i in np.unique(ids)],
            fontsize="small",
            loc="upper left",
        )
    ax.set_xlim(edges[0][[0, -1]])
    if len(edges) > 1:
        ax.set_ylim(edges[1][[0, -1]])


def plot_result(
    result, *, mode=0, component=None, quantity="real", plane=None, position=None, mesh=False, material=False
):
    """Return a detached figure. A 3D field defaults to the central xy slice."""
    if component == "RCS" and "RCS" in components(result):
        return _scattering((result,), False)
    mode = 0 if mode is None else mode
    samples = field_samples(result, mode, component, quantity)
    title = summary(result, mode)
    if len(samples.axes) == 3 or position is not None or plane is not None:
        samples, position = cut_plane(result, samples, "xy" if plane is None else plane, position)
        cut = next(a for a in result.grid.axes if a not in samples.axes)
        title += f"   ·   {cut} = {position:.5g} m"
    axes, coords, values = samples.axes, samples.coordinates, samples.values()
    figure = _figure(False)
    ax = figure.subplots()
    ax.set_title(title, fontsize=10)
    if len(axes) == 1:
        ax.plot(coords[0], values)
        ax.set(xlabel=axes[0] + " (m)", ylabel=samples.label)
    else:
        if axes == ("x", "z"):
            axes, coords, values = axes[::-1], coords[::-1], values.T
        low, high = samples.limits
        field = ax.pcolormesh(*coords, values.T, shading="auto", cmap=samples.palette, vmin=low, vmax=high)
        figure.colorbar(field, ax=ax, label=samples.label, shrink=0.82)
        ax.set(xlabel=axes[0] + " (m)", ylabel=axes[1] + " (m)", aspect="equal")
        if samples.vector:
            vectors = samples.vectors()
            a, b = ("xyz".index(axis) for axis in axes)
            step = max(1, int(np.ceil((values.size / 600) ** 0.5)))
            u, v = vectors[..., a], vectors[..., b]
            if axes == samples.axes:
                u, v = u.T, v.T
            if np.any(u) or np.any(v):
                ax.quiver(
                    coords[0][::step],
                    coords[1][::step],
                    u[::step, ::step],
                    v[::step, ::step],
                    color="white",
                    pivot="mid",
                )
    _overlay(result, ax, samples.axes, position, mesh, material)
    return figure
