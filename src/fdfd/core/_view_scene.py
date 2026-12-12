"""PyVista rendering for Yee samples. Keep data in physical Cartesian coordinates."""

from dataclasses import replace

import numpy as np

from ._view_model import material_labels, regions


def _grid(axes, coordinates, offset=0.0):
    import pyvista as pv

    xyz = [coordinates[axes.index(a)] if a in axes else np.array([offset]) for a in "xyz"]
    return pv.RectilinearGrid(*xyz)


def _overlays(plotter, case, samples, position, mesh, material):
    from matplotlib import colormaps
    from matplotlib.colors import to_hex

    axes = samples.axes
    edges, ids = regions(case, axes, position)
    span = max(np.ptp(e) for e in edges)
    grid = _grid(axes, edges, span * 1e-5)
    if mesh:
        plotter.add_mesh(grid, style="wireframe", opacity=0.26, color="black", lighting=False, name="mesh")
    if material and ids is not None:
        labels = material_labels(case)
        legend = []
        for i in np.unique(ids):
            color = "#808080" if i == 0 else to_hex(colormaps["tab10"]((i - 1) % 10))
            legend.append([labels[i].replace("εr", "eps_r"), color])
            if i == 0:
                continue
            cells = grid.extract_cells(np.flatnonzero(ids.ravel(order="F") == i))
            plotter.add_mesh(cells, color=color, opacity=0.28, lighting=False, name=f"region_{i}")
        plotter.add_legend(
            legend,
            face="rectangle",
            loc="upper left",
            bcolor="white",
            size=(0.33, min(0.6, len(legend) * 0.055 + 0.02)),
        )
    plotter.add_axes()
    dimensions = {f"show_{a}{part}": a in axes for a in "xyz" for part in ("axis", "labels")}
    plotter.show_bounds(
        bounds=grid.bounds,
        xtitle="x (m)",
        ytitle="y (m)",
        ztitle="z (m)",
        font_size=10,
        bold=False,
        ticks="outside",
        fmt="%.3g",
        **dimensions,
    )


def _vectors(plotter, samples, phase, limits, options):
    """Sample along every axis and update the glyph input in place during playback."""
    import pyvista as pv
    from vtkmodules.vtkFiltersCore import vtkGlyph3D

    axes = samples.axes
    stride = max(1, int(np.ceil((np.prod(samples.phasors.shape[:-1]) / 2500) ** (1 / len(axes)))))
    coordinates = [c[::stride] for c in samples.coordinates]
    field = replace(samples, phasors=samples.phasors[(slice(None, None, stride),) * len(axes)])
    points = _grid(axes, coordinates).points
    cloud = pv.PolyData(points)
    cloud["arrows"] = np.zeros((len(points), 3))
    cloud[field.label] = np.zeros(len(points))
    cloud.set_active_vectors("arrows")
    cloud.set_active_scalars(field.label)
    glyphs = vtkGlyph3D()
    glyphs.SetInputData(cloud)
    glyphs.SetSourceData(pv.Arrow(tip_resolution=8, shaft_resolution=8))
    glyphs.SetVectorModeToUseVector()
    glyphs.SetScaleModeToScaleByVector()
    glyphs.SetColorModeToColorByScalar()
    span = max(np.ptp(c) for c in samples.coordinates)
    glyphs.SetScaleFactor(0.066 * span / limits[1])

    def rotate(angle):
        vectors = field.vectors(angle).reshape(-1, 3, order="F")
        cloud["arrows"][:] = vectors
        cloud[field.label][:] = field.values(angle).ravel(order="F")
        cloud.Modified()

    rotate(phase)
    actor = plotter.add_mesh(glyphs, **options)

    def update(angle):
        rotate(angle)
        actor.mapper.update()

    return update


def _scalar(plotter, case, samples, phase, options):
    """Draw the exact samples as cells on a plane or points in a volume."""
    import pyvista as pv

    if len(samples.axes) == 3:
        field = pv.PolyData(_grid(samples.axes, samples.coordinates).points)
        options.update(point_size=5, render_points_as_spheres=True)
        data = field.point_data
    else:
        edges = []
        for axis, coords in zip(samples.axes, samples.coordinates, strict=True):
            i = case.grid.axes.index(axis)
            lo, hi = case.grid.bounds[i]
            # Periodic nodes carry no duplicate end sample.
            edges.append(
                np.r_[lo, (coords[1:] + coords[:-1]) / 2, min(hi, coords[-1] + case.grid.spacing[i] / 2)]
            )
        field = _grid(samples.axes, edges)
        data = field.cell_data
    data[samples.label] = samples.values(phase).ravel(order="F").copy()
    plotter.add_mesh(field, lighting=False, **options)

    def update(angle):
        data[samples.label][:] = samples.values(angle).ravel(order="F")

    return update


def draw_scene(plotter, case, samples, *, mesh, material, phase, limits, position=None):
    """Render one layer and return a phase update callback."""
    plotter.clear()
    options = dict(
        name="field",
        scalars=samples.label,
        cmap=samples.palette,
        clim=limits,
        scalar_bar_args=dict(
            vertical=True,
            position_x=0.85,
            position_y=0.2,
            width=0.10,
            height=0.58,
            fmt="%.3g",
            title_font_size=14,
            label_font_size=12,
        ),
    )
    if samples.vector:
        update = _vectors(plotter, samples, phase, limits, options)
    else:
        update = _scalar(plotter, case, samples, phase, options)
    _overlays(plotter, case, samples, position, mesh, material)
    return update


def reset_camera(plotter, axes):
    if len(axes) == 3:
        plotter.disable_parallel_projection()
        plotter.view_isometric()
    else:
        plotter.enable_parallel_projection()
        if axes == ("x", "z"):
            plotter.view_vector((0, 1, 0), viewup=(1, 0, 0))
        elif axes == ("y", "z"):
            plotter.view_yz()
        else:
            plotter.view_xy()
    plotter.reset_camera()
    plotter.camera.zoom(0.89 if len(axes) == 3 else 1.02)
