"""Layout plot (the boundary, the initial layout, each turbine's path and the result) and a GIF
of a run.

Figures are drawn off-screen (no pyplot), so plotting is safe from any thread. Jupyter shows
the returned figure; save= writes it to a file.
"""

import io

import numpy as np

from .constraints import xy_boundary_outline


def boundary_outlines(constraints):
    """The boundary as a list of closed (n, 2) outlines."""
    outlines = []
    if "circle_boundary" in constraints:
        circle = constraints["circle_boundary"]
        angle = np.linspace(0, 2 * np.pi, 121)
        outlines.append(np.column_stack([circle["center"][0] + circle["radius"] * np.cos(angle),
                                         circle["center"][1] + circle["radius"] * np.sin(angle)]))
    if "xy_boundary" in constraints:
        for vertices in [xy_boundary_outline(constraints["xy_boundary"]), *constraints["xy_boundary"]["exclusion_zones"]]:
            outlines.append(np.vstack([vertices, vertices[:1]]))
    if "multi_wf_boundary" in constraints and constraints["multi_wf_boundary"]["type"] != "circle":
        for area in constraints["multi_wf_boundary"]["geometry"]:
            area = np.asarray(area, dtype=float)
            outlines.append(np.vstack([area, area[:1]]))
    return outlines


def draw_boundary(ax, constraints):
    for outline in boundary_outlines(constraints):
        ax.plot(outline[:, 0], outline[:, 1], color="black", linewidth=1)
    ax.set_aspect("equal")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")


def new_figure():
    """A figure with its own Agg canvas, so drawing never touches pyplot or a GUI backend."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    figure = Figure(figsize=(6, 6))
    FigureCanvasAgg(figure)
    # Without pyplot, Jupyter would show only the figure's name; with this it shows the image.
    figure._repr_png_ = lambda: png_bytes(figure)
    return figure, figure.add_subplot()


def png_bytes(figure):
    buffer = io.BytesIO()
    figure.savefig(buffer, format="png", dpi=96, bbox_inches="tight")
    return buffer.getvalue()


def draw_layout(ax, config, state=None, label="current"):
    """The boundary and the initial layout of a canonical config, and another layout when given."""
    draw_boundary(ax, config["constraints"])
    design = config["design_variables"]
    ax.plot(design["x"]["initial"], design["y"]["initial"], "o", markerfacecolor="none", color="gray",
            label="initial")
    if state is not None:
        ax.plot(state["x"], state["y"], "o", color="tab:blue", label=label)
    ax.legend(loc="best")


def plot_layout(project, ax=None, save=None):
    figure, ax = new_figure() if ax is None else (ax.figure, ax)
    history = project.result.history if project.result else None
    if history and len(history) > 1:
        x_path = np.array([row["state"]["x"] for row in history])
        y_path = np.array([row["state"]["y"] for row in history])
        ax.plot(x_path, y_path, color="tab:blue", alpha=0.3, linewidth=0.8)
    # After a stop the problem may hold another layout than the result (DOE restores its best).
    layout = project.result.state if project.result else {"x": project.problem["x"], "y": project.problem["y"]}
    draw_layout(ax, project.config, layout, "result" if project.result else "current")
    if project.result is not None:
        ax.set_title(f"{project.direction} objective: {project.result.value:.6g}")
    if save is not None:
        figure.savefig(save, dpi=120, bbox_inches="tight")
    return figure


def animate_layout(project, save, frames=60, milliseconds=100):
    """Write a GIF with the layout after each evaluation, thinned to at most `frames` frames."""
    from matplotlib.animation import FuncAnimation, PillowWriter

    history = project.result.history if project.result else None
    if not history:
        raise ValueError("animate() shows an optimize() run; run project.optimize() first.")
    step = max(1, -(-len(history) // frames))  # ceiling division
    shown = list(range(0, len(history), step))
    if shown[-1] != len(history) - 1:
        shown.append(len(history) - 1)  # always end on the final layout
    rows = [history[index] for index in shown]
    figure, ax = new_figure()
    draw_boundary(ax, project.config["constraints"])
    x = np.concatenate([row["state"]["x"] for row in rows])
    y = np.concatenate([row["state"]["y"] for row in rows])
    ax.update_datalim(np.column_stack([x, y]))
    ax.autoscale_view()
    dots, = ax.plot([], [], "o", color="tab:blue")

    def show(frame):
        row = rows[frame]
        dots.set_data(row["state"]["x"], row["state"]["y"])
        ax.set_title(f"evaluation {shown[frame] + 1} of {len(history)}: {row['value']:.6g}")
        return (dots,)

    animation = FuncAnimation(figure, show, frames=len(rows), interval=milliseconds)
    animation.save(save, writer=PillowWriter(fps=1000 / milliseconds))
    return save
