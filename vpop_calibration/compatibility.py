from contextlib import contextmanager

from vpop_calibration.config import smoke_test

try:
    from IPython.display import display
except ImportError:
    display = None

try:
    from tqdm.notebook import tqdm
except ImportError:

    class tqdm:  # type: ignore
        def __init__(self, iterable=None, *args, **kwargs):
            self.iterable = iterable

        def __iter__(self):
            return iter(self.iterable) if self.iterable is not None else iter([])

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def update(self, n=1):
            pass


@contextmanager
def optional_dependency(feature: str):
    """Re-raise a missing optional package with an installation hint."""
    try:
        yield
    except ModuleNotFoundError as e:
        if e.name is not None and e.name.startswith("vpop_calibration"):
            raise
        raise ModuleNotFoundError(
            f"{feature} requires the optional dependency '{e.name}'. "
            "Install it with `pip install vpop-calibration[full]`.",
            name=e.name,
        ) from e


class LiveFigure:
    """Show a figure, then redraw it in place as its data changes.

    In a notebook, IPython replaces the displayed output. Without IPython,
    matplotlib redraws the figure in its own window.
    """

    def __init__(self, fig):
        self.fig = fig
        self.handle = None
        if smoke_test:
            return
        if display is not None:
            self.handle = display(fig, display_id=True)
        if self.handle is None:
            fig.show()

    def refresh(self):
        if smoke_test:
            return
        if self.handle is not None:
            self.handle.update(self.fig)
        else:
            self.fig.canvas.draw_idle()
            self.fig.canvas.flush_events()
