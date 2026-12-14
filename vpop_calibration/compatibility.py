from contextlib import contextmanager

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
