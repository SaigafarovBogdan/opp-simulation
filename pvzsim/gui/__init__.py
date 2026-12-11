"""Tkinter desktop workspace and reusable simulation views."""

from importlib import import_module

_EXPORTS = {
    "ConfigInspector": "inspector",
    "ExperimentsPanel": "experiments_ui",
    "FlightTableEditor": "inspector",
    "PVZApp": "app",
    "PVZMainWindow": "app",
    "PipelineView": "pipeline_view",
    "ReplayPanel": "replay_panel",
    "ReplayReducer": "pipeline_view",
    "ReplayState": "pipeline_view",
    "ValidationSubtab": "experiments_ui",
    "apply_event": "pipeline_view",
    "launch_app": "app",
}
__all__ = list(_EXPORTS)


def __getattr__(name: str):
    # Import the experiment tools and Tk widgets only when a caller needs them.
    if name not in _EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(f".{_EXPORTS[name]}", __name__), name)
    globals()[name] = value
    return value
