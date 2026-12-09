"""Tkinter desktop GUI for scenario configuration, replay, and experiments."""

from pvzsim.gui.app import PVZApp, PVZMainWindow, ValidatorPanel, launch_app
from pvzsim.gui.experiments_ui import ExperimentsPanel, ValidationSubtab
from pvzsim.gui.inspector import ConfigInspector, FlightTableEditor
from pvzsim.gui.pipeline_view import PipelineView, ReplayReducer, ReplayState, apply_event
from pvzsim.gui.replay_panel import ReplayPanel

__all__ = [
    "ConfigInspector",
    "ExperimentsPanel",
    "FlightTableEditor",
    "PVZApp",
    "PVZMainWindow",
    "PipelineView",
    "ReplayPanel",
    "ReplayReducer",
    "ReplayState",
    "ValidationSubtab",
    "ValidatorPanel",
    "apply_event",
    "launch_app",
]
