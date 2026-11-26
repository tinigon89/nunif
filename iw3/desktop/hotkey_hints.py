"""Text explaining the Local Viewer hotkeys, shown in the GUI Adjustment panel.

Built from the hotkey table (local_viewer.GLOBAL_HOTKEYS) and the parameter table
(params.ADJUSTABLE_PARAMS), so the hints follow any change of keys or steps.
`T` is the caller's translation function.
"""

from collections.abc import Callable

import wx

from .local_viewer import CLICK_THROUGH_TOGGLE_KEY, FPS_TOGGLE_KEY, GLOBAL_HOTKEYS
from .params import ADJUSTABLE_PARAMS

Translate = Callable[[str], str]

PARAM_ORDER = ("divergence", "convergence", "foreground_scale")  # as laid out in the Adjustment panel
NBSP = " "
SEPARATOR = NBSP + "· "  # a wrapped line ends with "·", never starts with it


def _item(text: str) -> str:
    # Keep one hint item on one line: wx.StaticText.Wrap() only breaks at plain spaces
    return text.replace(" ", NBSP)


def _gui_label(name: str, T: Translate) -> str:
    # The GUI's own labels, which already have translations
    if name == "divergence":
        return T("3D Strength")
    if name == "convergence":
        return T("Convergence Plane")
    return T("Foreground Scale")


def _modifier_prefix(name: str) -> str:
    for modifiers, _vk, param, _direction in GLOBAL_HOTKEYS.values():
        if param == name:
            if modifiers & wx.MOD_CONTROL:
                return "Ctrl+"
            if modifiers & wx.MOD_ALT:
                return "Alt+"
            return ""
    raise KeyError(name)


def _step(name: str) -> str:
    return f"±{ADJUSTABLE_PARAMS[name].step:g}"


def global_hint(T: Translate) -> str:
    parts = [_item(f"{_modifier_prefix(n)}[ ] {_gui_label(n, T)} {_step(n)}") for n in PARAM_ORDER]
    return T("Hotkeys (any window):") + " " + SEPARATOR.join(parts)


def viewer_hint(T: Translate) -> str:
    parts = [
        _item(f"{FPS_TOGGLE_KEY} " + T("show FPS")),
        _item(f"{CLICK_THROUGH_TOGGLE_KEY} " + T("click-through")),
        _item("F11 " + T("fullscreen")),
    ]
    return T("In the Local Viewer window:") + " " + SEPARATOR.join(parts)


def param_tooltip(name: str, T: Translate) -> str:
    prefix = _modifier_prefix(name)
    return T("Hotkey:") + f" {prefix}[ / {prefix}]  ({_step(name)})"


def fine_adjustment_tooltip(T: Translate, fine_step: float) -> str:
    return T("Use a fine step of {} for the arrow buttons").format(f"{fine_step:g}")


def align_tooltip(T: Translate) -> str:
    return T("Round the values to a multiple of the current step")
