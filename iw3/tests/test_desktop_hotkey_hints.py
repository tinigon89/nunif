import unittest

from iw3.desktop.hotkey_hints import (
    SEPARATOR,
    align_tooltip,
    fine_adjustment_tooltip,
    global_hint,
    param_tooltip,
    viewer_hint,
)

NBSP = " "


def T(s):  # identity translation
    return s


def plain(text):
    return text.replace(NBSP, " ")


class HotkeyHintTest(unittest.TestCase):
    def test_global_hint_lists_every_adjustable_parameter_with_its_keys_and_step(self):
        text = plain(global_hint(T))
        self.assertTrue(text.startswith("Hotkeys (any window): "))
        self.assertIn("[ ] 3D Strength ±0.1", text)
        self.assertIn("Alt+[ ] Convergence Plane ±0.1", text)
        self.assertIn("Ctrl+[ ] Foreground Scale ±0.5", text)
        # same order as the Adjustment panel
        self.assertLess(text.index("3D Strength"), text.index("Convergence Plane"))
        self.assertLess(text.index("Convergence Plane"), text.index("Foreground Scale"))

    def test_viewer_hint_lists_focus_only_keys(self):
        text = plain(viewer_hint(T))
        self.assertTrue(text.startswith("In the Local Viewer window: "))
        self.assertIn("F show FPS", text)
        self.assertIn("C click-through", text)
        self.assertIn("F11 fullscreen", text)

    def test_param_tooltips(self):
        self.assertEqual(param_tooltip("divergence", T), "Hotkey: [ / ]  (±0.1)")
        self.assertEqual(param_tooltip("convergence", T), "Hotkey: Alt+[ / Alt+]  (±0.1)")
        self.assertEqual(param_tooltip("foreground_scale", T), "Hotkey: Ctrl+[ / Ctrl+]  (±0.5)")

    def test_button_tooltips_mention_steps(self):
        self.assertIn("0.005", fine_adjustment_tooltip(T, fine_step=0.005))
        self.assertTrue(align_tooltip(T))

    def test_translation_function_is_applied(self):
        def upper(s):
            return s.upper()

        self.assertTrue(plain(global_hint(upper)).startswith("HOTKEYS (ANY WINDOW): "))
        self.assertIn("3D STRENGTH", plain(global_hint(upper)))

    def test_lines_wrap_only_between_items(self):
        # wx.StaticText.Wrap() breaks at plain spaces; items keep theirs as no-break spaces
        for text in (global_hint(T), viewer_hint(T)):
            header, _, body = text.partition(": ")
            for item in body.split(SEPARATOR):
                self.assertNotIn(" ", item, item)
                self.assertIn(NBSP, item)

    def test_separator_cannot_start_a_wrapped_line(self):
        self.assertFalse(SEPARATOR.startswith(" "))
        self.assertEqual(plain(SEPARATOR), " · ")


if __name__ == "__main__":
    unittest.main()
