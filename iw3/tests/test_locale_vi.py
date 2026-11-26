import ast
import re
import unittest
from os import path

from iw3.locales import LOCALES

ROOT = path.join(path.dirname(__file__), "..", "..")
GUI_FILES = [
    "iw3/gui.py",
    "iw3/desktop/gui.py",
    "iw3/desktop/gui_shared.py",
    "iw3/desktop/hotkey_hints.py",
    "iw3/player/gui.py",
]
NOT_TRANSLATED = {"", "Y", "torch.compile"}  # empty label, axis name, library name


def t_strings(relpath):
    """String literals passed to T() in a GUI module."""
    with open(path.join(ROOT, relpath), encoding="utf-8") as f:
        tree = ast.parse(f.read())
    out = set()
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "T"
            and node.args
            and isinstance(node.args[0], ast.Constant)
            and isinstance(node.args[0].value, str)
        ):
            out.add(node.args[0].value)
    return out


class VietnameseLocaleTest(unittest.TestCase):
    def setUp(self):
        self.vi = LOCALES.get("vi_VN")

    def test_registered_with_display_name(self):
        self.assertIsNotNone(self.vi)
        self.assertEqual(self.vi["_NAME"], "Tiếng Việt")

    def test_every_gui_string_is_translated(self):
        used = set().union(*(t_strings(f) for f in GUI_FILES)) - NOT_TRANSLATED
        missing = sorted(s for s in used if not self.vi.get(s))
        self.assertEqual(missing, [])

    def test_covers_every_key_of_the_chinese_locale(self):
        zh = LOCALES["zh_CN"]
        missing = sorted(k for k in zh if not k.startswith("_") and k not in self.vi)
        self.assertEqual(missing, [])

    def test_values_are_non_empty_strings(self):
        bad = sorted(k for k, v in self.vi.items() if not k.startswith("_") and not (isinstance(v, str) and v))
        self.assertEqual(bad, [])

    def test_format_placeholders_newlines_and_edge_spaces_preserved(self):
        for key, value in self.vi.items():
            if key.startswith("_"):
                continue
            with self.subTest(key=key):
                self.assertEqual(re.findall(r"\{[^}]*\}", key), re.findall(r"\{[^}]*\}", value))
                self.assertEqual(key.count("\n"), value.count("\n"))
                self.assertEqual(key.startswith(" "), value.startswith(" "))
                self.assertEqual(key.endswith(" "), value.endswith(" "))


if __name__ == "__main__":
    unittest.main()
