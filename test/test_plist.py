import plistlib
from io import StringIO
from unittest import TestCase

import toml

import graphtage
from graphtage.printer import Printer
from graphtage.utils import Tempfile


class TestPLISTInOtherFormats(TestCase):
    """A plist printed in any other format used to lose its edits, or to raise a :exc:`ValueError` for YAML."""

    @staticmethod
    def build(obj) -> graphtage.TreeNode:
        with Tempfile(plistlib.dumps(obj)) as path:
            return graphtage.FILETYPES_BY_TYPENAME['plist'].build_tree(path)

    @staticmethod
    def render(filetype: str, node: graphtage.TreeNode) -> str:
        stream = StringIO()
        formatter = graphtage.FILETYPES_BY_TYPENAME[filetype].get_default_formatter()
        formatter.print(Printer(out_stream=stream, ansi_color=False), node)
        return stream.getvalue()

    def test_edits_are_marked_in_every_format(self):
        diff = self.build({'Name': 'App', 'Build': 41}).diff(self.build({'Name': 'App', 'Build': 57}))
        for name in graphtage.FILETYPES_BY_TYPENAME:
            with self.subTest(filetype=name):
                rendered = self.render(name, diff)
                self.assertIn('41', rendered)
                self.assertIn(' -> ', rendered)
                self.assertIn('57', rendered)

    def test_unedited_plist_prints_like_its_root(self):
        obj = {'Name': 'App', 'Sizes': [1, 2], 'Nested': {'Key': 'value'}}
        for name in graphtage.FILETYPES_BY_TYPENAME:
            if name == 'plist':
                continue
            with self.subTest(filetype=name):
                self.assertEqual(self.render(name, graphtage.json.build_tree(obj)), self.render(name, self.build(obj)))

    def test_toml_writes_tables(self):
        obj = {'Name': 'App', 'Nested': {'Key': 'value'}}
        self.assertEqual(obj, toml.loads(self.render('toml', self.build(obj))))
