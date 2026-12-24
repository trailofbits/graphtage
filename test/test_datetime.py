import configparser
import datetime
import json
import plistlib
from io import StringIO
from unittest import TestCase

import toml
import yaml

import graphtage
from graphtage.printer import Printer
from graphtage.utils import Tempfile

DATE = datetime.date(2026, 1, 2)
DATETIME = datetime.datetime(2026, 1, 2, 3, 4, 5)
TIME = datetime.time(3, 4, 5)


class TestDateTime(TestCase):
    """YAML, TOML, and plist parsers return :mod:`datetime` objects, which used to be rejected as unsupported."""

    @staticmethod
    def build(filetype: str, contents: bytes) -> graphtage.TreeNode:
        with Tempfile(contents) as path:
            return graphtage.FILETYPES_BY_TYPENAME[filetype].build_tree(path)

    @staticmethod
    def render(filetype: str, node: graphtage.TreeNode) -> str:
        stream = StringIO()
        formatter = graphtage.FILETYPES_BY_TYPENAME[filetype].get_default_formatter()
        formatter.print(Printer(out_stream=stream, ansi_color=False), node)
        return stream.getvalue()

    def test_yaml_round_trip(self):
        # An unquoted date like this one is at the top of most AWS CloudFormation templates
        tree = self.build('yaml', b'AWSTemplateFormatVersion: 2010-09-09\nat: 2026-01-02 03:04:05\n')
        self.assertEqual(
            {'AWSTemplateFormatVersion': datetime.date(2010, 9, 9), 'at': DATETIME},
            yaml.safe_load(self.render('yaml', tree))
        )

    def test_toml_round_trip(self):
        contents = 'date = 2026-01-02\nat = 2026-01-02T03:04:05Z\ntime = 03:04:05\n'
        tree = self.build('toml', contents.encode('utf-8'))
        self.assertEqual(toml.loads(contents), toml.loads(self.render('toml', tree)))

    def test_plist_round_trip(self):
        tree = self.build('plist', plistlib.dumps({'at': DATETIME}))
        self.assertEqual({'at': DATETIME}, plistlib.loads(self.render('plist', tree).encode('utf-8')))

    def test_date_as_a_key(self):
        tree = self.build('yaml', b'2026-01-02: release\n')
        self.assertEqual({DATE: 'release'}, yaml.safe_load(self.render('yaml', tree)))

    def test_changed_date_is_marked(self):
        diff = self.build('toml', b'released = 2026-01-02\n').diff(self.build('toml', b'released = 2026-01-03\n'))
        self.assertIn('released = 2026-01-02 -> 2026-01-03', self.render('toml', diff))

    def test_formats_without_a_date_type(self):
        tree = graphtage.json.build_tree({'date': DATE, 'at': DATETIME, 'time': TIME})
        self.assertEqual(
            {'date': '2026-01-02', 'at': '2026-01-02T03:04:05', 'time': '03:04:05'},
            json.loads(self.render('json', tree))
        )
        self.assertEqual({'date': DATE, 'at': DATETIME, 'time': '03:04:05'}, yaml.safe_load(self.render('yaml', tree)))

    def test_same_time_as_a_json_string(self):
        for contents in ('at = 2026-01-02\n', 'at = 2026-01-02T03:04:05\n', 'at = 03:04:05\n'):
            tree = self.build('toml', contents.encode('utf-8'))
            for text, is_changed in ((contents[5:-1], False), (contents[5:-2] + '9', True)):
                with self.subTest(contents=contents, text=text):
                    other = graphtage.json.build_tree({'at': text})
                    self.assertEqual(is_changed, ' -> ' in self.render('json', tree.diff(other)))
                    self.assertEqual(is_changed, ' -> ' in self.render('json', other.diff(tree)))

    def test_ini_and_xml_print_iso_8601_without_quotes(self):
        tree = graphtage.json.build_tree({'s': {'date': DATE, 'at': DATETIME}})
        parser = configparser.ConfigParser()
        parser.read_string(self.render('ini', tree))
        self.assertEqual({'date': '2026-01-02', 'at': '2026-01-02T03:04:05'}, dict(parser['s']))
        self.assertIn('at=2026-01-02T03:04:05', self.render('xml', tree))

    def test_plist_converts_dates_to_utc_datetimes(self):
        zone = datetime.timezone(datetime.timedelta(hours=8))
        for obj, expected in (
                (DATE, '<date>2026-01-02T00:00:00Z</date>'),
                (DATETIME.replace(tzinfo=zone), '<date>2026-01-01T19:04:05Z</date>'),
                (TIME, '<string>03:04:05</string>')
        ):
            with self.subTest(obj=obj):
                self.assertEqual(expected, self.render('plist', graphtage.DateTimeNode(obj)))

    def test_every_formatter_prints_dates(self):
        for name in graphtage.FILETYPES_BY_TYPENAME:
            with self.subTest(filetype=name):
                self.assertIn('2026-01-02', self.render(name, graphtage.json.build_tree({'date': DATE})))
