import contextlib
import csv
import io
import os
import plistlib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from graphtage.__main__ import EXIT_DIFFERENCES_FOUND, EXIT_ERROR, EXIT_SUCCESS, main
from graphtage.json import JSONFormatter


class TestDirectoryDiff(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.live = Path(tmp.name, 'LIVE-123')
        self.merged = Path(tmp.name, 'MERGED-456')
        self.live.mkdir()
        self.merged.mkdir()

    def compare(self, *options, paths=None):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            status = main(['graphtage', '--no-status', *options, *map(str, paths or (self.live, self.merged))])
        return status, out.getvalue(), err.getvalue()

    def test_kubectl_yaml(self):
        # kubectl names files after resources and can create an empty file for an absent object.
        config = 'v1.ConfigMap.default.example'
        service = 'v1.Service.default.web'
        (self.live / config).write_text('kind: ConfigMap\ndata: {port: 80}\n')
        (self.merged / config).write_text('kind: ConfigMap\ndata: {port: 443}\n')
        (self.live / service).write_text('')
        (self.merged / service).write_text('kind: Service\n')
        status, out, err = self.compare('--from-yaml', '--to-yaml')
        self.assertEqual(EXIT_DIFFERENCES_FOUND, status)
        self.assertEqual('', err)
        self.assertIn(config, out)
        self.assertIn('443', out)
        self.assertIn(service, out)
        self.assertIn('kind: Service', out)

    def test_empty_and_semantically_equal_directories(self):
        self.assertEqual((EXIT_SUCCESS, '', ''), self.compare())
        (self.live / 'data.json').write_text('{"a": 1, "b": 2}')
        (self.merged / 'data.json').write_text('{"b":2,"a":1}')
        for option in ([], ['--only-edits'], ['--edit-digest']):
            with self.subTest(option=option):
                self.assertEqual((EXIT_SUCCESS, '', ''), self.compare(*option))

    def test_recursive_pairing_and_format_detection(self):
        for root in (self.live, self.merged):
            (root / 'nested').mkdir()
            (root / 'data.json').write_text('{"unchanged": 1}')
        (self.live / 'nested' / 'data.json').write_text('{"value": 1}')
        (self.merged / 'nested' / 'data.json').write_text('{"value": 2}')
        (self.live / 'a.yaml').write_text('items: [1, 2]')
        (self.merged / 'a.yaml').write_text('items: [2, 1]')
        status, out, err = self.compare()
        self.assertEqual(EXIT_DIFFERENCES_FOUND, status)
        self.assertEqual('', err)
        self.assertLess(out.index('a.yaml'), out.index(os.path.join('nested', 'data.json')))
        self.assertNotIn('unchanged', out)
        self.assertIn('"value"', out)
        for option in (['--only-edits'], ['--edit-digest']):
            status, out, err = self.compare('--ignore-list-order', *option)
            self.assertEqual(EXIT_DIFFERENCES_FOUND, status)
            self.assertNotIn('a.yaml', out)
            self.assertEqual(1, out.count('data.json'))

    def test_one_sided_files_need_no_parser(self):
        (self.live / 'old').write_text('deleted')
        (self.merged / 'new').write_text('added')
        self.assertEqual((EXIT_DIFFERENCES_FOUND, 'Added: new\nDeleted: old\n', ''), self.compare())

    def test_json_indentation_is_independent_of_preceding_format(self):
        left, right = self.live / 'z.json', self.merged / 'z.json'
        left.write_text('{"nested": {"port": 80}}')
        right.write_text('{"nested": {"port": 443}}')
        status, standalone, _ = self.compare(paths=(left, right))
        self.assertEqual(EXIT_DIFFERENCES_FOUND, status)
        for root, value in ((self.live, 1), (self.merged, 2)):
            (root / 'a.yaml').write_text(f'value: {value}')
            (root / 'b.json').write_text((root / 'z.json').read_text())
            (root / 'c.plist').write_bytes(plistlib.dumps({'value': value}))
        status, out, err = self.compare()
        self.assertEqual(EXIT_DIFFERENCES_FOUND, status)
        self.assertEqual('', err)
        self.assertIn(f'Changed: b.json\n{standalone}', out)
        self.assertIn(f'Changed: z.json\n{standalone}', out)

    def test_parser_exceptions_identify_the_failing_input(self):
        cases = (
            ('data.plist', plistlib.dumps({'value': 1}), b'invalid plist'),
            ('data.xml', b'<root/>', b'<?xml version="1.0" encoding="unknown-encoding"?><root/>'),
            ('data.csv', b'one,two', b'x' * (csv.field_size_limit() + 1)),
        )
        for name, valid, invalid in cases:
            with self.subTest(name=name), tempfile.TemporaryDirectory() as live, tempfile.TemporaryDirectory() as merged:
                Path(live, name).write_bytes(valid)
                bad = Path(merged, name)
                bad.write_bytes(invalid)
                status, _, err = self.compare(paths=(live, merged))
                self.assertEqual(EXIT_ERROR, status)
                self.assertIn(str(bad), err)
                self.assertNotIn('Traceback', err)

    def test_formatter_error_overrides_earlier_difference(self):
        (self.live / 'a').touch()
        (self.live / 'b.json').write_text('1')
        (self.merged / 'b.json').write_text('2')
        with patch.object(JSONFormatter, 'print', side_effect=ValueError('cannot render edit')):
            status, out, err = self.compare()
        self.assertEqual(EXIT_ERROR, status)
        self.assertIn('Deleted: a', out)
        self.assertIn('b.json', err)
        self.assertIn('cannot render edit', err)

    def test_error_takes_precedence_over_difference(self):
        (self.live / 'a').touch()
        for root in (self.live, self.merged):
            (root / 'nested').mkdir()
        (self.live / 'nested' / 'bad.json').write_text('{}')
        bad = self.merged / 'nested' / 'bad.json'
        bad.write_text('{')
        status, out, err = self.compare()
        self.assertEqual(EXIT_ERROR, status)
        self.assertIn('Deleted: a', out)
        self.assertIn(str(bad), err)

    def test_invalid_encoding(self):
        (self.live / 'data.json').write_bytes(b'\xff')
        (self.merged / 'data.json').write_text('{}')
        status, _, err = self.compare()
        self.assertEqual(EXIT_ERROR, status)
        self.assertIn('data.json', err)

    def test_html_uses_one_document_and_escapes_paths(self):
        (self.live / 'a&b').touch()
        (self.merged / 'c&d').touch()
        status, out, err = self.compare('--html')
        self.assertEqual(EXIT_DIFFERENCES_FOUND, status)
        self.assertEqual('', err)
        self.assertEqual(1, out.count('<html>'))
        self.assertIn('Deleted: a&amp;b', out)
        self.assertIn('Added: c&amp;d', out)
        self.assertTrue(out.rstrip().endswith('</html>'))

    def test_unknown_paired_type(self):
        for root in (self.live, self.merged):
            (root / 'unknown').touch()
        status, _, err = self.compare()
        self.assertEqual(EXIT_ERROR, status)
        self.assertIn('unknown', err)

    def test_mixed_inputs(self):
        file = self.live / 'file.yaml'
        file.touch()
        for paths in [(file, self.merged), (self.live, file), (self.live, '-')]:
            with self.subTest(paths=paths):
                status, _, err = self.compare('--from-yaml', '--to-yaml', paths=paths)
                self.assertEqual(EXIT_ERROR, status)
                self.assertIn('directories', err)

    def test_traversal_error(self):
        with patch('os.scandir', side_effect=PermissionError('cannot read directory')):
            status, _, err = self.compare()
        self.assertEqual(EXIT_ERROR, status)
        self.assertIn('cannot read directory', err)

    def test_skips_symlinks(self):
        (self.live / 'cycle').symlink_to(self.live, target_is_directory=True)
        (self.live / 'link').symlink_to(self.merged / 'missing')
        self.assertEqual((EXIT_SUCCESS, '', ''), self.compare())
