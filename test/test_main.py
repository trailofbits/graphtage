import contextlib
import io
import os
import shutil
import tempfile
import unittest

from graphtage import version
from graphtage.__main__ import EXIT_DIFFERENCES_FOUND, EXIT_ERROR, EXIT_SUCCESS, main


class TestCommandLine(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.directory, True)

    def write(self, name, contents):
        path = os.path.join(self.directory, name)
        with open(path, 'w') as f:
            f.write(contents)
        return path

    def run_graphtage(self, *arguments):
        """Runs the command line interface, returning its exit status and everything it wrote to STDOUT."""
        out = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO()):
            status = main(['graphtage', '--no-status', *arguments])
        return status, out.getvalue()

    def test_to_mime_is_honored(self):
        """`--to-mime` used to be discarded in favor of `--from-mime`, so the second file's type was guessed."""
        from_path = self.write('one.json', '{"a": 1}\n')
        to_path = self.write('two_without_an_extension', 'a: 2\n')
        status, output = self.run_graphtage('--to-mime', 'application/x-yaml', from_path, to_path)
        self.assertEqual(EXIT_DIFFERENCES_FOUND, status)
        self.assertIn('2', output)

    def test_from_mime_is_honored(self):
        from_path = self.write('one_without_an_extension', 'a: 1\n')
        to_path = self.write('two.json', '{"a": 2}\n')
        status, output = self.run_graphtage('--from-mime', 'application/x-yaml', from_path, to_path)
        self.assertEqual(EXIT_DIFFERENCES_FOUND, status)
        self.assertIn('2', output)

    def test_identical_files(self):
        from_path = self.write('one.json', '{"a": 1}\n')
        to_path = self.write('two.json', '{"a": 1}\n')
        status, _ = self.run_graphtage(from_path, to_path)
        self.assertEqual(EXIT_SUCCESS, status)

    def test_undetectable_type_is_an_error(self):
        """A failure to produce a diff is reported separately from having found differences."""
        from_path = self.write('one', '{"a": 1}\n')
        to_path = self.write('two', '{"a": 2}\n')
        status, _ = self.run_graphtage(from_path, to_path)
        self.assertEqual(EXIT_ERROR, status)

    def test_parse_failure_is_an_error(self):
        from_path = self.write('one.json', '{"a": 1}\n')
        to_path = self.write('two.json', '{this is not json\n')
        status, _ = self.run_graphtage(from_path, to_path)
        self.assertEqual(EXIT_ERROR, status)

    def test_json5_parse_failure_is_an_error(self):
        """A malformed JSON5 file used to raise TypeError from the error message's own format string."""
        from_path = self.write('one.json5', '{a: 1}\n')
        to_path = self.write('two.json5', '{a: 1,\n')
        status, _ = self.run_graphtage(from_path, to_path)
        self.assertEqual(EXIT_ERROR, status)

    def test_dumpversion_prints_a_bare_version_string(self):
        """`-dumpversion` joined over the version string, so it printed `0 . 3 . 1` instead of `0.3.1`."""
        out = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO()), \
                self.assertRaises(SystemExit) as exited:
            main(['graphtage', '-dumpversion'])
        self.assertEqual(EXIT_SUCCESS, exited.exception.code)
        self.assertEqual(version.VERSION_STRING, out.getvalue().strip())

    def assert_differs(self, from_contents, to_contents, extension='json'):
        from_path = self.write(f'one.{extension}', from_contents)
        to_path = self.write(f'two.{extension}', to_contents)
        status, output = self.run_graphtage('-j', from_path, to_path)
        self.assertEqual(EXIT_DIFFERENCES_FOUND, status, output)
        self.assertTrue(any(marker in output for marker in ('->', '++', '~~')), output)

    def assert_identical(self, from_contents, to_contents, extension='json'):
        from_path = self.write(f'one.{extension}', from_contents)
        to_path = self.write(f'two.{extension}', to_contents)
        status, output = self.run_graphtage('-j', from_path, to_path)
        self.assertEqual(EXIT_SUCCESS, status, output)

    def test_type_only_changes_are_differences(self):
        """A string and a number, or a boolean and a number, used to match for free when their text agreed."""
        pairs = [
            ('"1"', '1'), ('true', '1'), ('false', '0'), ('"true"', 'true'), ('"null"', 'null'),
        ]
        for a, b in pairs:
            for from_value, to_value in ((a, b), (b, a)):
                for template in ('{"k": %s}', '[%s]', '[1, %s, 2]', '{"a": [{"k": %s}]}', '[[%s]]'):
                    with self.subTest(from_value=from_value, to_value=to_value, template=template):
                        self.assert_differs(template % from_value, template % to_value)

    def test_type_only_changes_are_differences_in_yaml(self):
        for from_value, to_value in (('true', '1'), ('false', '0'), ('"1"', '1')):
            for template in ('k: %s\n', '- %s\n', 'k:\n  - %s\n'):
                with self.subTest(from_value=from_value, to_value=to_value, template=template):
                    self.assert_differs(template % from_value, template % to_value, 'yaml')
                    self.assert_differs(template % to_value, template % from_value, 'yaml')

    def test_inserting_or_removing_an_empty_item_is_a_difference(self):
        """An item of size zero, such as `""` or `null`, used to be inserted or removed at no cost."""
        pairs = [
            ('[]', '[""]'), ('[]', '[null]'), ('["a"]', '["a", ""]'), ('["a"]', '["a", null]'),
            ('[1, 2]', '[1, "", 2]'), ('{"a": []}', '{"a": [""]}'), ('[[]]', '[[null]]'),
        ]
        for a, b in pairs:
            for from_contents, to_contents in ((a, b), (b, a)):
                with self.subTest(from_contents=from_contents, to_contents=to_contents):
                    self.assert_differs(from_contents, to_contents)

    def test_equal_values_are_still_identical(self):
        for contents in ('{"k": 1}', '[1, "1", true, false, 0, null, ""]', '{"a": [{"k": "1"}, [""]]}', '[]'):
            with self.subTest(contents=contents):
                self.assert_identical(contents, contents)
        for from_contents, to_contents in (('{"k": 1}', '{"k": 1.0}'), ('[1]', '[1.0]'), ('[[0, "x"]]', '[[0.0, "x"]]')):
            with self.subTest(from_contents=from_contents, to_contents=to_contents):
                self.assert_identical(from_contents, to_contents)
                self.assert_identical(to_contents, from_contents)
