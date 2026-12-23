import json
import subprocess
import sys
import tempfile
from io import StringIO
from os.path import join
from unittest import TestCase

from colorama import Back, Fore, Style

from graphtage import Insert, Remove, Replace, StringEdit, StringNode
from graphtage.__main__ import EXIT_BROKEN_PIPE
from graphtage.json import JSONFormatter, build_tree
from graphtage.printer import STRIKETHROUGH, UNDER_PLUS, Printer

FROM_JSON = '{"a": 1, "b": [1, 2, 3]}'
TO_JSON = '{"a": 2, "b": [1, 2, 4]}'

ANSI_ESCAPE = b"\x1b["

LARGE_KEY_COUNT = 4000
"""Enough keys that the diff overflows the pipe buffer, so Graphtage is still writing when the reader gives up."""


def run_graphtage(*args: str) -> bytes:
    """Runs the command line with its output redirected to a pipe, and returns what was written to stdout."""
    with tempfile.TemporaryDirectory() as tmpdir:
        from_path = join(tmpdir, "from.json")
        to_path = join(tmpdir, "to.json")
        for path, contents in ((from_path, FROM_JSON), (to_path, TO_JSON)):
            with open(path, "w") as f:
                f.write(contents)
        command: list[str] = [sys.executable, "-m", "graphtage", "--no-status"]
        command.extend(args)
        command.extend((from_path, to_path))
        result = subprocess.run(command, capture_output=True)
    if result.returncode not in (0, 1):
        raise AssertionError(f"`graphtage` exited with status {result.returncode}: {result.stderr.decode('utf-8')}")
    return result.stdout


def write_large_inputs(tmpdir: str) -> tuple[str, str]:
    """Writes two JSON objects whose diff is several times larger than the pipe buffer, and returns their paths."""
    from_object = {f"key_{i:05d}": f"value_{i:05d}{'_padding' * 4}" for i in range(LARGE_KEY_COUNT)}
    to_object = dict(from_object)
    to_object["key_00007"] = "changed"
    from_path = join(tmpdir, "from.json")
    to_path = join(tmpdir, "to.json")
    for path, contents in ((from_path, from_object), (to_path, to_object)):
        with open(path, "w") as f:
            json.dump(contents, f)
    return from_path, to_path


def run_graphtage_into_a_closed_pipe(*args: str) -> tuple[int, bytes]:
    """Runs the command line, closes its standard output partway through, and returns the exit status and stderr."""
    with tempfile.TemporaryDirectory() as tmpdir:
        from_path, to_path = write_large_inputs(tmpdir)
        command: list[str] = [sys.executable, "-m", "graphtage", "--no-status"]
        command.extend(args)
        command.extend((from_path, to_path))
        process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        with process:
            process.stdout.read(64)
            process.stdout.close()
            stderr = process.stderr.read()
    return process.returncode, stderr


class TestPrinter(TestCase):
    def test_diff_foreground_on_changed_numbers(self):
        default = run_graphtage("--color").decode()
        white = run_graphtage("--color", "--diff-foreground", "white").decode()
        for background, text in ((Back.RED, "1" + STRIKETHROUGH), (Back.GREEN, "2" + UNDER_PLUS)):
            self.assertIn(Fore.BLACK + background + text, default)
            self.assertIn(Fore.WHITE + background + Style.BRIGHT + text, white)

    def test_insert_and_remove_keep_contrast_inside_nested_values(self):
        node = build_tree({"key": "line\n"})
        for edit, background, mark in ((Insert, Back.GREEN, UNDER_PLUS), (Remove, Back.RED, STRIKETHROUGH)):
            with self.subTest(edit=edit):
                stream = StringIO()
                printer = Printer(stream, ansi_color=True)
                JSONFormatter.DEFAULT_INSTANCE.print(printer, edit(node, build_tree([])))
                output = stream.getvalue()
                self.assertIn(Fore.BLACK + background + "{" + mark, output)
                self.assertNotIn(Fore.BLUE, output)
                self.assertNotIn(Fore.YELLOW, output)
                self.assertNotIn(Style.BRIGHT, output)

    def test_replace_respects_printer_foreground(self):
        stream = StringIO()
        printer = Printer(stream, ansi_color=True, diff_foreground="white")
        JSONFormatter.DEFAULT_INSTANCE.print(printer, Replace(build_tree(1), build_tree(2)))
        output = stream.getvalue()
        self.assertIn(Fore.WHITE + Back.RED + Style.BRIGHT + "1", output)
        self.assertIn(Fore.CYAN + " -> ", output)
        self.assertIn(Fore.WHITE + Back.GREEN + Style.BRIGHT + "2", output)

    def test_inline_and_trailing_changes_respect_white_foreground(self):
        edit = StringEdit(StringNode("aXcD"), StringNode("aYcE"))
        stream = StringIO()
        printer = Printer(stream, ansi_color=True, diff_foreground="white")
        JSONFormatter.DEFAULT_INSTANCE.print(printer, edit)
        output = stream.getvalue()
        for removed, inserted in (("X", "Y"), ("D", "E")):
            self.assertIn(Fore.WHITE + Back.RED + Style.BRIGHT + removed + STRIKETHROUGH, output)
            self.assertIn(Fore.WHITE + Back.GREEN + Style.BRIGHT + inserted + UNDER_PLUS, output)
        self.assertIn(Back.RESET + Fore.GREEN + "c", output)

    def test_highlight_restores_inherited_color_and_brightness(self):
        stream = StringIO()
        printer = Printer(stream, ansi_color=True)
        with printer.bright(), printer.diff_highlight(Back.GREEN):
            printer.write("added")
        self.assertIn(Style.NORMAL + "added" + Style.BRIGHT, stream.getvalue())

        stream = StringIO()
        printer = Printer(stream, ansi_color=True, diff_foreground="white")
        with printer.color(Fore.WHITE):
            with printer.diff_highlight(Back.RED):
                printer.write("removed")
            printer.write("unchanged")
        self.assertIn("removed" + Style.NORMAL + Back.RESET + "unchanged", stream.getvalue())

    def test_diff_foreground_does_not_enable_color(self):
        self.assertEqual(run_graphtage("--no-color"), run_graphtage("--diff-foreground", "white"))
        stream = StringIO()
        printer = Printer(stream, ansi_color=False, diff_foreground="white")
        edit = StringEdit(StringNode("aX"), StringNode("aY"))
        JSONFormatter.DEFAULT_INSTANCE.print(printer, edit)
        self.assertEqual('"a~~X~~++Y++"', stream.getvalue())

    def test_import_does_not_wrap_stdout(self):
        """Importing the library must not replace :attr:`sys.stdout` with colorama's wrapper."""
        code = (
            "import sys\n"
            "before = type(sys.stdout).__name__\n"
            "import graphtage\n"
            "with open(sys.argv[1], 'w') as f:\n"
            "    f.write(f'{before} {type(sys.stdout).__name__}')\n"
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            out_path = join(tmpdir, "stdout_types.txt")
            subprocess.run([sys.executable, "-c", code, out_path], capture_output=True, check=True)
            with open(out_path) as f:
                before, after = f.read().split()
        self.assertEqual(before, after, "`import graphtage` replaced sys.stdout")

    def test_forced_color_is_not_stripped_when_redirected(self):
        """``--color`` must emit ANSI escapes even though stdout is a pipe rather than a terminal."""
        self.assertIn(ANSI_ESCAPE, run_graphtage("--color"))

    def test_redirected_output_is_uncolored_by_default(self):
        """Without ``--color``, a redirected diff must stay free of ANSI escapes."""
        self.assertNotIn(ANSI_ESCAPE, run_graphtage())

    def test_html_output_is_colored_when_forced(self):
        """``--html --color`` must emit HTML colors rather than ANSI escapes."""
        output = run_graphtage("--html", "--color")
        self.assertIn(b"color: white;", output)
        self.assertIn(b"background-color: red;", output)
        self.assertIn(b"background-color: green;", output)
        self.assertNotIn(ANSI_ESCAPE, output)

    def test_closing_the_pipe_early_is_quiet(self):
        """Piping a diff into a reader that stops early must not print ``BrokenPipeError`` tracebacks.

        The HTML printer is checked alongside the plain one because it writes markup outside of the diff:
        :class:`graphtage.printer.HTMLPrinter` emits the document header while it is constructed and the closing
        tags while it is closed, so a dead pipe breaks it both before and after the diff is printed.
        """
        for args in ((), ("--html",)):
            with self.subTest(args=args):
                status, stderr = run_graphtage_into_a_closed_pipe(*args)
                self.assertNotIn(b"Traceback", stderr)
                self.assertNotIn(b"BrokenPipeError", stderr)
                self.assertEqual(EXIT_BROKEN_PIPE, status)
