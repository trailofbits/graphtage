import argparse
import csv
import html
import logging
import mimetypes
import os
import sys
from collections.abc import Iterator

from colorama.ansi import Fore

from . import expressions, graphtage, version
from . import printer as printermodule
from .constraints import MatchIf, MatchUnless
from .printer import HTMLPrinter, Printer, enable_ansi_support
from .utils import Tempfile

log = logging.getLogger('graphtage')

EXIT_SUCCESS = 0
"""The exit status used when the two inputs are semantically identical."""

EXIT_DIFFERENCES_FOUND = 1
"""The exit status used when the two inputs differ."""

EXIT_ERROR = 2
"""The exit status used when Graphtage could not compute a diff."""

EXIT_BROKEN_PIPE = 141
"""The exit status used when the process reading Graphtage's output closed the pipe.

This is ``128 + SIGPIPE``, the status a shell reports for a process that a broken pipe terminated. Python ignores
``SIGPIPE`` and raises :exc:`BrokenPipeError` instead, so Graphtage reports the status itself.
"""


def silence_broken_pipe() -> None:
    """Redirects standard output to the null device after the reader closed the pipe.

    CPython flushes :data:`sys.stdout` while the interpreter shuts down, and that flush raises a second
    :exc:`BrokenPipeError` that is printed as ``Exception ignored`` however the first one was handled. Pointing the
    underlying file descriptor at :data:`os.devnull` lets the final flush, and any write that still happens while
    Graphtage cleans up, succeed silently.
    """
    try:
        stdout_fd = sys.stdout.fileno()
    except (OSError, ValueError):
        return
    devnull = os.open(os.devnull, os.O_WRONLY)
    try:
        os.dup2(devnull, stdout_fd)
    finally:
        os.close(devnull)


class PathOrStdin:
    def __init__(self, path):
        self._path = path
        if self._path == '-':
            self._tempfile = Tempfile(sys.stdin.buffer.read())
        else:
            self._tempfile = None

    def __enter__(self):
        if self._tempfile is None:
            return self._path
        else:
            return self._tempfile.__enter__()

    def __exit__(self, *args, **kwargs):
        if self._tempfile is not None:
            return self._tempfile.__exit__(*args, **kwargs)


def register_mimetypes():
    """Registers the MIME types of the file formats that Graphtage supports.

    :func:`mimetypes.guess_type` does not know about several of the formats that Graphtage parses, and the types it
    does know about vary between platforms. This adds the missing types without overriding any that the platform
    already provides.
    """
    mimetypes.init()
    if '.yml' not in mimetypes.types_map and '.yaml' not in mimetypes.types_map:
        mimetypes.add_type('application/x-yaml', '.yml')
        mimetypes.suffix_map['.yaml'] = '.yml'
    elif '.yml' not in mimetypes.types_map:
        mimetypes.suffix_map['.yml'] = '.yaml'
    elif '.yaml' not in mimetypes.types_map:
        mimetypes.suffix_map['.yaml'] = '.yml'
    if '.json5' not in mimetypes.types_map:
        mimetypes.add_type('application/json5', '.json5')
    if '.toml' not in mimetypes.types_map:
        mimetypes.add_type('application/toml', '.toml')
    if '.ini' not in mimetypes.types_map:
        mimetypes.add_type('text/ini', '.ini')
    if '.plist' not in mimetypes.types_map:
        mimetypes.add_type('application/x-plist', '.plist')
    if '.pkl' not in mimetypes.types_map and '.pickle' not in mimetypes.types_map:
        mimetypes.add_type('application/x-python-pickle', '.pkl')
        mimetypes.suffix_map['.pickle'] = '.pkl'


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description='A diff utility for tree-like files such as JSON, JSON5, XML, HTML, YAML, TOML, INI, CSV, plist, '
                    'and Python pickle.'
    )
    parser.add_argument('FROM_PATH', type=str, nargs='?', default='-',
                        help='the source file or directory to diff recursively; pass \'-\' to read from STDIN')
    parser.add_argument('TO_PATH', type=str, nargs='?', default='-',
                        help='the file or directory to diff against; pass \'-\' to read from STDIN')
    file_type_group = parser.add_argument_group(title='input file types')
    file1_type_group = file_type_group.add_mutually_exclusive_group()
    file1_type_group.add_argument(
        '--from-mime',
        type=str,
        default=None,
        help='explicitly specify the MIME type of the first file',
        choices=graphtage.FILETYPES_BY_MIME.keys()
    )
    file2_type_group = file_type_group.add_mutually_exclusive_group()
    file2_type_group.add_argument(
        '--to-mime',
        type=str,
        default=None,
        help='explicitly specify the MIME type of the second file',
        choices=graphtage.FILETYPES_BY_MIME.keys()
    )
    for typename, filetype in sorted(graphtage.FILETYPES_BY_TYPENAME.items()):
        mime = filetype.default_mimetype
        file1_type_group.add_argument(
            f'--from-{typename}',
            dest='from_mime',
            action='store_const',
            const=mime,
            default=None,
            help=f'equivalent to `--from-mime {mime}`'
        )
        file2_type_group.add_argument(
            f'--to-{typename}',
            dest='to_mime',
            action='store_const',
            const=mime,
            default=None,
            help=f'equivalent to `--to-mime {mime}`'
        )
    parser.add_argument('--match-if', '-m', type=str, default=None,
                        help='only attempt to match two nodes if the provided expression is satisfied. `from` and '
                             '`to` are bound to the plain Python values of the two nodes. For example, `--match-if '
                             '"from[\'foo\'] == to[\'bar\']"` will mean that only a dictionary which has a "foo" key '
                             'that has the same value as the other dictionary\'s "bar" key will be attempted to be '
                             'paired. A pair for which the expression raises an error, such as the strings and '
                             'numbers beneath a dictionary, is left unconstrained')
    parser.add_argument('--match-unless', '-u', type=str, default=None,
                        help='similar to `--match-if`, but only attempt a match if the provided expression evaluates '
                             'to `False`')
    edit_output = parser.add_mutually_exclusive_group()
    edit_output.add_argument('--only-edits', '-e', action='store_true',
                             help='only print the edits rather than a full diff')
    edit_output.add_argument('--edit-digest', '-d', action='store_true',
                             help='similar to `--only-edits`, but prints a more concise context for edits')
    formatting = parser.add_argument_group(title='output formatting')
    formatting.add_argument('--format', '-f', choices=graphtage.FILETYPES_BY_TYPENAME.keys(), default=None,
                            help='output format for the diff (default is to use the format of FROM_PATH)')
    color_group = formatting.add_mutually_exclusive_group()
    color_group.add_argument(
        '--color', '-c',
        action='store_true',
        default=None,
        help='force ANSI color output; this is turned on by default only if run from a TTY'
    )
    color_group.add_argument(
        '--no-color',
        action='store_true',
        default=None,
        help='do not use ANSI color in the output'
    )
    formatting.add_argument('--join-lists', '-jl', action='store_true',
                            help='do not print a newline after each list entry')
    formatting.add_argument('--join-dict-items', '-jd', action='store_true',
                            help='do not print a newline after each key/value pair in a dictionary')
    formatting.add_argument('--condensed', '-j', action='store_true', help='equivalent to `-jl -jd`')
    formatting.add_argument('--html', action='store_true', help='output the diff in HTML')
    key_match_strategy = parser.add_mutually_exclusive_group()
    key_match_strategy.add_argument("--dict-strategy", "-ds", choices=("auto", "match", "none"),
                                    help="sets the strategy for matching dictionary key/value pairs: `auto` (the "
                                         "default) will automatically match two key/value pairs if they share the "
                                         "same key, but consider key edits for all non-identical keys; `match` will "
                                         "attempt to consider all possible key edits (the most computationally "
                                         "expensive); and `none` will not consider any edits on dictionary keys (the "
                                         "least computationally expensive)")
    key_match_strategy.add_argument(
        '--no-key-edits',
        '-k',
        action='store_true',
        help='only match dictionary entries if they share the same key, drastically reducing computation; this is '
             'equivalent to `--dict-strategy none`'
    )
    list_edit_group = parser.add_mutually_exclusive_group()
    list_edit_group.add_argument(
        '--no-list-edits',
        '-l',
        action='store_true',
        help='do not consider removal and insertion when comparing lists'
    )
    list_edit_group.add_argument(
        '--no-list-edits-when-same-length',
        '-ll',
        action='store_true',
        help='do not consider removal and insertion when comparing lists that are the same length'
    )
    list_edit_group.add_argument(
        '--ignore-list-order',
        action='store_true',
        help='match the elements of a list as an unordered collection, so reordering a list is not an edit; '
             'duplicate elements still count, and matching two lists that differ can be much slower than the '
             'default'
    )
    parser.add_argument(
        '--no-status',
        action='store_true',
        help='do not display progress bars and status messages'
    )
    log_section = parser.add_argument_group(title='logging')
    log_group = log_section.add_mutually_exclusive_group()
    log_group.add_argument('--log-level', type=str, default='INFO', choices=[
        logging.getLevelName(x)
        for x in range(1, 101)
        if not logging.getLevelName(x).startswith('Level')
    ], help='sets the log level for Graphtage (default=INFO)')
    log_group.add_argument('--debug', action='store_true', help='equivalent to `--log-level=DEBUG`')
    log_group.add_argument('--quiet', action='store_true', help='equivalent to `--log-level=CRITICAL --no-status`')
    parser.add_argument('--version', '-v', action='store_true', help='print Graphtage\'s version information to STDERR')
    parser.add_argument('-dumpversion', action='store_true',
                        help='print Graphtage\'s raw version information to STDOUT and exit')

    if argv is None:
        argv = sys.argv

    args = parser.parse_args(argv[1:])

    if args.debug:
        numeric_log_level = logging.DEBUG
    elif args.quiet:
        numeric_log_level = logging.CRITICAL
    else:
        numeric_log_level = getattr(logging, args.log_level.upper(), None)
        if not isinstance(numeric_log_level, int):
            sys.stderr.write(f'Invalid log level: {args.log_level}')
            sys.exit(EXIT_ERROR)

    if args.dumpversion:
        print(version.VERSION_STRING)
        sys.exit(0)

    if args.version:
        sys.stderr.write(f"Graphtage version {version.VERSION_STRING}\n")
        if args.FROM_PATH == '-' and args.TO_PATH == '-':
            sys.exit(0)

    if args.no_color:
        ansi_color = False
    elif args.color:
        ansi_color = True
    else:
        ansi_color = None

    enable_ansi_support(force_color=bool(args.color))

    if args.html:
        from_file = html.escape(os.path.basename(os.path.normpath(args.FROM_PATH)))
        to_file = html.escape(os.path.basename(os.path.normpath(args.TO_PATH)))

        def printer_type(*pos_args, **kwargs):
            return HTMLPrinter(*pos_args, title=f"Graphtage Diff of {from_file} and {to_file}", **kwargs)
    else:
        printer_type = Printer

    try:
        printer = printer_type(
            sys.stdout,
            ansi_color=ansi_color,
            quiet=args.no_status or args.quiet,
            options={
                'join_lists': args.condensed or args.join_lists,
                'join_dict_items': args.condensed or args.join_dict_items
            }
        )
    except BrokenPipeError:
        silence_broken_pipe()
        return EXIT_BROKEN_PIPE
    printermodule.set_default_printer(printer)

    logging.basicConfig(level=numeric_log_level, stream=Printer(
        sys.stderr,
        quiet=args.no_status or args.quiet,
    ))

    register_mimetypes()

    args.match_if = expressions.parse(args.match_if) if args.match_if else None
    args.match_unless = expressions.parse(args.match_unless) if args.match_unless else None

    if args.dict_strategy == "none":
        allow_key_edits = False
        auto_match_keys = False
    elif args.dict_strategy == "auto":
        allow_key_edits = True
        auto_match_keys = True
    elif args.dict_strategy == "match":
        allow_key_edits = True
        auto_match_keys = False
    else:
        allow_key_edits = not args.no_key_edits
        auto_match_keys = allow_key_edits

    options = graphtage.BuildOptions(
        allow_key_edits=allow_key_edits,
        auto_match_keys=auto_match_keys,
        allow_list_edits=not args.no_list_edits,
        allow_list_edits_when_same_length=not args.no_list_edits_when_same_length,
        printer=printer,
        ignore_list_order=args.ignore_list_order
    )

    broken_pipe = False
    try:
        with printer:
            from_dir = args.FROM_PATH != '-' and os.path.isdir(args.FROM_PATH)
            to_dir = args.TO_PATH != '-' and os.path.isdir(args.TO_PATH)
            if from_dir != to_dir:
                sys.stderr.write("Error: expected two files or two directories\n")
                status = EXIT_ERROR
            elif from_dir:
                status = _diff_directories(args, options)
            else:
                with PathOrStdin(args.FROM_PATH) as from_path, PathOrStdin(args.TO_PATH) as to_path:
                    status = _diff_files(from_path, to_path, args, options)
    except KeyboardInterrupt:
        return -2  # SIGINT
    except BrokenPipeError:
        silence_broken_pipe()
        broken_pipe = True
    except OSError as e:
        sys.stderr.write(f"Error: {e}\n")
        status = EXIT_ERROR
    finally:
        try:
            printer.close()
        except BrokenPipeError:
            silence_broken_pipe()
            broken_pipe = True
    if broken_pipe:
        return EXIT_BROKEN_PIPE
    return status


def _directory_files(root: str, relative: str = '') -> Iterator[str]:
    """Yield regular files relative to root, skipping symlinks and propagating traversal errors."""
    with os.scandir(os.path.join(root, relative)) as entries:
        for entry in entries:
            path = os.path.join(relative, entry.name)
            if entry.is_dir(follow_symlinks=False):
                yield from _directory_files(root, path)
            elif entry.is_file(follow_symlinks=False):
                yield path


def _print_path(printer: Printer, change: str, path: str) -> None:
    if not path.isprintable():
        path = repr(path)
    if isinstance(printer, HTMLPrinter):
        path = html.escape(path)
    printer.write(f"{change}: {path}")
    printer.newline()


def _diff_directories(args: argparse.Namespace, options: graphtage.BuildOptions) -> int:
    from_files = set(_directory_files(args.FROM_PATH))
    to_files = set(_directory_files(args.TO_PATH))
    printer = options.printer
    status = EXIT_SUCCESS
    for path in sorted(from_files | to_files):
        if path not in from_files:
            _print_path(printer, 'Added', path)
        elif path not in to_files:
            _print_path(printer, 'Deleted', path)
        else:
            from_path = os.path.join(args.FROM_PATH, path)
            to_path = os.path.join(args.TO_PATH, path)
            # Formatters can change indentation. Keep one output stream (and one HTML document)
            # without carrying those changes into the next pair.
            indents, indent_str = printer.indents, printer.indent_str
            try:
                result = _diff_files(from_path, to_path, args, options, path)
            except ValueError as e:
                sys.stderr.write(f"Error comparing {path}: {e}\n")
                return EXIT_ERROR
            finally:
                printer.indents, printer.indent_str = indents, indent_str
            if result == EXIT_ERROR:
                return EXIT_ERROR
            if result == EXIT_SUCCESS:
                continue
        status = EXIT_DIFFERENCES_FOUND
    return status


def _diff_files(from_path: str, to_path: str, args: argparse.Namespace, options: graphtage.BuildOptions,
                relative_path: str | None = None) -> int:
    """Compare a file pair. Within a directory, label changes and omit unchanged files."""
    printer = options.printer
    try:
        from_format = graphtage.get_filetype(from_path, args.from_mime)
        to_format = graphtage.get_filetype(to_path, args.to_mime)
    except ValueError as e:
        sys.stderr.write(f"Error: {e}\n\n")
        return EXIT_ERROR
    with printer.tqdm(desc=f"Loading {from_path}", total=2, leave=False) as t:
        trees = []
        for path, filetype in ((from_path, from_format), (to_path, to_format)):
            t.desc = f"Loading {path}"
            try:
                tree = filetype.build_tree_handling_errors(path, options)
            except (ValueError, LookupError, csv.Error) as e:
                # Some parsers raise input errors instead of returning a diagnostic string.
                sys.stderr.write(f"Error loading {path}: {e}\n\n")
                return EXIT_ERROR
            t.update(1)
            if isinstance(tree, str):
                # Format parsers often report just the basename, which can recur in a directory tree.
                if relative_path is not None:
                    sys.stderr.write(f"{path}: ")
                sys.stderr.write(f"{tree}\n\n")
                return EXIT_ERROR
            trees.append(tree)
        from_tree, to_tree = trees
    if args.match_if is not None or args.match_unless is not None:
        for node in from_tree.dfs():
            if args.match_if is not None:
                MatchIf.apply(node, args.match_if)
            if args.match_unless is not None:
                MatchUnless.apply(node, args.match_unless)

    output_format = graphtage.FILETYPES_BY_TYPENAME[args.format] if args.format else from_format
    formatter = output_format.get_default_formatter()
    if args.only_edits or args.edit_digest:
        had_edits = False
        for ancestors, edit in from_tree.get_all_edit_contexts(to_tree):
            if relative_path is not None and not had_edits:
                _print_path(printer, 'Changed', relative_path)
            had_edits = True
            if args.only_edits:
                printer.write(str(edit))
            else:
                for node in ancestors:
                    if node.parent is not None:
                        node.parent.print_parent_context(printer, for_child=node)
                with printer.color(Fore.BLUE):
                    printer.write(" -> ")
                formatter.print(printer, edit)
            printer.newline()
    else:
        diff = from_tree.diff(to_tree)
        had_edits = any(any(e.has_non_zero_cost() for e in n.edit_list) for n in diff.dfs())
        if relative_path is not None:
            if not had_edits:
                return EXIT_SUCCESS
            _print_path(printer, 'Changed', relative_path)
        formatter.print(printer, diff)
        if relative_path is not None:
            printer.newline()
    if relative_path is None:
        printer.write('\n')
    return EXIT_DIFFERENCES_FOUND if had_edits else EXIT_SUCCESS


if __name__ == '__main__':
    sys.exit(main())
