"""A module for abstracting printing.

There are several reasons for using this abstraction when printing in Graphtage:

#. to globally toggle ANSI color output without having to implement that logic in every print function;
#. to provide an API for automatically handling indentation and pretty-printing;
#. to handle concurrency when using a status printer like `tqdm <https://github.com/tqdm/tqdm>`_; and
#. to permit extensibility (*e.g.*, the :class:`HTMLPrinter` extends :class:`Printer` to output in HTML rather than to
   the command line).

Attributes:
    DEFAULT_PRINTER (Printer): A default :class:`Printer` instance printing to :attr:`sys.stdout`. Read it through
        :func:`get_default_printer` rather than importing the name, because :func:`set_default_printer` replaces it.

    NULL_PRINTER (Printer): A :class:`Printer` instance that discards everything written to it.

"""

import logging
import sys
from abc import abstractmethod
from collections import defaultdict
from functools import wraps
from typing import Any, Optional, Protocol, Union

import colorama
from colorama import Back, Fore, Style
from colorama.ansi import AnsiBack, AnsiFore, AnsiStyle

from .progress import StatusWriter
from .version import VERSION_STRING

log = logging.getLogger(__name__)


class Writer(Protocol):
    """A protocol for basic IO writers that is a subset of :class:`typing.IO`."""

    @abstractmethod
    def write(self, s: str) -> int:
        """Writes a given string.

        Args:
            s: The string to write.

        Returns:
            int: The number of bytes written.

        """
        raise NotImplementedError()

    @abstractmethod
    def isatty(self) -> bool:
        """Returns whether this writer is a TTY."""
        raise NotImplementedError()

    @abstractmethod
    def flush(self) -> Any:
        """Flushes any buffered bytes, if necessary."""
        raise NotImplementedError()


class RawWriter(Writer, Protocol):
    """A writer that provides a pass-through for printing bytes to the underlying stream without modification."""

    @abstractmethod
    def raw_write(self, s: str) -> int:
        """Writes the string to the underlying stream without any modifications."""
        raise NotImplementedError()


STRIKETHROUGH = '\u0336'
UNDER_PLUS = '\u031F'
DIFF_FOREGROUNDS = {'black': Fore.BLACK, 'white': Fore.WHITE}


class CombiningMarkWriter(RawWriter):
    """A writer that automatically adds combining marks to the bytes that are written."""

    def __init__(self, parent: RawWriter):
        """Initializes the writer.

        Args:
            parent: The parent writer to wrap.

        """
        self.parent: RawWriter = parent
        """This writer's parent."""
        self._marks: set[str] = set()
        self.enabled: bool = True
        """Whether or not combining marks will be added."""

    def add(self, combining_mark: str):
        """Adds a combining mark to this writer."""
        self._marks.add(combining_mark)

    def remove(self, combining_mark: str):
        """Removes a combining mark from this writer."""
        self._marks.remove(combining_mark)

    def context(self, *combining_marks: str) -> 'CombiningMarkContext':
        """Returns an ``__enter__`` -able context for interacting with this writer, with the given combining marks."""
        return CombiningMarkContext(self, *combining_marks)

    @property
    def marks(self) -> set[str]:
        """Returns the set of combining marks in this writer."""
        return self._marks

    @property
    def marks_str(self) -> str:
        """Returns a string representation of this writer's combining marks."""
        return ''.join(self._marks)

    def write(self, s: str) -> int:
        """Writes a string to :attr:`self.parent<CombiningMarkWriter.parent>`.

        If :attr:`self.enabled<CombiningMarkWriter.enabled>`, :attr:`self.marks_str<CombiningMarkWriter.marks_str>`
        will be appended to each character in :obj:`s`.

        Args:
            s: The string to write.

        Returns:
            int: The number of bytes written.

        """
        if self.enabled:
            marks = self.marks_str
            return self.parent.raw_write("".join(f"{c}{marks}" for c in s))
        else:
            return self.raw_write(s)

    def raw_write(self, s: str) -> int:
        return self.parent.raw_write(s)

    def isatty(self) -> bool:
        return self.parent.isatty()

    def flush(self):
        return self.parent.flush()


class CombiningMarkContext:
    """A context returned by :meth:`CombiningMarkWriter.context`."""
    def __init__(self, writer: CombiningMarkWriter, *combining_marks: str):
        self.writer: CombiningMarkWriter = writer
        self.marks: set[str] = set(combining_marks)
        self._state_before: set[str] | None = None

    def __enter__(self) -> CombiningMarkWriter:
        self._state_before = set(self.writer.marks)
        for mark in self.marks:
            self.writer.add(mark)
        return self.writer

    def __exit__(self, exc_type, exc_val, exc_tb):
        for mark in self.marks - self._state_before:
            self.writer.remove(mark)


class ANSIContext:
    """A context for printing to the terminal with ANSI color escapes."""

    def __init__(
            self,
            stream: Union[RawWriter, 'ANSIContext'],
            fore: AnsiFore | None = None,
            back: AnsiBack | None = None,
            style: AnsiStyle | None = None,
    ):
        """Initializes a context.

        Args:
            stream: The writer or parent context that this context will wrap.
            fore: An optional foreground color.
            back: An optional background color.
            style: An optional style.

        If any of the color or style options are omitted, they will default to the parent context's options.

        """
        if isinstance(stream, ANSIContext):
            self.stream: RawWriter = stream.stream
            self._parent: ANSIContext | None = stream
        else:
            self.stream: RawWriter = stream
            self._parent: ANSIContext | None = None
        self._fore: AnsiFore | None = fore
        self._back: AnsiBack | None = back
        self._style: AnsiStyle | None = style
        self._in_diff = False
        self._start_code: str | None = None
        self._end_code: str | None = None
        self.is_applied: bool = False
        """Keeps track of whether this context's options have already been applied to the underlying stream."""

    @property
    def start_code(self) -> str:
        """Returns the ANSI start code for this context."""
        if self._start_code is None:
            self._set_codes()
        return self._start_code

    @property
    def end_code(self) -> str:
        """Returns the ANSI end code for this context."""
        if self._end_code is None:
            self._set_codes()
        return self._end_code

    def _set_codes(self):
        if not self.is_applied:
            raise ValueError("start_code and end_code should only be called after an ANSIContext has been __enter__'d")

        self._start_code: str = ''
        self._end_code: str = ''

        contexts = ANSI_CONTEXT_STACK[self.stream]
        if contexts:
            if self._parent is None:
                self._parent: ANSIContext | None = contexts[-1]
            else:
                if not self.root.is_applied:
                    self.root._parent = contexts[-1]

        parent_end_code: str = ''
        if self.parent is not None and not self.parent.is_applied:
            self.parent.is_applied = True
            self._start_code += self.parent.start_code
            parent_end_code = self.parent.end_code

        # Syntax highlighting (e.g. keys and escapes) must not override the contrast of an edited value.
        if self.parent is not None and self.parent._in_diff:
            self._in_diff = True
            self._fore = self._style = None

        if self._fore is not None and (self._parent is None or self._fore != self.parent.fore):
            self._start_code += self._fore
            if self._parent is None or self.parent.fore is None:
                self._end_code = Fore.RESET
            else:
                self._end_code = self.parent.fore
        if self._back is not None and (self._parent is None or self._back != self.parent.back):
            self._start_code += self._back
            if self._parent is None or self.parent.back is None:
                self._end_code = Back.RESET
            else:
                self._end_code = self.parent.back
        if self._style is not None and (self._parent is None or self._style != self.parent.style):
            self._start_code += self._style
            if self._parent is None or self.parent.style is None:
                # A full reset would also clear any colors inherited by the highlight.
                self._end_code = Style.NORMAL if self._in_diff else Style.RESET_ALL
            else:
                self._end_code = self.parent.style

        self._end_code += parent_end_code

    @property
    def fore(self) -> AnsiFore | None:
        """The computed foreground color of this context."""
        if self._fore is None and self._parent is not None:
            return self._parent.fore
        else:
            return self._fore

    @property
    def back(self) -> AnsiBack | None:
        """The computed background color of this context."""
        if self._back is None and self._parent is not None:
            return self._parent.back
        else:
            return self._back

    @property
    def style(self) -> AnsiStyle | None:
        """The computed style of this context."""
        if self._style is None and self._parent is not None:
            return self._parent.style
        else:
            return self._style

    @property
    def parent(self) -> Optional['ANSIContext']:
        """This context's parent context."""
        return self._parent

    def color(self, foreground_color: AnsiFore) -> 'ANSIContext':
        """Returns a new context with the given foreground color."""
        return self.__class__(
            stream=self,
            fore=foreground_color
        )

    def background(self, bg_color: AnsiBack) -> 'ANSIContext':
        """Returns a new context with the given background color."""
        return self.__class__(
            stream=self,
            back=bg_color
        )

    def bright(self) -> 'ANSIContext':
        """Returns a new context with the bright style enabled."""
        return self.__class__(
            stream=self,
            style=Style.BRIGHT
        )

    def dim(self) -> 'ANSIContext':
        """Returns a new context with the dim style enabled."""
        return self.__class__(
            stream=self,
            style=Style.DIM
        )

    @property
    def root(self):
        """The root context."""
        root = self
        while root._parent is not None:
            root = root._parent
        return root

    def __enter__(self) -> RawWriter:
        assert not self.is_applied
        self.is_applied = True
        self.stream.raw_write(self.start_code)
        ANSI_CONTEXT_STACK[self.stream].append(self)
        return self.stream

    def __exit__(self, exc_type, exc_val, exc_tb):
        assert self.is_applied
        self.stream.raw_write(self.end_code)
        self.is_applied = False
        self._start_code = None
        self._end_code = None
        assert ANSI_CONTEXT_STACK[self.stream] and ANSI_CONTEXT_STACK[self.stream][-1] == self
        ANSI_CONTEXT_STACK[self.stream].pop()


class HTMLANSIContext(ANSIContext):
    """A context that sets HTML colors instead of ANSI terminal escapes."""

    @staticmethod
    def get_fore(color: AnsiFore) -> str:
        for name in ('black', 'red', 'green', 'yellow', 'blue', 'magenta', 'cyan', 'white'):
            if color == Fore.BLACK:
                return "gray"
            elif color == getattr(Fore, name.upper()):
                return name
        raise ValueError(f"Unknown ANSI color: \"{color}\"")

    @staticmethod
    def get_back(color: AnsiBack) -> str:
        for name in ('black', 'red', 'green', 'yellow', 'blue', 'magenta', 'cyan', 'white'):
            if color == getattr(Back, name.upper()):
                return name
        raise ValueError(f"Unknown ANSI color: \"{color}\"")

    def _set_codes(self):
        if not self.is_applied:
            raise ValueError("start_code and end_code should only be called after an ANSIContext has been __enter__'d")

        self._start_code: str = ''
        self._end_code: str = ''
        style = ''

        contexts = ANSI_CONTEXT_STACK[self.stream]
        if contexts:
            if self._parent is None:
                self._parent: ANSIContext | None = contexts[-1]
            else:
                if not self.root.is_applied:
                    self.root._parent = contexts[-1]

        parent_end_code: str = ''
        if self.parent is not None and not self.parent.is_applied:
            self.parent.is_applied = True
            self._start_code += self.parent.start_code
            parent_end_code = self.parent.end_code

        if self._fore is not None and self._fore and (self._parent is None or self._fore != self.parent.fore):
            style += f"color: {self.get_fore(self._fore)};"
        if self._back is not None and (self._parent is None or self._back != self.parent.back):
            style += f"background-color: {self.get_back(self._back)};"
        if self._style is not None and (self._parent is None or self._style != self.parent.style):
            if self._style == Style.BRIGHT:
                style += "font-weight: bold; opacity: 1.0;"
            elif self._style == Style.DIM:
                style += "opacity: 0.6; font-weight: normal;"
            else:
                style += "font-weight: normal; opacity: 1.0;"

        if style:
            self._start_code = f'{self._start_code}<span style="{style}">'
            self._end_code = '</span>'
        else:
            self._start_code = ''
            self._end_code = ''
        self._end_code = f"{self._end_code}{parent_end_code}"


ONLY_ANSI_FUNCS: set[str] = set()


def only_ansi(func):
    """A decorator for :class:`Printer` methods that specifies it should only be called when outputting in color.

    If the :class:`Printer` implementing the decorated method has :attr:`Printer.ansi_color` set to :const:`False`,
    then this decorator will have the method automatically return a :class:`NullANSIContext`.

    """
    ONLY_ANSI_FUNCS.add(func.__name__)

    @wraps(func)
    def wrapper(self: 'Printer', *args, **kwargs):
        if self.ansi_color:
            return func(self, *args, **kwargs)
        else:
            return NullANSIContext(self)

    return wrapper


class NullANSIContext:
    """A "fake" :class:`ANSIContext` that has the same functions but does not actually emit any colors."""

    def __init__(self, printer: 'Printer'):
        self._printer = printer

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        pass

    def __getattr__(self, item):
        if item in ONLY_ANSI_FUNCS:
            def fake_fun(*args, **kwargs):
                return self

            return fake_fun

        return getattr(self._printer, item)


ANSI_CONTEXT_STACK: dict[Writer, list[ANSIContext]] = defaultdict(list)


def enable_ansi_support(force_color: bool = False):
    """Prepares :attr:`sys.stdout` and :attr:`sys.stderr` to receive ANSI escape sequences.

    On a legacy Windows console, :mod:`colorama` replaces both streams with wrappers that translate the escape
    sequences into Win32 console calls. A :class:`Printer` captures its output stream when it is constructed, so call
    this function first; a printer constructed beforehand writes past the wrapper and its color is lost.

    This function mutates global state, so call it from an application entry point rather than from library code.

    Args:
        force_color: If :const:`True`, keep the escape sequences even when the output stream is not a terminal.
            :mod:`colorama` strips them in that case by default, which would discard color that the user explicitly
            requested.

    """
    colorama.init(strip=False if force_color else None)


class Printer(StatusWriter, RawWriter):
    """An ANSI color and status printer."""

    def __init__(
            self,
            out_stream: Writer | None = None,
            ansi_color: bool | None = None,
            quiet: bool = False,
            options: dict[str, Any] | None = None,
            diff_foreground: str = 'black'
    ):
        """Initializes a Printer.

        Args:
            out_stream: The stream to which to print. If omitted, it defaults to :attr:`sys.stdout`.
            ansi_color: Whether or not color should be enabled in the output. If omitted, it defaults to
                :meth:`out_stream.isatty<Writer.isatty>`.
            quiet: If :const:`True`, progress and status messages will be suppressed.
            options: An optional dict, the keys of which will be set as attributes of this class. This is used to
                provide additional formatting options to functions that use this printer.
            diff_foreground: Text color on red and green terminal highlights, either 'black' or 'white'.

        """
        if out_stream is None:
            out_stream = sys.stdout
        super().__init__(
            out_stream=out_stream,
            quiet=quiet
        )
        self._context_type: type[ANSIContext] = ANSIContext
        if diff_foreground not in DIFF_FOREGROUNDS:
            raise ValueError(f"Unknown diff foreground: {diff_foreground}")
        self._diff_foreground = DIFF_FOREGROUNDS[diff_foreground]
        self.out_stream: CombiningMarkWriter = CombiningMarkWriter(self)
        """The stream wrapped by this printer."""
        self.indents: int = 0
        """The number of indent steps."""
        self.indent_str: str = ' ' * 4
        """The string used for each indent step (default is four spaces)."""
        self._ansi_color = None
        self.ansi_color = ansi_color
        self._strikethrough = False
        self._plusthrough = False
        if options is not None:
            for option, value in options.items():
                if hasattr(self, option):
                    raise ValueError(f"Illegal option name: {option}")
                setattr(self, option, value)
        self._last_was_newline = False

    @property
    def ansi_color(self) -> bool:
        """Returns whether this printer has color enabled."""
        return self._ansi_color

    @ansi_color.setter
    def ansi_color(self, is_color: bool | None):
        if is_color is None:
            self._ansi_color = self.out_stream.isatty()
        else:
            self._ansi_color = is_color

    def context(self) -> ANSIContext:
        """Returns the context for this printer."""
        if ANSI_CONTEXT_STACK[self]:
            return ANSI_CONTEXT_STACK[self][-1]
        else:
            return ANSIContext(self)

    def raw_write(self, s: str) -> int:
        return super().write(s)

    def write(self, s: str) -> int:
        if self._last_was_newline:
            self._last_was_newline = False
            if self.indents:
                self.raw_write(self.indent_str * self.indents)
        return self.out_stream.write(s)

    def newline(self):
        self.raw_write('\n')
        self._last_was_newline = True

    @only_ansi
    def color(self, foreground_color: AnsiFore) -> ANSIContext:
        """Returns a new context for this printer with the given foreground color."""
        return self._context_type(self, fore=foreground_color)

    @only_ansi
    def background(self, bg_color: AnsiBack) -> ANSIContext:
        """Returns a new context for this printer with the given background color."""
        return self._context_type(self, back=bg_color)

    @only_ansi
    def diff_highlight(self, background: AnsiBack) -> ANSIContext:
        """Highlights a change while preserving the surrounding syntax colors."""
        context = self.color(self._diff_foreground).background(background)
        # Many terminals render bold black as a lighter shade of gray.
        if self._diff_foreground == Fore.WHITE:
            context = context.bright()
        elif self.context().style is not None:
            context = self._context_type(context, style=Style.NORMAL)
        context._in_diff = True
        return context

    @only_ansi
    def bright(self) -> ANSIContext:
        """Returns a new context for this printer with the bright style enabled."""
        return self._context_type(self, style=Style.BRIGHT)

    @only_ansi
    def dim(self) -> ANSIContext:
        """Returns a new context for this printer with the dim style enabled."""
        return self._context_type(self, style=Style.DIM)

    @only_ansi
    def strike(self) -> CombiningMarkContext:
        """Returns a new context for this printer where printed strings will be striked out."""
        return self.out_stream.context(STRIKETHROUGH)

    @only_ansi
    def under_plus(self):
        """Returns a new context for this printer where printed strings will have a plus underneath."""
        return self.out_stream.context(UNDER_PLUS)

    def indent(self) -> 'Printer':
        """Returns a new context that is indented one step."""
        class Indent:
            def __init__(self, printer):
                self.printer = printer

            def __enter__(self):
                self.printer.indents += 1
                return self.printer

            def __exit__(self, exc_type, exc_val, exc_tb):
                self.printer.indents -= 1

        return Indent(self)


class HTMLPrinter(Printer):
    """A Printer that outputs in HTML."""

    def __init__(self, *args, title: str | None = None, **kwargs):
        super().__init__(*args, **kwargs)
        self._context_type = HTMLANSIContext
        self.raw_write("<html>")
        self.indents += 1
        super().newline()
        with self.html_element('head'):
            with self.html_element('meta', charset='UTF-8', inline=True):
                pass
            super().newline()
            with self.html_element('meta', name='application-name', content='graphtage', inline=True):
                pass
            super().newline()
            with self.html_element('meta', name='application-version', content=VERSION_STRING, inline=True):
                pass
            super().newline()
            with self.html_element('title', inline=True) as p:
                if title is None:
                    p.write("Graphtage Diff")
                else:
                    p.write(title)
        self.raw_write("<body>")
        super().newline()
        self.indents += 1
        self.raw_write("<div style=\"margin: auto; background-color: black; color: gray;\">")
        super().newline()
        self.indents += 1

    def close(self):
        super().flush()
        if self.indents != 3:
            log.warning(f"Mismatched indent; expected 3 but got {self.indents}")
        self.indents -= 1
        super().newline()
        self.raw_write("</body>")
        self.indents -= 1
        super().newline()
        self.raw_write("</html>")
        super().newline()
        super().close()

    def html_element(self, element_name, inline=False, **kwargs) -> 'HTMLPrinter':
        """A convenience function for printing an element."""
        class Element:
            def __init__(self, printer):
                self.printer = printer

            def __enter__(self):
                tags = ''.join(f" {k}=\"{v}\"" for k, v in kwargs.items())
                self.printer.raw_write(f"<{element_name}{tags}>")
                if not inline:
                    self.printer.indents += 1
                    Printer.newline(self.printer)
                return self.printer

            def __exit__(self, exc_type, exc_val, exc_tb):
                if not inline:
                    self.printer.indents -= 1
                    Printer.newline(self.printer)
                self.printer.raw_write(f"</{element_name}>")
                if not inline:
                    Printer.newline(self.printer)

        return Element(self)

    def diff_highlight(self, background: AnsiBack) -> ANSIContext:
        """Keep HTML's fixed palette independent of the terminal theme."""
        return self.bright().color(Fore.WHITE).background(background)

    def strike(self):
        return self.html_element('span', inline=True, style='text-decoration: line-through;')

    def newline(self):
        super().raw_write('<br />')
        super().newline()

    def indent(self) -> 'Printer':
        return self.html_element('div', style='margin-left: 24pt; font-family: monospace; padding: 0;')

    def write(self, s: str) -> int:
        # super().write(html.escape(s))
        super().write(s)


DEFAULT_PRINTER: Printer = Printer()


def get_default_printer() -> Printer:
    """Returns the printer that library code uses when the caller does not supply one.

    Call this instead of importing :attr:`DEFAULT_PRINTER` by name. :func:`set_default_printer` rebinds the module
    attribute, which a name bound by ``from .printer import DEFAULT_PRINTER`` never observes: such a name keeps
    referring to the printer that was current when the importing module was first loaded.

    Returns:
        Printer: The printer most recently passed to :func:`set_default_printer`, or :attr:`DEFAULT_PRINTER` if that
        function was never called.

    """
    return DEFAULT_PRINTER


def set_default_printer(printer: Printer):
    """Installs :obj:`printer` as the printer returned by :func:`get_default_printer`.

    This mutates global state, so call it from an application entry point rather than from library code.

    Args:
        printer: The printer to install.

    """
    global DEFAULT_PRINTER
    DEFAULT_PRINTER = printer


class NullWriter(Writer):
    def write(self, s: str) -> int:
        return 0

    def isatty(self) -> bool:
        return False

    def flush(self):
        pass


NULL_PRINTER: Printer = Printer(out_stream=NullWriter(), quiet=True)
