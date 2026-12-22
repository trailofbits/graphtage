"""A :class:`graphtage.Filetype` for parsing, diffing, and rendering `JSON files`_.

.. _JSON files:
    https://www.rfc-editor.org/info/std90/

"""

import json
import os
from datetime import date, datetime, time

import json5

from .graphtage import (
    BoolNode,
    BuildOptions,
    DateTimeNode,
    DictNode,
    Filetype,
    FixedKeyDictNode,
    FloatNode,
    IntegerNode,
    KeyValuePairNode,
    LeafNode,
    ListNode,
    NullNode,
    StringFormatter,
    StringNode,
    UnorderedListNode,
)
from .printer import Fore, Printer, get_default_printer
from .sequences import SequenceFormatter
from .tree import ContainerNode, GraphtageFormatter, TreeNode


def build_tree(
        python_obj: int | float | bool | str | bytes | date | datetime | time | list | dict,
        options: BuildOptions | None = None,
        force_leaf_node: bool = False) -> TreeNode:
    """Builds a Graphtage tree from an arbitrary Python object.

    Args:
        python_obj: The object from which to build the tree.
        options: An optional set of options for building the tree.
        force_leaf_node: If :const:`True`, assume that :obj:`python_obj` is *not* a :func:`list` or :func:`dict`.

    Returns:
        TreeNode: The resulting tree.

    Raises:
        ValueError: If :obj:`force_leaf_node` is :const:`True` and :obj:`python_obj` is *not* one of :class:`int`,
            :class:`float`, :class:`bool`, :class:`str`, :class:`bytes`, or a :mod:`datetime` date or time.
        ValueError: If the object is of an unsupported type.

    """
    if options is None:
        options = BuildOptions()
    if isinstance(python_obj, bool):
        return BoolNode(python_obj)
    elif isinstance(python_obj, int):
        return IntegerNode(python_obj)
    elif isinstance(python_obj, float):
        return FloatNode(python_obj)
    elif isinstance(python_obj, str):
        return StringNode(python_obj)
    elif isinstance(python_obj, bytes):
        return StringNode(python_obj.decode('utf-8'))
    elif isinstance(python_obj, (date, time)):
        # datetime is a subclass of date
        return DateTimeNode(python_obj)
    elif force_leaf_node:
        raise ValueError(f"{python_obj!r} was expected to be an int or string, but was instead a {type(python_obj)}")
    elif isinstance(python_obj, (list, tuple)):
        children = [
            build_tree(n, options=options) for n in
            get_default_printer().tqdm(python_obj, delay=2.0, desc="Loading JSON List", leave=False)
        ]
        if options.ignore_list_order:
            return UnorderedListNode(children, auto_match_keys=options.auto_match_keys)
        return ListNode(
            children,
            allow_list_edits=options.allow_list_edits,
            allow_list_edits_when_same_length=options.allow_list_edits_when_same_length
        )
    elif isinstance(python_obj, dict):
        dict_items = {
            build_tree(k, options=options, force_leaf_node=True):
                build_tree(v, options=options) for k, v in
            get_default_printer().tqdm(python_obj.items(), delay=2.0, desc="Loading JSON Dict", leave=False)
        }
        if options.allow_key_edits:
            dict_node = DictNode.from_dict(dict_items)
            dict_node.auto_match_keys = options.auto_match_keys
            return dict_node
        else:
            return FixedKeyDictNode.from_dict(dict_items)
    elif python_obj is None:
        return NullNode()
    else:
        raise ValueError(f"Unsupported Python object {python_obj!r} of type {type(python_obj)}")


class JSONListFormatter(SequenceFormatter):
    """A sub-formatter for JSON lists."""
    is_partial = True

    def __init__(self):
        """Initializes the JSON list formatter.

        Equivalent to::

            super().__init__('[', ']', ',')

        """
        super().__init__('[', ']', ',')

    def _joined(self, printer: Printer) -> bool:
        return bool(getattr(printer, 'join_lists', False))

    def item_newline(self, printer: Printer, is_first: bool = False, is_last: bool = False):
        """Separates two list items.

        A joined list keeps all of its items on one line, separated by a single space so that the result reads as
        ``[1, 2, 3]`` rather than ``[1,2,3]``.

        """
        if not self._joined(printer):
            printer.newline()
        elif not is_first and not is_last:
            printer.write(' ')

    def items_indent(self, printer: Printer) -> Printer:
        """Returns the printer context in which the list items are printed.

        A joined list emits no newlines of its own, so indenting its items would have no visible effect on the list
        itself while still adding a level of indentation to any nested sequence that *does* break across lines.

        Returns:
            Printer: :obj:`printer` itself if the list is joined, otherwise ``printer.indent()``.

        """
        if self._joined(printer):
            return printer
        return printer.indent()

    def print_ListNode(self, *args, **kwargs):
        """Prints a :class:`graphtage.ListNode`.

        Equivalent to::

            super().print_SequenceNode(*args, **kwargs)

        """
        super().print_SequenceNode(*args, **kwargs)

    print_UnorderedListNode = print_ListNode

    def print_SequenceNode(self, *args, **kwargs):
        """Prints a non-List sequence.

        This delegates to the parent formatter's implementation::

            self.parent.print(*args, **kwargs)

        which should invoke :meth:`JSONFormatter.print`, thereby delegating to the :class:`JSONDictFormatter` in
        instances where a list contains a dict.

        """
        self.parent.print(*args, **kwargs)


class JSONDictFormatter(SequenceFormatter):
    """A sub-formatter for JSON dicts."""
    is_partial = True

    def __init__(self):
        super().__init__('{', '}', ',')

    def _joined(self, printer: Printer) -> bool:
        return bool(getattr(printer, 'join_dict_items', False))

    def item_newline(self, printer: Printer, is_first: bool = False, is_last: bool = False):
        """Separates two dict items.

        A joined dict keeps all of its items on one line, separated by a single space so that the result reads as
        ``{"a": 1, "b": 2}`` rather than ``{"a": 1,"b": 2}``.

        """
        if not self._joined(printer):
            printer.newline()
        elif not is_first and not is_last:
            printer.write(' ')

    def items_indent(self, printer: Printer) -> Printer:
        """Returns the printer context in which the dict items are printed.

        A joined dict emits no newlines of its own, so indenting its items would have no visible effect on the dict
        itself while still adding a level of indentation to any nested sequence that *does* break across lines.

        Returns:
            Printer: :obj:`printer` itself if the dict is joined, otherwise ``printer.indent()``.

        """
        if self._joined(printer):
            return printer
        return printer.indent()

    def print_MultiSetNode(self, *args, **kwargs):
        """Prints a :class:`graphtage.MultiSetNode`.

        Equivalent to::

            super().print_SequenceNode(*args, **kwargs)

        """
        super().print_SequenceNode(*args, **kwargs)

    def print_MappingNode(self, *args, **kwargs):
        """Prints a :class:`graphtage.MappingNode`.

        Equivalent to::

            super().print_SequenceNode(*args, **kwargs)

        """
        super().print_SequenceNode(*args, **kwargs)

    def print_SequenceNode(self, *args, **kwargs):
        """Prints a non-Dict sequence.

        This delegates to the parent formatter's implementation::

            self.parent.print(*args, **kwargs)

        which should invoke :meth:`JSONFormatter.print`, thereby delegating to the :class:`JSONListFormatter` in
        instances where a dict contains a list.

        """
        self.parent.print(*args, **kwargs)


class JSONStringFormatter(StringFormatter):
    """A JSON formatter for strings."""
    is_partial = True

    def write_start_quote(self, printer: Printer, _):
        """Prints a starting quote for the string"""
        # JSON strings are always quoted
        self.is_quoted = True
        printer.write('"')

    def write_end_quote(self, printer: Printer, _):
        """Prints an ending quote for the string"""
        # JSON strings are always quoted
        self.is_quoted = True
        printer.write('"')

    def escape(self, c: str) -> str:
        """String escape.

        This function is called once for each character in the string.

        Returns:
            str: The escaped version of `c`, or `c` itself if no escaping is required.

        This is equivalent to::

            printer.write(json.dumps(c)[1:-1])

        """
        # json.dumps will enclose the string in quotes, so remove them
        return json.dumps(c)[1:-1]


class JSONFormatter(GraphtageFormatter):
    """The default JSON formatter."""
    sub_format_types = (JSONStringFormatter, JSONListFormatter, JSONDictFormatter)

    def print_LeafNode(self, printer: Printer, node: LeafNode):
        """Prints a :class:`graphtage.LeafNode`.

        This is equivalent to::

            printer.write(json.dumps(node.object))

        """
        printer.write(json.dumps(node.object))

    def print_DateTimeNode(self, printer: Printer, node: DateTimeNode):
        """Prints a :class:`graphtage.DateTimeNode` as an ISO 8601 string, since JSON has no date type."""
        printer.write(json.dumps(node.object.isoformat()))

    def print_KeyValuePairNode(self, printer: Printer, node: KeyValuePairNode):
        """Prints a :class:`graphtage.KeyValuePairNode`.

        By default, the key is printed in blue, followed by a bright ": ", followed by the value.

        """
        with printer.color(Fore.BLUE):
            self.print(printer, node.key)
        with printer.bright():
            printer.write(": ")
        self.print(printer, node.value)

    def print_ContainerNode(self, printer: Printer, node: ContainerNode):
        """Prints a :class:`graphtage.ContainerNode`.

        This is a fallback to permit the printing of custom containers, like :class:`graphtage.xml.XMLElement`.

        """
        # Treat the container like a list
        list_node = ListNode(c.copy() for c in node.children())
        self.print(printer, list_node)


class JSON(Filetype):
    """The JSON file type."""
    def __init__(self):
        """Initializes the JSON file type.

        By default, JSON associates itself with the "json", "application/json", "application/x-javascript",
        "text/javascript", "text/x-javascript", and "text/x-json" MIME types.

        """
        super().__init__(
            'json',
            'application/json',
            'application/x-javascript',
            'text/javascript',
            'text/x-javascript',
            'text/x-json'
        )

    def build_tree(self, path: str, options: BuildOptions | None = None) -> TreeNode:
        with open(path) as f:
            return build_tree(json.load(f), options)

    def build_tree_handling_errors(self, path: str, options: BuildOptions | None = None) -> str | TreeNode:
        try:
            return self.build_tree(path=path, options=options)
        except json.decoder.JSONDecodeError as de:
            return f'Error parsing {os.path.basename(path)}: {de.msg}: line {de.lineno}, column {de.colno} ' \
                   f'(char {de.pos})'

    def get_default_formatter(self) -> JSONFormatter:
        return JSONFormatter.DEFAULT_INSTANCE


class JSON5(Filetype):
    """The JSON5 file type."""
    def __init__(self):
        """Initializes the JSON5 file type.

        By default, JSON5 associates itself with the "json5", "application/json5", and "text/x-json5" MIME types.

        """
        super().__init__(
            'json5',
            'application/json5',
            'text/x-json5'
        )

    def build_tree(self, path: str, options: BuildOptions | None = None) -> TreeNode:
        with open(path) as f:
            return build_tree(json5.load(f), options)

    def build_tree_handling_errors(self, path: str, options: BuildOptions | None = None) -> str | TreeNode:
        try:
            return self.build_tree(path=path, options=options)
        except ValueError as ve:
            return f'Error parsing {os.path.basename(path)}: {ve!s}'

    def get_default_formatter(self) -> JSONFormatter:
        return JSONFormatter.DEFAULT_INSTANCE
