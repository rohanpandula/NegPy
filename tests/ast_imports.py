"""What a source file imports, read from its syntax tree without running it."""

import ast
from pathlib import Path


def _is_type_checking(test: ast.expr) -> bool:
    return (isinstance(test, ast.Name) and test.id == "TYPE_CHECKING") or (isinstance(test, ast.Attribute) and test.attr == "TYPE_CHECKING")


class _Imports(ast.NodeVisitor):
    def __init__(self, inside_functions: bool) -> None:
        self.inside_functions = inside_functions
        self.names: set[str] = set()

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        if self.inside_functions:
            self.generic_visit(node)

    visit_AsyncFunctionDef = visit_FunctionDef  # type: ignore[assignment]

    def visit_If(self, node: ast.If) -> None:
        if not _is_type_checking(node.test):
            for child in node.body:
                self.visit(child)
        for child in node.orelse:
            self.visit(child)

    def visit_Import(self, node: ast.Import) -> None:
        self.names.update(alias.name for alias in node.names)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        base = node.module or ""
        self.names.add(base)
        self.names.update(f"{base}.{alias.name}" for alias in node.names)


def imports(path: Path, *, inside_functions: bool) -> set[str]:
    """Module names *path* imports. With *inside_functions* False, only those it imports when it loads: a function body
    runs later, and an `if TYPE_CHECKING` block never. Each `from a import b` counts as both `a` and `a.b`."""
    visitor = _Imports(inside_functions)
    visitor.visit(ast.parse(path.read_text(encoding="utf-8")))
    return visitor.names
