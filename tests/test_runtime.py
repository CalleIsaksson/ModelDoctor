"""Keep the default product usable independently of the research checkout."""
import ast
from pathlib import Path
import unittest


class RuntimeTests(unittest.TestCase):
    def test_no_research_imports(self):
        for path in Path("src/modeldoctor").rglob("*.py"):
            for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
                if isinstance(node, ast.Import):
                    names = [entry.name for entry in node.names]
                elif isinstance(node, ast.ImportFrom):
                    names = [node.module or ""]
                else:
                    continue
                for name in names:
                    self.assertNotIn(name.split(".")[0], {"research", "experiments"}, str(path))
