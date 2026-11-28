from pathlib import Path
import ast
def test_optional_llm_is_not_imported_at_app_startup():
    tree=ast.parse(Path('app.py').read_text())
    assert not any(isinstance(n,ast.ImportFrom) and n.module=='src.llm' for n in tree.body)
