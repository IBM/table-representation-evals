"""Call the enclosing benchmark serializers instead of maintaining copies."""

from functools import lru_cache
import importlib.util
import os
from pathlib import Path
import sys
from typing import Any

from integration.tembed.source import resolve_source


def configure_upstream_paths():
    """Resolve the verified checkout without importing optional model packages."""
    source = resolve_source(development=os.environ.get("TEMBED_DEVELOPMENT") == "1")
    root = Path(source.root)
    # All upstream path manipulation is confined to this integration boundary.
    for path in (root, root / "approaches"):
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))
    return source


@lru_cache(maxsize=1)
def upstream_utils():
    source = configure_upstream_paths()
    # Import only the shared serializers. The approaches package initializer
    # imports SentenceTransformers/Torch, which must stay in model workers.
    path = Path(source.root) / "approaches/benchmark_approaches_src/sentence_transformer/approach_utils.py"
    spec = importlib.util.spec_from_file_location("_tembed_studio_serializers", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load TEmBed serializers from {path}.")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        sys.modules.pop(spec.name, None)
        raise
    return module


def serialize_rows(rows: list[dict[str, Any]], columns: list[str] | None = None) -> list[str]:
    import pandas as pd
    frame = pd.DataFrame(rows, columns=columns)
    return [upstream_utils().convert_row_to_string(row) for _, row in frame.iterrows()]


def serialize_table(rows: list[dict[str, Any]], columns: list[str] | None = None,
                    max_rows: int = 100, format: str = "markdown") -> str:
    import pandas as pd
    if format not in {"markdown", "csv"}:
        raise ValueError("Table format must be markdown or csv.")
    frame = pd.DataFrame(rows, columns=columns)
    fn = upstream_utils().convert_df_to_csv if format == "csv" else upstream_utils().convert_df_to_markdown
    return fn(frame, max_rows=max_rows)


def serialize_column(name: str, values: list[Any]) -> str:
    import pandas as pd
    return upstream_utils().get_column_values(pd.Series(values), name)


def serialize_value(name: str, value: Any) -> str:
    """Standalone value retrieval recipe; distinct from upstream contextual cell vectors."""
    return f"{name}: {value}"
