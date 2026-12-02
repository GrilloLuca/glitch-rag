import json
from datetime import UTC, datetime
from pathlib import Path

META_FILE = "index_meta.json"


class IndexMismatchError(RuntimeError):
    """The index on disk does not match the configuration or is incomplete."""


def write_index_meta(index_dir: Path, embedding_model: str, count: int, dimensions: int) -> None:
    meta = {
        "embedding_model": embedding_model,
        "count": count,
        "dimensions": dimensions,
        "built_at": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    (index_dir / META_FILE).write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")


def check_index_meta(index_dir: Path, embedding_model: str, count: int, dimensions: int) -> None:
    path = index_dir / META_FILE
    if not path.exists():
        raise IndexMismatchError(f"{path} missing: rebuild the index.")
    meta = json.loads(path.read_text(encoding="utf-8"))
    if meta["embedding_model"] != embedding_model:
        raise IndexMismatchError(
            f"{index_dir} was built with {meta['embedding_model']!r}, "
            f"but EMBEDDING_MODEL is {embedding_model!r}: rebuild the index."
        )
    if (meta["count"], meta["dimensions"]) != (count, dimensions):
        raise IndexMismatchError(
            f"{index_dir}: i metadati dicono {meta['count']}×{meta['dimensions']}, "
            f"the files hold {count}×{dimensions}: incomplete index or mixed files."
        )