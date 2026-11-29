"""Local folder storage (simulation on one machine)."""

from pathlib import Path

from flchain.core.registry import register
from flchain.storage.base import Storage


@register("storage", "local")
class LocalStorage(Storage):
    """Stores each key as a file under `root`, e.g. storage/round_3/node_7.bin."""

    def __init__(self, root: str = "storage"):
        self.root = Path(root)

    def _path(self, key: str) -> Path:
        path = (self.root / f"{key}.bin").resolve()
        if self.root.resolve() not in path.parents:
            raise ValueError(f"Invalid storage key: {key!r}")
        return path

    def put(self, key: str, data: bytes) -> None:
        path = self._path(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)

    def get(self, key: str) -> bytes:
        path = self._path(key)
        if not path.exists():
            raise KeyError(key)
        return path.read_bytes()

    def exists(self, key: str) -> bool:
        return self._path(key).exists()

    def delete(self, key: str) -> None:
        self._path(key).unlink(missing_ok=True)
