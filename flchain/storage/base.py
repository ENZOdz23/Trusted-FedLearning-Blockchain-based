"""Off-chain storage interface for models (only their hashes go on-chain)."""

from abc import ABC, abstractmethod


class Storage(ABC):

    @abstractmethod
    def put(self, key: str, data: bytes) -> None:
        """Store `data` under `key`, e.g. "round_3/node_7"."""

    @abstractmethod
    def get(self, key: str) -> bytes:
        """Return the bytes stored under `key` (KeyError if missing)."""

    @abstractmethod
    def exists(self, key: str) -> bool: ...

    @abstractmethod
    def delete(self, key: str) -> None:
        """Remove `key`, e.g. once a round's dispute window has closed."""
