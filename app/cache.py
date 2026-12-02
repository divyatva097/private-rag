"""A small thread-safe in-memory cache with LRU eviction and optional expiry."""
from __future__ import annotations

import threading
import time
from collections import OrderedDict
from typing import Any, Hashable


class TTLCache:
    """Keeps the most recently used items; entries expire after ttl_seconds.

    Pass ttl_seconds=None for entries that never expire.
    """

    def __init__(self, max_items: int = 512, ttl_seconds: float | None = 600) -> None:
        self.max_items = max_items
        self.ttl_seconds = ttl_seconds
        self.hits = 0
        self.misses = 0
        self._items: OrderedDict[Hashable, tuple[float, Any]] = OrderedDict()
        self._lock = threading.Lock()

    def get(self, key: Hashable) -> Any | None:
        now = time.monotonic()
        with self._lock:
            entry = self._items.get(key)
            if entry is not None:
                expires_at, value = entry
                if expires_at > now:
                    self._items.move_to_end(key)
                    self.hits += 1
                    return value
                del self._items[key]
            self.misses += 1
            return None

    def set(self, key: Hashable, value: Any) -> None:
        if self.ttl_seconds is None:
            expires_at = float("inf")
        else:
            expires_at = time.monotonic() + self.ttl_seconds
        with self._lock:
            self._items[key] = (expires_at, value)
            self._items.move_to_end(key)
            while len(self._items) > self.max_items:
                self._items.popitem(last=False)

    def clear(self) -> None:
        with self._lock:
            self._items.clear()

    def __len__(self) -> int:
        with self._lock:
            return len(self._items)

    def stats(self) -> dict:
        with self._lock:
            lookups = self.hits + self.misses
            return {
                "items": len(self._items),
                "hits": self.hits,
                "misses": self.misses,
                "hit_rate": round(self.hits / lookups, 3) if lookups else 0.0,
            }
