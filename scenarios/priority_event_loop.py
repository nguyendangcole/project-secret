from __future__ import annotations

import bisect

from bkitevsim.core import BkSysCoEventLoop, Event
from bkitevsim.queues import LadderQueue

DEFAULT_PRIORITY = 1


class PriorityLadderQueue(LadderQueue):
    def __init__(self, bucket_width: float, priorities: dict, horizon: float) -> None:
        super().__init__(bucket_width=bucket_width)
        self.priorities = priorities
        self.horizon = horizon

    def push(self, item: Event) -> None:
        if item.timestamp > self.horizon:
            return
        priority = self.priorities.get(item.event_type, DEFAULT_PRIORITY)
        with self._lock:
            bucket_idx = self._get_bucket_index(item.timestamp)
            bucket = self._buckets[bucket_idx]
            entry = (item.timestamp, (priority, self._entry_count), item)
            bisect.insort(bucket, entry)
            if self._min_bucket_idx is None or bucket_idx < self._min_bucket_idx:
                self._min_bucket_idx = bucket_idx
            if self._max_bucket_idx is None or bucket_idx > self._max_bucket_idx:
                self._max_bucket_idx = bucket_idx
            if bucket_idx not in self._bucket_boundaries:
                bisect.insort(self._bucket_boundaries, bucket_idx)
            self._entry_count += 1
            self._size += 1


class PriorityEventLoop(BkSysCoEventLoop):
    def __init__(self, end_time: float, bucket_width: float, priorities: dict) -> None:
        super().__init__(end_time=end_time, bucket_width=bucket_width)
        self._event_queue._queue = PriorityLadderQueue(bucket_width, priorities, end_time)