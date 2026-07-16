import json
from collections import deque
from datetime import datetime
from pathlib import Path

LOG_FILE         = Path("vajra_logs.jsonl")
MAX_MEMORY_LOGS  = 500


class VajraLogger:

    def __init__(self):
        self._memory = deque(maxlen=MAX_MEMORY_LOGS)

    def log(self, entry: dict):
        entry["logged_at"] = datetime.utcnow().isoformat()
        self._memory.append(entry)
        with open(LOG_FILE, "a") as f:
            f.write(json.dumps(entry) + "\n")

    def get_recent(self, limit: int = 50) -> list:
        return list(reversed(list(self._memory)[-limit:]))

    def get_stats(self) -> dict:
        logs    = list(self._memory)
        total   = len(logs)
        blocked = sum(1 for l in logs if l.get("blocked"))
        by_layer: dict[str, int] = {}
        for log in logs:
            if log.get("blocked_at"):
                layer = log["blocked_at"]
                by_layer[layer] = by_layer.get(layer, 0) + 1
        return {
            "total_requests":   total,
            "blocked_requests": blocked,
            "passed_requests":  total - blocked,
            "block_rate":       f"{(blocked / total * 100):.1f}%" if total else "0%",
            "blocked_by_layer": by_layer,
        }
