import json  # Serializes log records into structured JSON strings
import logging
import sys  # Directs logs to stdout so Docker Compose captures them cleanly
from datetime import datetime, timezone


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        # Build a consistent dictionary schema for every log line across API and background workers
        payload = {
            "timestamp": datetime.now(timezone.utc).isoformat(),  # UTC avoids local timezone ambiguity
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        # Attach full stack trace only when an exception actually occurred
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload)


def setup_logging(level: str = "INFO") -> None:
    # Replace default plain-text handlers on the root logger so third-party libraries also log in JSON
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(JsonFormatter())
    root = logging.getLogger()
    root.handlers = [handler]
    root.setLevel(level.upper())