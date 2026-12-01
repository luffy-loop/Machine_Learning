
import time
import logging
from pymongo.errors import (
    AutoReconnect,
    NetworkTimeout,
    ServerSelectionTimeoutError
)

logging.basicConfig(
    filename="monitor.log",
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s"
)

RETRYABLE_ERRORS = (
    AutoReconnect,
    NetworkTimeout,
    ServerSelectionTimeoutError
)


def monitored_db_call(operation, function, max_retries=3):
    for attempt in range(1, max_retries + 1):
        start = time.perf_counter()

        try:
            result = function()
            latency_ms = (time.perf_counter() - start) * 1000

            logging.info(
                "operation=%s latency_ms=%.2f attempt=%s status=SUCCESS",
                operation, latency_ms, attempt
            )

            return result, round(latency_ms, 2), attempt

        except RETRYABLE_ERRORS as error:
            latency_ms = (time.perf_counter() - start) * 1000

            logging.warning(
                "operation=%s latency_ms=%.2f attempt=%s "
                "status=FAILED error=%s",
                operation, latency_ms, attempt, error
            )

            if attempt == max_retries:
                raise

            # Simple increasing delay: 1 second, then 2 seconds.
            time.sleep(attempt)
