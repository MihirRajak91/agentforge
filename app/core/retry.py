def calculate_retry_delay(retry_count: int) -> int:
    return min(2 ** (retry_count + 1), 60)