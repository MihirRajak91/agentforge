"""Application exceptions."""

class TaskExecutionError(Exception):
    pass


class RetryableTaskError(TaskExecutionError):
    pass


class PermanentTaskError(TaskExecutionError):
    pass

class TaskNotFoundError(Exception):
    pass


class TaskCancellationError(Exception):
    pass
