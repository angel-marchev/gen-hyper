"""Package-specific exceptions."""


class GenHyperError(Exception):
    """Base class for package errors."""


class InvalidSearchSpaceError(GenHyperError):
    """Raised when the user supplies an invalid search space."""


class ConfigurationError(GenHyperError):
    """Raised when the optimizer is configured inconsistently."""


class EvaluationError(GenHyperError):
    """Raised when a candidate cannot be trained or scored."""

