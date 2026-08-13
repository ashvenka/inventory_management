class InventoryError(Exception):
    """Base class for every error raised by this application."""


class ValidationError(InventoryError):
    """The caller supplied input that can never be valid."""


class NotFoundError(InventoryError):
    """The requested record does not exist."""


class InsufficientStockError(InventoryError):
    """The requested movement would drive stock below zero."""


class ConcurrencyError(InventoryError):
    """A competing writer changed the record first."""


class PermissionDenied(InventoryError):
    """The acting user does not hold the permission required for the operation."""


class MigrationError(InventoryError):
    """The schema could not be brought up to date."""


class ForecastingUnavailable(InventoryError):
    """The optional deep-learning dependency is not installed in this environment."""


class ModelNotTrained(InventoryError):
    """No trained model version is registered for the requested series."""
