from fastapi import status

from cognee.exceptions import CogneeValidationError


class IngestionError(CogneeValidationError):
    def __init__(
        self,
        message: str = "Type of data sent to classify not supported.",
        name: str = "IngestionError",
        status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
    ):
        super().__init__(message, name, status_code)


class CogneeIgnoreRequiredError(IngestionError):
    """Structured block raised when the `.cogneeignore` reconcile gate refuses an ingest (FR-0033).

    Carries a stable ``code`` for API/UI mapping, the target ``root``, and a
    human-actionable ``remediation`` (rendered once by ``CogneeApiError.__str__``
    as ``Fix: ...`` — callers must not append it again). Nothing partial is
    persisted when it escapes an ingest entry point.
    """

    def __init__(
        self,
        message: str,
        code: str = "cogneeignore_denied",
        root: str = "",
        remediation: str = "",
    ):
        # Bypass IngestionError.__init__ (no remediation parameter) but keep
        # the subclass relationship: CogneeValidationError carries remediation.
        CogneeValidationError.__init__(
            self,
            message,
            name="CogneeIgnoreRequiredError",
            status_code=status.HTTP_400_BAD_REQUEST,
            remediation=remediation or None,
        )
        self.code = code
        self.root = root
