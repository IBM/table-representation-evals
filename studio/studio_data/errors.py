"""Explicit validation failures that may be shown outside the local process."""


class InputValidationError(ValueError):
    """A deliberate rejection with a locally defined, actionable explanation.

    Never construct this from an arbitrary caught exception or worker output.
    Unexpected failures belong in server logs rather than HTTP responses.
    """

    def __init__(self, detail: str):
        super().__init__(detail)
        self.public_detail = detail
