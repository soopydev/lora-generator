"""What the pipeline refuses, with a message for the user."""


class PipelineError(RuntimeError):
    pass


class AdultsOnlyError(PipelineError):
    """A generation refused: something adults-only holds minor-coded tags (rating.py)."""
