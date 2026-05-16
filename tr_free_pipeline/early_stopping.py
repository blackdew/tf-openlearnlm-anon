"""Early stopping tracker for prompt optimization."""


class EarlyStopTracker:
    """Tracks best score and triggers early stop if no improvement for `patience` steps."""

    def __init__(self, patience: int = 15, min_delta: float = 0.001):
        self.patience = patience
        self.min_delta = min_delta
        self.best = float("-inf")
        self.counter = 0

    def step(self, score: float) -> bool:
        """Update with new score. Returns True if should stop early."""
        if score > self.best + self.min_delta:
            self.best = score
            self.counter = 0
        else:
            self.counter += 1
        return self.counter >= self.patience

    @property
    def should_stop(self) -> bool:
        return self.counter >= self.patience
