"""Early stopping monitor for training loops."""

from __future__ import annotations


class EarlyStopping:
    """Tracks a validation metric and signals when training should stop."""

    def __init__(self, patience: int = 10, min_delta: float = 1e-5, mode: str = "min") -> None:
        if mode not in ("min", "max"):
            raise ValueError(f"EarlyStopping mode must be 'min' or 'max', got '{mode}'.")
        self.patience = int(patience)
        self.min_delta = float(min_delta)
        self.mode = mode
        self.best_score: float | None = None
        self.counter: int = 0
        self.should_stop: bool = False

    def step(self, value: float) -> bool:
        """Update monitor with latest metric. Returns True if this is a new best score."""
        if self.best_score is None:
            self.best_score = value
            return True

        improved = (
            value < (self.best_score - self.min_delta)
            if self.mode == "min"
            else value > (self.best_score + self.min_delta)
        )
        if improved:
            self.best_score = value
            self.counter = 0
            return True

        self.counter += 1
        if self.counter >= self.patience:
            self.should_stop = True
        return False
