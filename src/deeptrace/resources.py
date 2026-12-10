"""Resource limits shared by the existing image and video trainers."""

from dataclasses import dataclass
import math
import time


@dataclass(frozen=True)
class TrainingBudget:
    workers: int = 0
    max_seconds: float = 0
    max_train_samples: int = 0
    checkpoint_every: int = 1

    def validate_budget(self):
        for name, lower, upper in (
            ("workers", 0, 4),
            ("max_train_samples", 0, 1000000),
            ("checkpoint_every", 1, 100),
        ):
            value = getattr(self, name)
            if type(value) is not int or not lower <= value <= upper:
                raise ValueError(f"{name} must be an integer from {lower} to {upper}")
        if (
            type(self.max_seconds) not in (int, float)
            or not math.isfinite(self.max_seconds)
            or self.max_seconds < 0
        ):
            raise ValueError("max_seconds must be finite and nonnegative")

    def check_sample_count(self, count):
        if self.max_train_samples and count > self.max_train_samples:
            raise ValueError(
                f"Training split has {count} samples, above max_train_samples={self.max_train_samples}. "
                "Prepare a smaller group-aware manifest or raise the budget."
            )

    def expired(self, started):
        return bool(self.max_seconds and time.monotonic() - started >= self.max_seconds)

    def compatible_resume(self, current, previous):
        defaults = TrainingBudget()
        mutable = {"epochs", "max_seconds", "checkpoint_every", "workers"}
        return all(
            previous.get(key, getattr(defaults, key, None)) == value
            for key, value in current.items()
            if key not in mutable
        )
