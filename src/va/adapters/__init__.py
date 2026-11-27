"""Component adapters for model packages: importing this registers every kind the tool can run."""

from va.adapters import (  # noqa: F401  (each registers its kind)
    classifier,
    combiner,
    embedder,
    hosted,
)
