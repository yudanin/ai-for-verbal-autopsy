"""Component adapters for model packages: importing this registers every kind the tool can run."""

from va.adapters import classifier, embedder  # noqa: F401  (each registers its kind)
