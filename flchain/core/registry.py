"""Registry: components register under (kind, name), and configs build them by name."""

_REGISTRY: dict[str, dict[str, type]] = {}


def register(kind: str, name: str):
    """Decorator. Example: @register("aggregator", "fedavg") above a class."""
    def decorator(cls):
        entries = _REGISTRY.setdefault(kind, {})
        if name in entries:
            raise ValueError(f"{kind} '{name}' is already registered")
        entries[name] = cls
        return cls
    return decorator


def build(kind: str, spec, **extra):
    """Build a component from a config spec.

    spec: a name ("fedavg") or a dict with "name" plus arguments
          ({"name": "dirichlet", "alpha": 0.5}).
    extra: arguments supplied by the code rather than the config
           (e.g. the number of nodes).
    """
    if isinstance(spec, str):
        name, kwargs = spec, {}
    elif isinstance(spec, dict) and "name" in spec:
        kwargs = dict(spec)
        name = kwargs.pop("name")
    else:
        raise ValueError(f"Invalid {kind} spec: {spec!r} (expected a name or a dict with 'name')")

    try:
        cls = _REGISTRY[kind][name]
    except KeyError:
        raise KeyError(f"No {kind} named '{name}'. Available: {available(kind)}") from None
    return cls(**kwargs, **extra)


def available(kind: str) -> list[str]:
    """Names registered for a kind; useful for error messages and debugging."""
    return sorted(_REGISTRY.get(kind, {}))
