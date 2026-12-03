"""Helpers shared by the wandb sweep scripts."""

import dataclasses


def unflatten_tuples(cfg: dict, args_cls: type, tie: dict[str, tuple[int, ...]] | None = None) -> dict:
    """Rebuild tuple-valued Args fields from flattened sweep parameters `<name>_<i>`.

    Sweeps search over scalars, so a tuple field such as `act_coefs` is swept as `act_coefs_0`,
    `act_coefs_1`, ... Elements that are not swept keep their default.

    Args:
        cfg: The sweep config.
        args_cls: The Args class of the swept script.
        tie: Per field, indices that all take the swept value of the first one, e.g.
            `{"act_coefs": (0, 1)}` uses `act_coefs_0` for both roll and pitch.
    """
    cfg = dict(cfg)
    for name, (first, *rest) in (tie or {}).items():
        if f"{name}_{first}" in cfg:
            cfg.update({f"{name}_{i}": cfg[f"{name}_{first}"] for i in rest})
    for field in dataclasses.fields(args_cls):
        if not isinstance(field.default, tuple):
            continue
        keys = [f"{field.name}_{i}" for i in range(len(field.default))]
        if any(k in cfg for k in keys):
            cfg[field.name] = tuple(cfg.pop(k, d) for k, d in zip(keys, field.default))
    return cfg
