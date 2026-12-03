"""Compile a training function over a leading seed axis."""

from typing import Any, Callable

import jax


def compile_over_seeds(fn: Callable, num_seeds: int, *args: Any) -> Callable:
    """Compile `fn` vmapped over the leading seed axis of `args`.

    With a single seed the vmap is skipped, which saves tracing time. Inputs and outputs keep the seed axis
    either way.
    """
    if num_seeds > 1:
        return jax.jit(jax.vmap(fn)).lower(*args).compile()
    compiled = jax.jit(fn).lower(*jax.tree.map(lambda x: x[0], args)).compile()

    def run(*batched_args: Any) -> Any:
        out = compiled(*jax.tree.map(lambda x: x[0], batched_args))
        return jax.tree.map(lambda x: x[None], out)

    return run
