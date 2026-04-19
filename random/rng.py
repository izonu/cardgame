import random
import math


def generate(length: int, center: float, radius: float) -> list[float]:
    """Generate normally distributed numbers using the Box-Muller transform.

    Args:
        length: Number of values to generate.
        center: Mean of the distribution.
        radius: Standard deviation (spread) of the distribution.
    """
    if length < 0:
        raise ValueError("length must be non-negative")
    if radius < 0:
        raise ValueError("radius must be non-negative")

    results = []
    i = 0
    while len(results) < length:
        # Box-Muller: pair two uniform samples into two normal samples
        u1 = random.random()
        u2 = random.random()
        mag = radius * math.sqrt(-2.0 * math.log(u1))
        z0 = mag * math.cos(2.0 * math.pi * u2) + center
        z1 = mag * math.sin(2.0 * math.pi * u2) + center
        results.append(z0)
        if len(results) < length:
            results.append(z1)

    return results
