"""Fixed-size, replace-one example adjacency; Gaussian/zCDP calibration.

This concerns ONLY the released trained parameter vector, conditional on public
sample count/selection. Raw counts, local metrics, tag-demand, and participation
are not protected by this mechanism. It is not client-level DP or secure
aggregation. Seeded public-data experiments are not private deployments.
"""
import math


def gaussian_sigma(epsilon: float, delta: float, clip: float, num_samples: int, steps: int) -> float:
    if not (all(math.isfinite(v) for v in (epsilon, delta, clip, num_samples, steps)) and epsilon > 0 and 0 < delta < 1 and clip > 0 and num_samples > 0 and steps > 0):
        raise ValueError("Invalid Gaussian mechanism configuration")
    # k Gaussian releases compose to rho-zCDP; epsilon = rho + 2 sqrt(rho log(1/delta)).
    log_delta = math.log(1.0 / delta)
    rho = (epsilon / (math.sqrt(log_delta + epsilon) + math.sqrt(log_delta))) ** 2
    # Replacing one bounded example changes an averaged gradient by at most 2C/n.
    sensitivity = 2.0 * clip / num_samples
    return sensitivity * math.sqrt(steps / (2.0 * rho))


def composed_epsilon(sigma: float, clip: float, num_samples: int, steps: int, delta: float) -> float:
    if not (all(math.isfinite(v) for v in (sigma, clip, num_samples, steps, delta)) and sigma > 0 and clip > 0 and num_samples > 0 and steps > 0 and 0 < delta < 1):
        raise ValueError("Invalid accountant configuration")
    rho = steps * (2.0 * clip / num_samples) ** 2 / (2 * sigma ** 2)
    return rho + 2 * math.sqrt(rho * math.log(1 / delta))
