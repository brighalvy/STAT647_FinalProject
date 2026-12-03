#!/usr/bin/env python3

"""
Generate data for the preliminary Option 3 simulation.

Scenario 1:
    Correctly specified zero-mean exponential Gaussian-process surfaces.

Scenario 2:
    Quadratic coefficient and residual surfaces based on spatial coordinates
    scaled from [-10, 10] to [-1, 1].

Data-generating model:
    Y_i = sum_k X_ik beta_k(s_i) + w(s_i) + epsilon_i,
    epsilon_i ~ N(0, noise_variance).
"""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist


SCENARIO_NAMES = {
    1: "matched_gp",
    2: "scaled_quadratic",
}


def exponential_covariance(
    locations: np.ndarray,
    range_parameter: float,
    jitter: float = 1e-6,
) -> np.ndarray:
    """Construct an exponential spatial covariance matrix."""
    distances = cdist(
        locations,
        locations,
        metric="euclidean",
    )

    covariance = np.exp(-distances / range_parameter)

    covariance.flat[:: covariance.shape[0] + 1] += jitter
    return covariance


def generate_matched_gp(
    locations: np.ndarray,
    p: int,
    rng: np.random.Generator,
    range_parameter: float,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Generate beta_k and w using the same GP assumed by the Bayesian model.
    """
    n = locations.shape[0]

    covariance = exponential_covariance(
        locations=locations,
        range_parameter=range_parameter,
    )

    cholesky = np.linalg.cholesky(covariance)

    beta = cholesky @ rng.standard_normal(size=(n, p))
    w = cholesky @ rng.standard_normal(size=n)

    return beta, w


def quadratic_design(locations: np.ndarray) -> np.ndarray:
    """
    Construct a quadratic design using coordinates scaled to [-1, 1].

    Columns:
        1, u1, u2, u1*u2, u1^2, u2^2
    """
    scaled_locations = locations / 10.0

    u1 = scaled_locations[:, 0]
    u2 = scaled_locations[:, 1]

    return np.column_stack(
        [
            np.ones(locations.shape[0]),
            u1,
            u2,
            u1 * u2,
            u1**2,
            u2**2,
        ]
    )


def generate_scaled_quadratic(
    locations: np.ndarray,
    p: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Generate quadratic beta and w surfaces.

    Each polynomial parameter is independently N(0, 1).
    """
    basis = quadratic_design(locations)

    beta_parameters = rng.standard_normal(size=(6, p))
    w_parameters = rng.standard_normal(size=6)

    beta = basis @ beta_parameters
    w = basis @ w_parameters

    return beta, w


def simulation_seed(
    base_seed: int,
    scenario: int,
    n: int,
    p: int,
    replicate: int,
) -> int:
    """Construct a reproducible seed for one simulation configuration."""
    return (
        base_seed
        + 10_000_000 * scenario
        + 100_000 * replicate
        + 100 * n
        + p
    )


def generate_dataset(
    n: int,
    p: int,
    scenario: int,
    replicate: int,
    base_seed: int,
    range_parameter: float,
    noise_variance: float,
) -> dict[str, np.ndarray]:
    """Generate one simulation dataset."""
    seed = simulation_seed(
        base_seed=base_seed,
        scenario=scenario,
        n=n,
        p=p,
        replicate=replicate,
    )

    rng = np.random.default_rng(seed)

    locations = rng.uniform(
        low=-10.0,
        high=10.0,
        size=(n, 2),
    )

    x = rng.standard_normal(size=(n, p))

    if scenario == 1:
        beta, w = generate_matched_gp(
            locations=locations,
            p=p,
            rng=rng,
            range_parameter=range_parameter,
        )
    elif scenario == 2:
        beta, w = generate_scaled_quadratic(
            locations=locations,
            p=p,
            rng=rng,
        )
    else:
        raise ValueError("scenario must be 1 or 2")

    noise_sd = np.sqrt(noise_variance)
    epsilon = rng.normal(
        loc=0.0,
        scale=noise_sd,
        size=n,
    )

    signal = np.sum(x * beta, axis=1) + w
    y = signal + epsilon

    metadata = {
        "scenario": scenario,
        "scenario_name": SCENARIO_NAMES[scenario],
        "n": n,
        "p": p,
        "replicate": replicate,
        "seed": seed,
        "range_parameter": range_parameter,
        "noise_variance": noise_variance,
    }

    return {
        "locations": locations.astype(np.float32),
        "x": x.astype(np.float32),
        "y": y.astype(np.float32),
        "beta": beta.astype(np.float32),
        "w": w.astype(np.float32),
        "signal": signal.astype(np.float32),
        "epsilon": epsilon.astype(np.float32),
        "metadata": np.array(json.dumps(metadata)),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()

    parser.add_argument("--n", type=int, required=True)
    parser.add_argument("--p", type=int, required=True)
    parser.add_argument(
        "--scenario",
        type=int,
        choices=[1, 2],
        required=True,
    )
    parser.add_argument("--replicate", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)

    parser.add_argument("--base-seed", type=int, default=20261123)
    parser.add_argument("--range-parameter", type=float, default=3.0)
    parser.add_argument("--noise-variance", type=float, default=1.0)
    parser.add_argument(
        "--compressed",
        action="store_true",
        help="Save a compressed NPZ file.",
    )

    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.n <= 0:
        raise ValueError("n must be positive.")
    if args.p <= 0:
        raise ValueError("p must be positive.")
    if args.replicate <= 0:
        raise ValueError("replicate must be positive.")
    if args.range_parameter <= 0:
        raise ValueError("range-parameter must be positive.")
    if args.noise_variance <= 0:
        raise ValueError("noise-variance must be positive.")

    dataset = generate_dataset(
        n=args.n,
        p=args.p,
        scenario=args.scenario,
        replicate=args.replicate,
        base_seed=args.base_seed,
        range_parameter=args.range_parameter,
        noise_variance=args.noise_variance,
    )

    args.output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    if args.compressed:
        np.savez_compressed(args.output, **dataset)
    else:
        np.savez(args.output, **dataset)

    print(f"Saved dataset: {args.output}")


if __name__ == "__main__":
    main()
