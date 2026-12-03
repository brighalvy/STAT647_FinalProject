#!/usr/bin/env python3

"""
Gaussian-process Bayesian SVC benchmark for Option 3.

Model:
    beta_k ~ N(0, K), independently
    w      ~ N(0, K)
    Y | beta, w ~ N(sum_k X_k beta_k + w, tau^2 I)

The range and observation variance are treated as known.

The script calculates exact posterior means and pointwise posterior
variances. It then generates 1,000 exact marginal posterior samples at
every location for beta_k and w.

Only aggregate simulation metrics are saved.
"""

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch


def load_dataset(
    filename: Path,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    dict,
]:
    with np.load(filename, allow_pickle=False) as data:
        locations = data["locations"].astype(np.float64)
        x = data["x"].astype(np.float64)
        y = data["y"].astype(np.float64)
        beta = data["beta"].astype(np.float64)
        w = data["w"].astype(np.float64)
        metadata = json.loads(str(data["metadata"]))

    return locations, x, y, beta, w, metadata


def exponential_covariance(
    locations: torch.Tensor,
    range_parameter: float,
    jitter: float,
) -> torch.Tensor:
    distances = torch.cdist(
        locations,
        locations,
        p=2,
    )

    covariance = torch.exp(
        -distances / range_parameter
    )

    identity = torch.eye(
        locations.shape[0],
        dtype=locations.dtype,
        device=locations.device,
    )

    return covariance + jitter * identity


def calculate_component_posterior(
    covariance: torch.Tensor,
    response_cholesky: torch.Tensor,
    alpha: torch.Tensor,
    multiplier: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Calculate exact posterior mean and marginal variance.

    For beta_k:
        multiplier = X[:, k]

    For w:
        multiplier = ones(n)
    """
    posterior_mean = covariance @ (
        multiplier * alpha
    )

    # Cross-covariance transpose:
    #     D_k K
    b_matrix = multiplier[:, None] * covariance

    # Compute L^{-1} D_k K where Sigma_Y = L L^T.
    solved = torch.linalg.solve_triangular(
        response_cholesky,
        b_matrix,
        upper=False,
    )

    variance_reduction = torch.sum(
        solved**2,
        dim=0,
    )

    prior_variance = torch.diagonal(covariance)

    posterior_variance = torch.clamp(
        prior_variance - variance_reduction,
        min=0.0,
    )

    return posterior_mean, posterior_variance


def generate_marginal_samples(
    mean: np.ndarray,
    variance: np.ndarray,
    number_samples: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """
    Generate samples from pointwise marginal Gaussian posteriors.

    The output shape is:
        number_samples x mean.shape
    """
    standard_deviation = np.sqrt(
        np.maximum(variance, 0.0)
    )

    standard_normal = rng.standard_normal(
        size=(number_samples,) + mean.shape
    )

    return (
        mean[None, ...]
        + standard_normal * standard_deviation[None, ...]
    ).astype(np.float32)


def calculate_metrics(
    beta_true: np.ndarray,
    w_true: np.ndarray,
    y_true: np.ndarray,
    x: np.ndarray,
    beta_samples: np.ndarray,
    w_samples: np.ndarray,
) -> dict[str, float]:
    beta_mean = np.mean(
        beta_samples,
        axis=0,
        dtype=np.float64,
    )

    w_mean = np.mean(
        w_samples,
        axis=0,
        dtype=np.float64,
    )

    y_mean = np.sum(
        x * beta_mean,
        axis=1,
    ) + w_mean

    n, p = beta_true.shape

    mse_beta_w = (
        np.sum((beta_true - beta_mean) ** 2)
        + np.sum((w_true - w_mean) ** 2)
    ) / (n * (p + 1))

    mse_y = np.mean((y_true - y_mean) ** 2)

    beta_lower = np.quantile(
        beta_samples,
        0.025,
        axis=0,
    )
    beta_upper = np.quantile(
        beta_samples,
        0.975,
        axis=0,
    )

    w_lower = np.quantile(
        w_samples,
        0.025,
        axis=0,
    )
    w_upper = np.quantile(
        w_samples,
        0.975,
        axis=0,
    )

    beta_coverage = np.mean(
        (beta_true >= beta_lower)
        & (beta_true <= beta_upper)
    )

    w_coverage = np.mean(
        (w_true >= w_lower)
        & (w_true <= w_upper)
    )

    beta_width = np.mean(
        beta_upper - beta_lower
    )

    w_width = np.mean(
        w_upper - w_lower
    )

    return {
        "mse_beta_w": float(mse_beta_w),
        "mse_y": float(mse_y),
        "beta_coverage": float(beta_coverage),
        "beta_width": float(beta_width),
        "w_coverage": float(w_coverage),
        "w_width": float(w_width),
    }


def write_metrics(
    output_file: Path,
    row: dict,
) -> None:
    output_file.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    fieldnames = [
        "method",
        "scenario",
        "scenario_name",
        "n",
        "p",
        "replicate",
        "seed",
        "range_parameter",
        "noise_variance",
        "posterior_samples",
        "mse_beta_w",
        "mse_y",
        "beta_coverage",
        "beta_width",
        "w_coverage",
        "w_width",
        "runtime_minutes",
        "device",
    ]

    with output_file.open("w", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames,
        )
        writer.writeheader()
        writer.writerow(row)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()

    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)

    parser.add_argument("--range-parameter", type=float, default=3.0)
    parser.add_argument("--noise-variance", type=float, default=1.0)
    parser.add_argument("--jitter", type=float, default=1e-6)
    parser.add_argument("--posterior-samples", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=54321)
    parser.add_argument("--print-every", type=int, default=5)

    # Keep this model on the CPU on macOS because it uses float64.
    parser.add_argument(
        "--device",
        choices=["cpu", "cuda"],
        default="cpu",
    )

    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.device == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA was requested but is unavailable."
            )

    device = torch.device(args.device)
    dtype = torch.float64

    print(f"Using device: {device}")

    (
        locations_np,
        x_np,
        y_np,
        beta_true,
        w_true,
        metadata,
    ) = load_dataset(args.data)

    n, p = x_np.shape

    locations = torch.from_numpy(
        locations_np
    ).to(device=device, dtype=dtype)

    x = torch.from_numpy(
        x_np
    ).to(device=device, dtype=dtype)

    y = torch.from_numpy(
        y_np
    ).to(device=device, dtype=dtype)

    if device.type == "cuda":
        torch.cuda.synchronize()

    start_time = time.perf_counter()

    covariance = exponential_covariance(
        locations=locations,
        range_parameter=args.range_parameter,
        jitter=args.jitter,
    )

    identity = torch.eye(
        n,
        dtype=dtype,
        device=device,
    )

    # Marginal covariance of Y:
    #
    # Sigma_Y =
    # K * (X X^T + 1 1^T) + tau^2 I.
    response_covariance = (
        covariance * (x @ x.T + 1.0)
        + args.noise_variance * identity
    )

    response_cholesky = torch.linalg.cholesky(
        response_covariance
    )

    alpha = torch.cholesky_solve(
        y[:, None],
        response_cholesky,
    ).squeeze(1)

    beta_mean = np.empty(
        (n, p),
        dtype=np.float64,
    )

    beta_variance = np.empty(
        (n, p),
        dtype=np.float64,
    )

    for k in range(p):
        component_mean, component_variance = (
            calculate_component_posterior(
                covariance=covariance,
                response_cholesky=response_cholesky,
                alpha=alpha,
                multiplier=x[:, k],
            )
        )

        beta_mean[:, k] = (
            component_mean.detach().cpu().numpy()
        )

        beta_variance[:, k] = (
            component_variance.detach().cpu().numpy()
        )

        if (
            args.print_every > 0
            and (
                (k + 1) % args.print_every == 0
                or k + 1 == p
            )
        ):
            print(
                f"Posterior moments completed for "
                f"beta {k + 1}/{p}"
            )

    w_mean_tensor, w_variance_tensor = (
        calculate_component_posterior(
            covariance=covariance,
            response_cholesky=response_cholesky,
            alpha=alpha,
            multiplier=torch.ones(
                n,
                dtype=dtype,
                device=device,
            ),
        )
    )

    w_mean = w_mean_tensor.detach().cpu().numpy()
    w_variance = w_variance_tensor.detach().cpu().numpy()

    rng = np.random.default_rng(args.seed)

    beta_samples = generate_marginal_samples(
        mean=beta_mean,
        variance=beta_variance,
        number_samples=args.posterior_samples,
        rng=rng,
    )

    w_samples = generate_marginal_samples(
        mean=w_mean,
        variance=w_variance,
        number_samples=args.posterior_samples,
        rng=rng,
    )

    metrics = calculate_metrics(
        beta_true=beta_true,
        w_true=w_true,
        y_true=y_np,
        x=x_np,
        beta_samples=beta_samples,
        w_samples=w_samples,
    )

    if device.type == "cuda":
        torch.cuda.synchronize()

    runtime_minutes = (
        time.perf_counter() - start_time
    ) / 60.0

    row = {
        "method": "bayes_svc_gp",
        "scenario": metadata["scenario"],
        "scenario_name": metadata["scenario_name"],
        "n": metadata["n"],
        "p": metadata["p"],
        "replicate": metadata["replicate"],
        "seed": args.seed,
        "range_parameter": args.range_parameter,
        "noise_variance": args.noise_variance,
        "posterior_samples": args.posterior_samples,
        **metrics,
        "runtime_minutes": runtime_minutes,
        "device": str(device),
    }

    write_metrics(args.output, row)

    print(f"Saved metrics: {args.output}")
    print(row)


if __name__ == "__main__":
    main()
