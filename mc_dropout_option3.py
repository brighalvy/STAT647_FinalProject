#!/usr/bin/env python3

"""
MC-dropout spatially varying coefficient model for Option 3.

Each beta_k(s) has an independently parameterized neural network. The
networks are evaluated efficiently using batched parameter tensors.

Architecture:
    spatial input -> hidden -> hidden -> hidden -> scalar output

There are four affine layers. ReLU is applied after the first three layers,
and the output layer is linear.

Training:
    Adam for 1,000 epochs by default.

Posterior approximation:
    1,000 stochastic MC-dropout forward passes by default.

Only aggregate metrics are saved.
"""

import argparse
import csv
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def choose_device(requested_device: str) -> torch.device:
    if requested_device == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")

        if (
            hasattr(torch.backends, "mps")
            and torch.backends.mps.is_available()
        ):
            return torch.device("mps")

        return torch.device("cpu")

    if requested_device == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is unavailable.")
        return torch.device("cuda")

    if requested_device == "mps":
        if not hasattr(torch.backends, "mps"):
            raise RuntimeError(
                "This PyTorch installation was not built with MPS support."
            )

        if not torch.backends.mps.is_available():
            raise RuntimeError("MPS was requested but is unavailable.")

        return torch.device("mps")

    return torch.device("cpu")


def synchronize_device(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


def locked_beta_dropout(
    values: torch.Tensor,
    dropout_probability: float,
    training: bool,
) -> torch.Tensor:
    """
    Apply a node mask shared across spatial observations.

    values:
        n x p x hidden_width

    mask:
        1 x p x hidden_width
    """
    if not training or dropout_probability <= 0.0:
        return values

    keep_probability = 1.0 - dropout_probability

    mask = torch.empty(
        (1, values.shape[1], values.shape[2]),
        dtype=values.dtype,
        device=values.device,
    ).bernoulli_(keep_probability)

    return values * mask / keep_probability


def locked_w_dropout(
    values: torch.Tensor,
    dropout_probability: float,
    training: bool,
) -> torch.Tensor:
    """
    Apply a node mask shared across spatial observations.

    values:
        n x hidden_width

    mask:
        1 x hidden_width
    """
    if not training or dropout_probability <= 0.0:
        return values

    keep_probability = 1.0 - dropout_probability

    mask = torch.empty(
        (1, values.shape[1]),
        dtype=values.dtype,
        device=values.device,
    ).bernoulli_(keep_probability)

    return values * mask / keep_probability


class BetaNetworks(nn.Module):
    """
    A vectorized collection of p independently parameterized DNNs.
    """

    def __init__(
        self,
        p: int,
        hidden_width: int,
        dropout_probability: float,
    ) -> None:
        super().__init__()

        self.p = p
        self.hidden_width = hidden_width
        self.dropout_probability = dropout_probability

        self.weight1 = nn.Parameter(
            torch.empty(p, hidden_width, 2)
        )
        self.bias1 = nn.Parameter(
            torch.zeros(p, hidden_width)
        )

        self.weight2 = nn.Parameter(
            torch.empty(p, hidden_width, hidden_width)
        )
        self.bias2 = nn.Parameter(
            torch.zeros(p, hidden_width)
        )

        self.weight3 = nn.Parameter(
            torch.empty(p, hidden_width, hidden_width)
        )
        self.bias3 = nn.Parameter(
            torch.zeros(p, hidden_width)
        )

        self.weight4 = nn.Parameter(
            torch.empty(p, hidden_width)
        )
        self.bias4 = nn.Parameter(
            torch.zeros(p)
        )

        self.reset_parameters()

    def reset_parameters(self) -> None:
        for k in range(self.p):
            nn.init.kaiming_uniform_(
                self.weight1[k],
                nonlinearity="relu",
            )
            nn.init.kaiming_uniform_(
                self.weight2[k],
                nonlinearity="relu",
            )
            nn.init.kaiming_uniform_(
                self.weight3[k],
                nonlinearity="relu",
            )

        nn.init.normal_(
            self.weight4,
            mean=0.0,
            std=1.0 / np.sqrt(self.hidden_width),
        )

    def forward(
        self,
        locations: torch.Tensor,
    ) -> torch.Tensor:
        # Layer 1: n x 2 -> n x p x H
        hidden = torch.einsum(
            "nd,phd->nph",
            locations,
            self.weight1,
        )
        hidden = hidden + self.bias1.unsqueeze(0)
        hidden = torch.relu(hidden)
        hidden = locked_beta_dropout(
            hidden,
            self.dropout_probability,
            self.training,
        )

        # Layer 2: n x p x H -> n x p x H
        hidden = torch.einsum(
            "npi,poi->npo",
            hidden,
            self.weight2,
        )
        hidden = hidden + self.bias2.unsqueeze(0)
        hidden = torch.relu(hidden)
        hidden = locked_beta_dropout(
            hidden,
            self.dropout_probability,
            self.training,
        )

        # Layer 3: n x p x H -> n x p x H
        hidden = torch.einsum(
            "npi,poi->npo",
            hidden,
            self.weight3,
        )
        hidden = hidden + self.bias3.unsqueeze(0)
        hidden = torch.relu(hidden)
        hidden = locked_beta_dropout(
            hidden,
            self.dropout_probability,
            self.training,
        )

        # Linear output layer.
        beta = torch.einsum(
            "nph,ph->np",
            hidden,
            self.weight4,
        )
        beta = beta + self.bias4.unsqueeze(0)

        return beta


class ResidualNetwork(nn.Module):
    """Four-affine-layer ReLU network for w(s)."""

    def __init__(
        self,
        hidden_width: int,
        dropout_probability: float,
    ) -> None:
        super().__init__()

        self.dropout_probability = dropout_probability

        self.layer1 = nn.Linear(2, hidden_width)
        self.layer2 = nn.Linear(hidden_width, hidden_width)
        self.layer3 = nn.Linear(hidden_width, hidden_width)
        self.layer4 = nn.Linear(hidden_width, 1)

        nn.init.kaiming_uniform_(
            self.layer1.weight,
            nonlinearity="relu",
        )
        nn.init.kaiming_uniform_(
            self.layer2.weight,
            nonlinearity="relu",
        )
        nn.init.kaiming_uniform_(
            self.layer3.weight,
            nonlinearity="relu",
        )
        nn.init.normal_(
            self.layer4.weight,
            mean=0.0,
            std=1.0 / np.sqrt(hidden_width),
        )

    def forward(
        self,
        locations: torch.Tensor,
    ) -> torch.Tensor:
        hidden = torch.relu(self.layer1(locations))
        hidden = locked_w_dropout(
            hidden,
            self.dropout_probability,
            self.training,
        )

        hidden = torch.relu(self.layer2(hidden))
        hidden = locked_w_dropout(
            hidden,
            self.dropout_probability,
            self.training,
        )

        hidden = torch.relu(self.layer3(hidden))
        hidden = locked_w_dropout(
            hidden,
            self.dropout_probability,
            self.training,
        )

        return self.layer4(hidden).squeeze(-1)


class MCDropoutSVC(nn.Module):
    def __init__(
        self,
        p: int,
        hidden_width: int,
        dropout_probability: float,
    ) -> None:
        super().__init__()

        self.beta_networks = BetaNetworks(
            p=p,
            hidden_width=hidden_width,
            dropout_probability=dropout_probability,
        )

        self.w_network = ResidualNetwork(
            hidden_width=hidden_width,
            dropout_probability=dropout_probability,
        )

    def forward(
        self,
        locations: torch.Tensor,
        x: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        beta = self.beta_networks(locations)
        w = self.w_network(locations)

        y_hat = torch.sum(x * beta, dim=1) + w

        return y_hat, beta, w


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
        locations = data["locations"].astype(np.float32)
        x = data["x"].astype(np.float32)
        y = data["y"].astype(np.float32)
        beta = data["beta"].astype(np.float32)
        w = data["w"].astype(np.float32)
        metadata = json.loads(str(data["metadata"]))

    return locations, x, y, beta, w, metadata


def squared_norms(
    model: MCDropoutSVC,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Return separate squared norms for weights and biases.

    This explicitly represents the four regularization terms in the
    stated DNN loss.
    """
    weight_squared_norm = torch.zeros(
        (),
        device=next(model.parameters()).device,
    )
    bias_squared_norm = torch.zeros(
        (),
        device=next(model.parameters()).device,
    )

    for name, parameter in model.named_parameters():
        if "weight" in name:
            weight_squared_norm = (
                weight_squared_norm + torch.sum(parameter**2)
            )
        elif "bias" in name:
            bias_squared_norm = (
                bias_squared_norm + torch.sum(parameter**2)
            )

    return weight_squared_norm, bias_squared_norm


def dnn_loss(
    model: MCDropoutSVC,
    y: torch.Tensor,
    y_hat: torch.Tensor,
    noise_variance: float,
    weight_penalty: float,
    bias_penalty: float,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """
    Implement the specified DNN objective:

        (1 / (2N tau^2)) sum_i (Y_i - Yhat_i)^2
        + lambda_W sum ||W||^2
        + lambda_b sum ||b||^2.
    """
    data_term = (
        0.5
        * torch.mean((y - y_hat) ** 2)
        / noise_variance
    )

    weight_norm, bias_norm = squared_norms(model)

    weight_regularization = weight_penalty * weight_norm
    bias_regularization = bias_penalty * bias_norm

    loss = (
        data_term
        + weight_regularization
        + bias_regularization
    )

    components = {
        "data_term": data_term,
        "weight_regularization": weight_regularization,
        "bias_regularization": bias_regularization,
    }

    return loss, components


def train_model(
    model: MCDropoutSVC,
    locations: torch.Tensor,
    x: torch.Tensor,
    y: torch.Tensor,
    epochs: int,
    learning_rate: float,
    noise_variance: float,
    weight_penalty: float,
    bias_penalty: float,
    print_every: int,
) -> None:
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=learning_rate,
    )

    for epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)

        y_hat, _, _ = model(locations, x)

        loss, components = dnn_loss(
            model=model,
            y=y,
            y_hat=y_hat,
            noise_variance=noise_variance,
            weight_penalty=weight_penalty,
            bias_penalty=bias_penalty,
        )

        loss.backward()
        optimizer.step()

        if (
            print_every > 0
            and (
                epoch == 1
                or epoch % print_every == 0
                or epoch == epochs
            )
        ):
            print(
                f"epoch={epoch:4d} "
                f"loss={loss.item():.6f} "
                f"data={components['data_term'].item():.6f} "
                f"weight_penalty="
                f"{components['weight_regularization'].item():.6f} "
                f"bias_penalty="
                f"{components['bias_regularization'].item():.6f}"
            )


@torch.no_grad()
def collect_posterior_samples(
    model: MCDropoutSVC,
    locations: torch.Tensor,
    x: torch.Tensor,
    posterior_samples: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Collect stochastic MC-dropout posterior samples.

    Returns:
        beta_samples: F x n x p
        w_samples:    F x n
        y_samples:    F x n
        tau2_samples: F
    """
    n, p = x.shape

    beta_samples = np.empty(
        (posterior_samples, n, p),
        dtype=np.float32,
    )
    w_samples = np.empty(
        (posterior_samples, n),
        dtype=np.float32,
    )
    y_samples = np.empty(
        (posterior_samples, n),
        dtype=np.float32,
    )
    tau2_samples = np.empty(
        posterior_samples,
        dtype=np.float32,
    )

    # Keep dropout active.
    model.train()

    for sample_index in range(posterior_samples):
        y_hat, beta, w = model(locations, x)

        beta_np = beta.detach().cpu().numpy()
        w_np = w.detach().cpu().numpy()
        y_np = y_hat.detach().cpu().numpy()

        beta_samples[sample_index] = beta_np
        w_samples[sample_index] = w_np
        y_samples[sample_index] = y_np

        # tau^2 is filled later using observed y.
        tau2_samples[sample_index] = np.nan

    return (
        beta_samples,
        w_samples,
        y_samples,
        tau2_samples,
    )


def calculate_metrics(
    beta_true: np.ndarray,
    w_true: np.ndarray,
    y_true: np.ndarray,
    beta_samples: np.ndarray,
    w_samples: np.ndarray,
    y_samples: np.ndarray,
) -> tuple[dict[str, float], np.ndarray]:
    """
    Calculate pointwise normal-approximation intervals from MC-dropout
    posterior means and variances.

    This is equivalent to calculating the full covariance matrix and
    extracting its diagonal, but avoids constructing p separate n x n
    matrices.
    """
    number_samples, n, p = beta_samples.shape

    if number_samples < 2:
        raise ValueError(
            "At least two posterior samples are required."
        )

    normal_quantile = 1.959963984540054

    # Posterior means.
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

    y_mean = np.mean(
        y_samples,
        axis=0,
        dtype=np.float64,
    )

    # These sample variances are exactly the diagonal elements of the
    # corresponding sample covariance matrices.
    beta_variance = np.var(
        beta_samples,
        axis=0,
        ddof=1,
        dtype=np.float64,
    )

    w_variance = np.var(
        w_samples,
        axis=0,
        ddof=1,
        dtype=np.float64,
    )

    beta_standard_deviation = np.sqrt(
        np.maximum(beta_variance, 0.0)
    )

    w_standard_deviation = np.sqrt(
        np.maximum(w_variance, 0.0)
    )

    beta_lower = (
        beta_mean
        - normal_quantile * beta_standard_deviation
    )

    beta_upper = (
        beta_mean
        + normal_quantile * beta_standard_deviation
    )

    w_lower = (
        w_mean
        - normal_quantile * w_standard_deviation
    )

    w_upper = (
        w_mean
        + normal_quantile * w_standard_deviation
    )

    mse_beta_w = (
        np.sum((beta_true - beta_mean) ** 2)
        + np.sum((w_true - w_mean) ** 2)
    ) / (n * (p + 1))

    mse_y = np.mean(
        (y_true - y_mean) ** 2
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

    tau2_samples = np.mean(
        (
            y_samples.astype(np.float64, copy=False)
            - y_true[None, :]
        ) ** 2,
        axis=1,
    )

    metrics = {
        "mse_beta_w": float(mse_beta_w),
        "mse_y": float(mse_y),
        "beta_coverage": float(beta_coverage),
        "beta_width": float(beta_width),
        "w_coverage": float(w_coverage),
        "w_width": float(w_width),
        "tau2_posterior_mean": float(
            np.mean(tau2_samples)
        ),
    }

    return metrics, tau2_samples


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
        "hidden_width",
        "dropout_probability",
        "epochs",
        "posterior_samples",
        "learning_rate",
        "weight_penalty",
        "bias_penalty",
        "mse_beta_w",
        "mse_y",
        "beta_coverage",
        "beta_width",
        "w_coverage",
        "w_width",
        "tau2_posterior_mean",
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

    parser.add_argument("--hidden-width", type=int, default=32)
    parser.add_argument("--dropout", type=float, default=0.10)
    parser.add_argument("--epochs", type=int, default=1000)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--posterior-samples", type=int, default=1000)
    parser.add_argument("--noise-variance", type=float, default=1.0)
    parser.add_argument("--print-every", type=int, default=100)
    parser.add_argument("--seed", type=int, default=12345)

    parser.add_argument(
        "--weight-penalty",
        type=float,
        default=None,
        help=(
            "Weight penalty. The default is "
            "(1 - dropout_probability)/(2N)."
        ),
    )

    parser.add_argument(
        "--bias-penalty",
        type=float,
        default=None,
        help=(
            "Bias penalty. The default is "
            "(1 - dropout_probability)/(2N)."
        ),
    )

    parser.add_argument(
        "--device",
        choices=["auto", "cpu", "cuda", "mps"],
        default="auto",
    )

    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if not 0.0 <= args.dropout < 1.0:
        raise ValueError("dropout must be in [0, 1).")

    set_seed(args.seed)
    device = choose_device(args.device)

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

    # The data locations are in [-10, 10]. The DNN receives locations in
    # approximately [-1, 1].
    locations_np = locations_np / 10.0

    locations = torch.from_numpy(locations_np).to(device)
    x = torch.from_numpy(x_np).to(device)
    y = torch.from_numpy(y_np).to(device)

    keep_probability = 1.0 - args.dropout
    default_penalty = keep_probability / (2.0 * n)

    weight_penalty = (
        default_penalty
        if args.weight_penalty is None
        else args.weight_penalty
    )

    bias_penalty = (
        default_penalty
        if args.bias_penalty is None
        else args.bias_penalty
    )

    print(f"Weight penalty: {weight_penalty:.8f}")
    print(f"Bias penalty:   {bias_penalty:.8f}")

    model = MCDropoutSVC(
        p=p,
        hidden_width=args.hidden_width,
        dropout_probability=args.dropout,
    ).to(device)

    synchronize_device(device)
    start_time = time.perf_counter()

    train_model(
        model=model,
        locations=locations,
        x=x,
        y=y,
        epochs=args.epochs,
        learning_rate=args.learning_rate,
        noise_variance=args.noise_variance,
        weight_penalty=weight_penalty,
        bias_penalty=bias_penalty,
        print_every=args.print_every,
    )

    (
        beta_samples,
        w_samples,
        y_samples,
        _,
    ) = collect_posterior_samples(
        model=model,
        locations=locations,
        x=x,
        posterior_samples=args.posterior_samples,
    )

    synchronize_device(device)

    runtime_minutes = (
        time.perf_counter() - start_time
    ) / 60.0

    metrics, _ = calculate_metrics(
        beta_true=beta_true,
        w_true=w_true,
        y_true=y_np,
        beta_samples=beta_samples,
        w_samples=w_samples,
        y_samples=y_samples,
    )

    row = {
        "method": "mc_dropout",
        "scenario": metadata["scenario"],
        "scenario_name": metadata["scenario_name"],
        "n": metadata["n"],
        "p": metadata["p"],
        "replicate": metadata["replicate"],
        "seed": args.seed,
        "hidden_width": args.hidden_width,
        "dropout_probability": args.dropout,
        "epochs": args.epochs,
        "posterior_samples": args.posterior_samples,
        "learning_rate": args.learning_rate,
        "weight_penalty": weight_penalty,
        "bias_penalty": bias_penalty,
        **metrics,
        "runtime_minutes": runtime_minutes,
        "device": str(device),
    }

    write_metrics(args.output, row)

    print(f"Saved metrics: {args.output}")
    print(row)


if __name__ == "__main__":
    main()
