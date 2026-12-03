#!/usr/bin/env python3

"""
MC-dropout spatially varying coefficient model for the cleaned Austin
Airbnb dataset.

Expected input columns
----------------------
host_is_superhost
latitude
longitude
accommodates
bedrooms
bathrooms
review_scores_value
price

Response
--------
log(price + 1)

Spatial coordinates
-------------------
longitude, latitude

Predictors
----------
host_is_superhost
accommodates
bedrooms
bathrooms
review_scores_value

The script performs:
    1. Input validation.
    2. Ten-fold geographic cross-validation.
    3. Out-of-sample MSE and RMSE calculation.
    4. A final fit using all observations.
    5. MC-dropout posterior approximation.
    6. Normal-approximation 95% intervals for:
         - the global intercept;
         - each spatially varying coefficient;
         - the residual spatial effect w(s).

Neural-network architecture
---------------------------
Each coefficient network and the residual spatial network uses:

    2 -> H -> H -> H -> 1

with ReLU hidden activations, locked dropout, and a linear output.
"""

import argparse
import csv
import json
import os
import random
import time
from pathlib import Path

# Restrict native numerical-library threads before importing NumPy or PyTorch.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import numpy as np
import pandas as pd
import torch
from torch import nn


PREDICTORS = [
    "host_is_superhost",
    "accommodates",
    "bedrooms",
    "bathrooms",
    "review_scores_value",
]

CONTINUOUS_PREDICTORS = [
    "accommodates",
    "bedrooms",
    "bathrooms",
    "review_scores_value",
]

BINARY_PREDICTORS = [
    "host_is_superhost",
]

REQUIRED_COLUMNS = [
    "host_is_superhost",
    "latitude",
    "longitude",
    "accommodates",
    "bedrooms",
    "bathrooms",
    "review_scores_value",
    "price",
]

NORMAL_QUANTILE = 1.959963984540054


# =====================================================================
# Device and reproducibility utilities
# =====================================================================

def set_seed(seed: int) -> None:
    """Set Python, NumPy, and PyTorch random seeds."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def choose_device(requested_device: str) -> torch.device:
    """Select CPU, Apple MPS, or CUDA."""
    if requested_device == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")

        if (
            hasattr(torch.backends, "mps")
            and torch.backends.mps.is_available()
        ):
            return torch.device("mps")

        return torch.device("cpu")

    if requested_device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable.")

    if requested_device == "mps":
        if not hasattr(torch.backends, "mps"):
            raise RuntimeError(
                "This PyTorch installation does not support MPS."
            )

        if not torch.backends.mps.is_available():
            raise RuntimeError("MPS was requested but is unavailable.")

    return torch.device(requested_device)


def synchronize_device(device: torch.device) -> None:
    """Synchronize asynchronous device operations."""
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


def clear_device_cache(device: torch.device) -> None:
    """Clear cached device memory between cross-validation folds."""
    if device.type == "cuda":
        torch.cuda.empty_cache()
    elif device.type == "mps":
        torch.mps.empty_cache()


# =====================================================================
# Data validation
# =====================================================================

def load_clean_data(filename: Path) -> pd.DataFrame:
    """
    Load and validate the already-cleaned Austin data.

    This function does not impute missing values. It raises an error if
    missing, infinite, or invalid values are found.
    """
    data = pd.read_csv(filename)

    data.columns = data.columns.str.strip()

    missing_columns = [
        column
        for column in REQUIRED_COLUMNS
        if column not in data.columns
    ]

    if missing_columns:
        raise ValueError(
            "Input data are missing required columns: "
            + ", ".join(missing_columns)
        )

    data = data[REQUIRED_COLUMNS].copy()

    for column in REQUIRED_COLUMNS:
        data[column] = pd.to_numeric(
            data[column],
            errors="coerce",
        )

    data = data.replace(
        [np.inf, -np.inf],
        np.nan,
    )

    missing_counts = data.isna().sum()

    if missing_counts.sum() > 0:
        bad_columns = {
            column: int(count)
            for column, count in missing_counts.items()
            if count > 0
        }

        raise ValueError(
            "The cleaned data still contain missing or nonnumeric values: "
            f"{bad_columns}"
        )

    if np.any(data["price"].to_numpy() < 0):
        raise ValueError(
            "price must be nonnegative because the response is log(price + 1)."
        )

    if not set(data["host_is_superhost"].unique()).issubset({0.0, 1.0}):
        raise ValueError(
            "host_is_superhost must contain only zero and one."
        )

    # Add an internal identifier since the supplied dataset has no listing ID.
    data.insert(
        0,
        "row_id",
        np.arange(1, len(data) + 1),
    )

    # Construct the response.
    data["log_price"] = np.log1p(
        data["price"].to_numpy(dtype=np.float64)
    )

    print(f"Validated observations: {len(data):,}", flush=True)
    print(f"Number of predictors: {len(PREDICTORS)}", flush=True)
    print(
        "Response range:",
        f"{data['log_price'].min():.4f} to "
        f"{data['log_price'].max():.4f}",
        flush=True,
    )

    return data.reset_index(drop=True)


# =====================================================================
# Geographic cross-validation
# =====================================================================

def make_geographic_folds(
    longitude: np.ndarray,
    latitude: np.ndarray,
    number_folds: int = 10,
) -> np.ndarray:
    """
    Construct 10 geographic folds without scikit-learn.

    The study region is divided into five longitude quantile bands.
    Each band is divided into southern and northern halves using the
    median latitude within that band. This creates 5 x 2 = 10 folds.
    """
    if number_folds != 10:
        raise ValueError(
            "This fold construction currently requires exactly 10 folds."
        )

    longitude = np.asarray(longitude, dtype=np.float64)
    latitude = np.asarray(latitude, dtype=np.float64)

    longitude_breaks = np.quantile(
        longitude,
        [0.2, 0.4, 0.6, 0.8],
    )

    longitude_band = np.searchsorted(
        longitude_breaks,
        longitude,
        side="right",
    )

    folds = np.empty(
        len(longitude),
        dtype=np.int64,
    )

    for band in range(5):
        in_band = longitude_band == band

        if np.sum(in_band) < 2:
            raise RuntimeError(
                f"Longitude band {band + 1} has fewer than two listings."
            )

        latitude_median = np.median(
            latitude[in_band]
        )

        north_indicator = (
            latitude[in_band] > latitude_median
        ).astype(np.int64)

        folds[in_band] = 2 * band + north_indicator

    fold_sizes = np.bincount(
        folds,
        minlength=10,
    )

    if np.any(fold_sizes == 0):
        raise RuntimeError(
            "At least one geographic fold is empty. "
            f"Fold sizes: {fold_sizes.tolist()}"
        )

    print(
        f"Geographic fold sizes: {fold_sizes.tolist()}",
        flush=True,
    )

    return folds


# =====================================================================
# Fold-specific standardization
# =====================================================================

def prepare_fold_data(
    data: pd.DataFrame,
    train_index: np.ndarray,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    dict,
]:
    """
    Standardize coordinates, continuous predictors, and response using
    quantities calculated from the current training observations.

    host_is_superhost is retained as a zero-one indicator.
    """
    n = len(data)

    x = np.empty(
        (n, len(PREDICTORS)),
        dtype=np.float64,
    )

    predictor_means = {}
    predictor_standard_deviations = {}

    for j, predictor in enumerate(PREDICTORS):
        values = data[predictor].to_numpy(
            dtype=np.float64
        )

        if predictor in CONTINUOUS_PREDICTORS:
            mean = float(
                np.mean(values[train_index])
            )

            standard_deviation = float(
                np.std(values[train_index], ddof=0)
            )

            if standard_deviation < 1e-8:
                print(
                    f"WARNING: {predictor} is constant in this "
                    "training fold.",
                    flush=True,
                )
                standard_deviation = 1.0

            x[:, j] = (
                values - mean
            ) / standard_deviation

            predictor_means[predictor] = mean
            predictor_standard_deviations[
                predictor
            ] = standard_deviation

        else:
            # Keep binary predictors on their original zero-one scale.
            x[:, j] = values
            predictor_means[predictor] = 0.0
            predictor_standard_deviations[predictor] = 1.0

    coordinates = data[
        ["longitude", "latitude"]
    ].to_numpy(dtype=np.float64)

    coordinate_mean = np.mean(
        coordinates[train_index],
        axis=0,
    )

    coordinate_standard_deviation = np.std(
        coordinates[train_index],
        axis=0,
        ddof=0,
    )

    coordinate_standard_deviation = np.maximum(
        coordinate_standard_deviation,
        1e-8,
    )

    locations = (
        coordinates
        - coordinate_mean[None, :]
    ) / coordinate_standard_deviation[None, :]

    y_original = data[
        "log_price"
    ].to_numpy(dtype=np.float64)

    response_mean = float(
        np.mean(y_original[train_index])
    )

    response_standard_deviation = float(
        np.std(y_original[train_index], ddof=0)
    )

    response_standard_deviation = max(
        response_standard_deviation,
        1e-8,
    )

    y = (
        y_original - response_mean
    ) / response_standard_deviation

    if not np.all(np.isfinite(x)):
        raise ValueError(
            "Nonfinite standardized predictor values were produced."
        )

    if not np.all(np.isfinite(locations)):
        raise ValueError(
            "Nonfinite standardized coordinates were produced."
        )

    if not np.all(np.isfinite(y)):
        raise ValueError(
            "Nonfinite standardized response values were produced."
        )

    transformations = {
        "predictor_names": PREDICTORS,
        "predictor_means": predictor_means,
        "predictor_standard_deviations": (
            predictor_standard_deviations
        ),
        "coordinate_mean": coordinate_mean.tolist(),
        "coordinate_standard_deviation": (
            coordinate_standard_deviation.tolist()
        ),
        "response_mean": response_mean,
        "response_standard_deviation": (
            response_standard_deviation
        ),
    }

    return (
        locations.astype(np.float32),
        x.astype(np.float32),
        y.astype(np.float32),
        y_original,
        transformations,
    )


# =====================================================================
# Locked dropout
# =====================================================================

def locked_beta_dropout(
    values: torch.Tensor,
    dropout_probability: float,
    training: bool,
) -> torch.Tensor:
    """
    Apply one dropout mask per coefficient network.

    values has shape:
        n x p x hidden_width

    The mask is shared across spatial observations during one forward pass.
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
    Apply a dropout mask to the residual spatial network.

    values has shape:
        n x hidden_width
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


# =====================================================================
# Neural networks
# =====================================================================

class BetaNetworks(nn.Module):
    """
    Vectorized collection of independently parameterized coefficient DNNs.

    Each network has architecture:

        2 -> H -> H -> H -> 1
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
        for j in range(self.p):
            nn.init.kaiming_uniform_(
                self.weight1[j],
                nonlinearity="relu",
            )
            nn.init.kaiming_uniform_(
                self.weight2[j],
                nonlinearity="relu",
            )
            nn.init.kaiming_uniform_(
                self.weight3[j],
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

        # Layer 2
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

        # Layer 3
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

        # Linear output
        output = torch.einsum(
            "nph,ph->np",
            hidden,
            self.weight4,
        )

        return output + self.bias4.unsqueeze(0)


class ResidualNetwork(nn.Module):
    """
    Residual spatial-effect network:

        2 -> H -> H -> H -> 1
    """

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
        hidden = torch.relu(
            self.layer1(locations)
        )

        hidden = locked_w_dropout(
            hidden,
            self.dropout_probability,
            self.training,
        )

        hidden = torch.relu(
            self.layer2(hidden)
        )

        hidden = locked_w_dropout(
            hidden,
            self.dropout_probability,
            self.training,
        )

        hidden = torch.relu(
            self.layer3(hidden)
        )

        hidden = locked_w_dropout(
            hidden,
            self.dropout_probability,
            self.training,
        )

        return self.layer4(hidden).squeeze(-1)


class MCDropoutSVC(nn.Module):
    """
    Spatially varying coefficient model.

    Each coefficient is represented as:

        beta_j(s) = gamma_j + delta_j(s),

    where gamma_j is a global slope and delta_j(s) is a mean-zero spatial
    deviation over the training observations.
    """

    def __init__(
        self,
        p: int,
        hidden_width: int,
        dropout_probability: float,
    ) -> None:
        super().__init__()

        self.intercept = nn.Parameter(
            torch.zeros(())
        )

        self.global_slopes = nn.Parameter(
            torch.zeros(p)
        )

        self.beta_networks = BetaNetworks(
            p=p,
            hidden_width=hidden_width,
            dropout_probability=dropout_probability,
        )

        self.w_network = ResidualNetwork(
            hidden_width=hidden_width,
            dropout_probability=dropout_probability,
        )

    def latent_components(
        self,
        locations: torch.Tensor,
        train_index: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        beta_deviation = self.beta_networks(
            locations
        )

        beta_center = torch.mean(
            beta_deviation[train_index],
            dim=0,
            keepdim=True,
        )

        beta_deviation = (
            beta_deviation - beta_center
        )

        beta = (
            self.global_slopes.unsqueeze(0)
            + beta_deviation
        )

        w = self.w_network(locations)

        # Center w over training observations.
        w = w - torch.mean(
            w[train_index]
        )

        return beta, w

    def forward(
        self,
        locations: torch.Tensor,
        x: torch.Tensor,
        train_index: torch.Tensor,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        beta, w = self.latent_components(
            locations=locations,
            train_index=train_index,
        )

        y_hat = (
            self.intercept
            + torch.sum(x * beta, dim=1)
            + w
        )

        return y_hat, beta, w


# =====================================================================
# Loss and optimization
# =====================================================================

def squared_parameter_norms(
    model: nn.Module,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Calculate separate squared norms for weights and biases."""
    weight_terms = []
    bias_terms = []

    for name, parameter in model.named_parameters():
        if (
            "weight" in name
            or name == "global_slopes"
        ):
            weight_terms.append(
                torch.sum(parameter**2)
            )
        elif (
            "bias" in name
            or name == "intercept"
        ):
            bias_terms.append(
                torch.sum(parameter**2)
            )

    weight_norm = torch.stack(
        weight_terms
    ).sum()

    bias_norm = torch.stack(
        bias_terms
    ).sum()

    return weight_norm, bias_norm


def dnn_loss(
    model: MCDropoutSVC,
    y: torch.Tensor,
    y_hat: torch.Tensor,
    train_index: torch.Tensor,
    noise_variance: float,
    weight_penalty: float,
    bias_penalty: float,
) -> tuple[torch.Tensor, dict]:
    """
    Calculate

        1/(2 N tau^2) sum_i (Y_i - Yhat_i)^2
        + lambda_W sum ||W||^2
        + lambda_b sum ||b||^2.
    """
    data_term = (
        0.5
        * torch.mean(
            (
                y[train_index]
                - y_hat[train_index]
            ) ** 2
        )
        / noise_variance
    )

    weight_norm, bias_norm = squared_parameter_norms(
        model
    )

    weight_regularization = (
        weight_penalty * weight_norm
    )

    bias_regularization = (
        bias_penalty * bias_norm
    )

    loss = (
        data_term
        + weight_regularization
        + bias_regularization
    )

    return loss, {
        "data_term": data_term,
        "weight_regularization": weight_regularization,
        "bias_regularization": bias_regularization,
    }


def train_model(
    model: MCDropoutSVC,
    locations: torch.Tensor,
    x: torch.Tensor,
    y: torch.Tensor,
    train_index: torch.Tensor,
    epochs: int,
    learning_rate: float,
    noise_variance: float,
    weight_penalty: float,
    bias_penalty: float,
    print_every: int,
) -> None:
    """Optimize the model using full-batch Adam."""
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=learning_rate,
    )

    for epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)

        y_hat, _, _ = model(
            locations=locations,
            x=x,
            train_index=train_index,
        )

        loss, components = dnn_loss(
            model=model,
            y=y,
            y_hat=y_hat,
            train_index=train_index,
            noise_variance=noise_variance,
            weight_penalty=weight_penalty,
            bias_penalty=bias_penalty,
        )

        if not torch.isfinite(loss):
            raise FloatingPointError(
                f"Nonfinite loss at epoch {epoch}."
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
                f"weight={components['weight_regularization'].item():.6f} "
                f"bias={components['bias_regularization'].item():.6f}",
                flush=True,
            )


# =====================================================================
# MC-dropout posterior approximation
# =====================================================================

@torch.no_grad()
def posterior_moments(
    model: MCDropoutSVC,
    locations: torch.Tensor,
    x: torch.Tensor,
    y: torch.Tensor,
    train_index: torch.Tensor,
    posterior_samples: int,
) -> dict:
    """
    Estimate posterior means and marginal variances online.

    Posterior draws are not retained, which lowers memory use.
    """
    n, p = x.shape

    beta_sum = np.zeros(
        (n, p),
        dtype=np.float64,
    )
    beta_square_sum = np.zeros(
        (n, p),
        dtype=np.float64,
    )

    w_sum = np.zeros(
        n,
        dtype=np.float64,
    )
    w_square_sum = np.zeros(
        n,
        dtype=np.float64,
    )

    prediction_sum = np.zeros(
        n,
        dtype=np.float64,
    )
    prediction_square_sum = np.zeros(
        n,
        dtype=np.float64,
    )

    intercept_sum = 0.0
    intercept_square_sum = 0.0

    # Keep dropout enabled.
    model.train()

    for sample_index in range(posterior_samples):
        beta, w = model.latent_components(
            locations=locations,
            train_index=train_index,
        )

        partial_prediction = (
            torch.sum(x * beta, dim=1)
            + w
        )

        # Compute a conditional intercept for each dropout realization.
        intercept_draw = torch.mean(
            y[train_index]
            - partial_prediction[train_index]
        )

        prediction = (
            intercept_draw
            + partial_prediction
        )

        beta_np = (
            beta.detach()
            .cpu()
            .numpy()
            .astype(np.float64)
        )

        w_np = (
            w.detach()
            .cpu()
            .numpy()
            .astype(np.float64)
        )

        prediction_np = (
            prediction.detach()
            .cpu()
            .numpy()
            .astype(np.float64)
        )

        intercept_value = float(
            intercept_draw.detach().cpu().item()
        )

        beta_sum += beta_np
        beta_square_sum += beta_np**2

        w_sum += w_np
        w_square_sum += w_np**2

        prediction_sum += prediction_np
        prediction_square_sum += prediction_np**2

        intercept_sum += intercept_value
        intercept_square_sum += intercept_value**2

        if (
            posterior_samples >= 250
            and (sample_index + 1) % 250 == 0
        ):
            print(
                f"Posterior samples: "
                f"{sample_index + 1}/{posterior_samples}",
                flush=True,
            )

    f = posterior_samples
    denominator = f - 1

    beta_mean = beta_sum / f
    w_mean = w_sum / f
    prediction_mean = prediction_sum / f
    intercept_mean = intercept_sum / f

    beta_variance = (
        beta_square_sum
        - f * beta_mean**2
    ) / denominator

    w_variance = (
        w_square_sum
        - f * w_mean**2
    ) / denominator

    prediction_variance = (
        prediction_square_sum
        - f * prediction_mean**2
    ) / denominator

    intercept_variance = (
        intercept_square_sum
        - f * intercept_mean**2
    ) / denominator

    return {
        "beta_mean": beta_mean,
        "beta_variance": np.maximum(
            beta_variance,
            0.0,
        ),
        "w_mean": w_mean,
        "w_variance": np.maximum(
            w_variance,
            0.0,
        ),
        "prediction_mean": prediction_mean,
        "prediction_variance": np.maximum(
            prediction_variance,
            0.0,
        ),
        "intercept_mean": float(intercept_mean),
        "intercept_variance": float(
            max(intercept_variance, 0.0)
        ),
    }


# =====================================================================
# Fit one model
# =====================================================================

def fit_one_model(
    locations_np: np.ndarray,
    x_np: np.ndarray,
    y_np: np.ndarray,
    train_index_np: np.ndarray,
    args: argparse.Namespace,
    device: torch.device,
    seed: int,
) -> tuple[dict, float]:
    """Fit one cross-validation or final model."""
    set_seed(seed)

    locations = torch.from_numpy(
        locations_np
    ).to(
        device=device,
        dtype=torch.float32,
    )

    x = torch.from_numpy(
        x_np
    ).to(
        device=device,
        dtype=torch.float32,
    )

    y = torch.from_numpy(
        y_np
    ).to(
        device=device,
        dtype=torch.float32,
    )

    train_index = torch.from_numpy(
        train_index_np.astype(np.int64)
    ).to(device=device)

    model = MCDropoutSVC(
        p=x_np.shape[1],
        hidden_width=args.hidden_width,
        dropout_probability=args.dropout,
    ).to(device)

    number_parameters = sum(
        parameter.numel()
        for parameter in model.parameters()
    )

    print(
        f"Training observations: {len(train_index_np):,}",
        flush=True,
    )
    print(
        f"Total observations evaluated: {len(y_np):,}",
        flush=True,
    )
    print(
        f"Trainable parameters: {number_parameters:,}",
        flush=True,
    )

    regularization = (
        (1.0 - args.dropout)
        / (2.0 * len(train_index_np))
    )

    synchronize_device(device)
    start_time = time.perf_counter()

    train_model(
        model=model,
        locations=locations,
        x=x,
        y=y,
        train_index=train_index,
        epochs=args.epochs,
        learning_rate=args.learning_rate,
        noise_variance=args.noise_variance,
        weight_penalty=regularization,
        bias_penalty=regularization,
        print_every=args.print_every,
    )

    moments = posterior_moments(
        model=model,
        locations=locations,
        x=x,
        y=y,
        train_index=train_index,
        posterior_samples=args.posterior_samples,
    )

    synchronize_device(device)

    runtime_minutes = (
        time.perf_counter() - start_time
    ) / 60.0

    del model
    del locations
    del x
    del y
    del train_index

    clear_device_cache(device)

    return moments, runtime_minutes


# =====================================================================
# File output
# =====================================================================

def write_csv_rows(
    filename: Path,
    rows: list[dict],
) -> None:
    """Write dictionaries to a CSV file."""
    if not rows:
        raise ValueError("No output rows were supplied.")

    filename.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with filename.open("w", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=list(rows[0].keys()),
        )
        writer.writeheader()
        writer.writerows(rows)


# =====================================================================
# Arguments
# =====================================================================

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--data",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--result-dir",
        type=Path,
        default=Path("austin_results"),
    )

    parser.add_argument(
        "--folds",
        type=int,
        default=10,
    )

    parser.add_argument(
        "--hidden-width",
        type=int,
        default=32,
    )

    parser.add_argument(
        "--dropout",
        type=float,
        default=0.10,
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=1000,
    )

    parser.add_argument(
        "--posterior-samples",
        type=int,
        default=1000,
    )

    parser.add_argument(
        "--learning-rate",
        type=float,
        default=0.001,
    )

    parser.add_argument(
        "--noise-variance",
        type=float,
        default=1.0,
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=647,
    )

    parser.add_argument(
        "--print-every",
        type=int,
        default=100,
    )

    parser.add_argument(
        "--device",
        choices=[
            "auto",
            "cpu",
            "cuda",
            "mps",
        ],
        default="auto",
    )

    return parser.parse_args()


# =====================================================================
# Main analysis
# =====================================================================

def main() -> None:
    args = parse_args()

    if args.folds != 10:
        raise ValueError(
            "The geographic fold construction requires --folds 10."
        )

    if args.posterior_samples < 2:
        raise ValueError(
            "At least two posterior samples are required."
        )

    if not 0.0 <= args.dropout < 1.0:
        raise ValueError(
            "dropout must be between zero and one."
        )

    torch.set_num_threads(1)

    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass

    device = choose_device(
        args.device
    )

    args.result_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    print(f"Using device: {device}", flush=True)

    data = load_clean_data(
        args.data
    )

    n = len(data)

    folds = make_geographic_folds(
        longitude=data["longitude"].to_numpy(),
        latitude=data["latitude"].to_numpy(),
        number_folds=args.folds,
    )

    data["spatial_fold"] = folds + 1

    all_indices = np.arange(
        n,
        dtype=np.int64,
    )

    observed_log_price = data[
        "log_price"
    ].to_numpy(dtype=np.float64)

    cv_prediction = np.full(
        n,
        np.nan,
        dtype=np.float64,
    )

    cv_prediction_sd = np.full(
        n,
        np.nan,
        dtype=np.float64,
    )

    fold_rows = []
    cv_start_time = time.perf_counter()

    # -----------------------------------------------------------------
    # Ten-fold geographic cross-validation
    # -----------------------------------------------------------------
    for fold in range(args.folds):
        print()
        print("=" * 60, flush=True)
        print(
            f"Spatial CV fold {fold + 1}/{args.folds}",
            flush=True,
        )
        print("=" * 60, flush=True)

        test_index = all_indices[
            folds == fold
        ]

        train_index = all_indices[
            folds != fold
        ]

        (
            locations_np,
            x_np,
            y_np,
            y_original,
            transformations,
        ) = prepare_fold_data(
            data=data,
            train_index=train_index,
        )

        moments, runtime_minutes = fit_one_model(
            locations_np=locations_np,
            x_np=x_np,
            y_np=y_np,
            train_index_np=train_index,
            args=args,
            device=device,
            seed=args.seed + fold + 1,
        )

        response_mean = transformations[
            "response_mean"
        ]

        response_sd = transformations[
            "response_standard_deviation"
        ]

        predicted_log_price = (
            response_mean
            + response_sd
            * moments["prediction_mean"]
        )

        prediction_sd_log_price = (
            response_sd
            * np.sqrt(
                moments["prediction_variance"]
            )
        )

        cv_prediction[test_index] = (
            predicted_log_price[test_index]
        )

        cv_prediction_sd[test_index] = (
            prediction_sd_log_price[test_index]
        )

        squared_error = (
            y_original[test_index]
            - predicted_log_price[test_index]
        ) ** 2

        fold_mse = float(
            np.mean(squared_error)
        )

        fold_rows.append(
            {
                "fold": fold + 1,
                "n_train": len(train_index),
                "n_test": len(test_index),
                "mse_log_price": fold_mse,
                "rmse_log_price": float(
                    np.sqrt(fold_mse)
                ),
                "runtime_minutes": runtime_minutes,
            }
        )

        print(
            f"Fold {fold + 1} MSE: {fold_mse:.6f}",
            flush=True,
        )

    if not np.all(np.isfinite(cv_prediction)):
        raise RuntimeError(
            "At least one observation did not receive a CV prediction."
        )

    overall_cv_mse = float(
        np.mean(
            (
                observed_log_price
                - cv_prediction
            ) ** 2
        )
    )

    overall_cv_rmse = float(
        np.sqrt(overall_cv_mse)
    )

    total_cv_runtime = (
        time.perf_counter()
        - cv_start_time
    ) / 60.0

    fold_rows.append(
        {
            "fold": "overall",
            "n_train": "",
            "n_test": n,
            "mse_log_price": overall_cv_mse,
            "rmse_log_price": overall_cv_rmse,
            "runtime_minutes": total_cv_runtime,
        }
    )

    write_csv_rows(
        args.result_dir / "cv_metrics.csv",
        fold_rows,
    )

    cv_output = data[
        [
            "row_id",
            "latitude",
            "longitude",
            "price",
            "log_price",
            "spatial_fold",
        ]
    ].copy()

    cv_output["predicted_log_price"] = (
        cv_prediction
    )

    cv_output["prediction_sd_log_price"] = (
        cv_prediction_sd
    )

    cv_output["squared_error"] = (
        observed_log_price
        - cv_prediction
    ) ** 2

    cv_output["prediction_lower_log_price"] = (
        cv_prediction
        - NORMAL_QUANTILE * cv_prediction_sd
    )

    cv_output["prediction_upper_log_price"] = (
        cv_prediction
        + NORMAL_QUANTILE * cv_prediction_sd
    )

    cv_output.to_csv(
        args.result_dir / "cv_predictions.csv",
        index=False,
    )

    # -----------------------------------------------------------------
    # Final model
    # -----------------------------------------------------------------
    print()
    print("=" * 60, flush=True)
    print(
        "Fitting final model using all observations",
        flush=True,
    )
    print("=" * 60, flush=True)

    full_index = np.arange(
        n,
        dtype=np.int64,
    )

    (
        locations_np,
        x_np,
        y_np,
        _,
        transformations,
    ) = prepare_fold_data(
        data=data,
        train_index=full_index,
    )

    final_moments, final_runtime = fit_one_model(
        locations_np=locations_np,
        x_np=x_np,
        y_np=y_np,
        train_index_np=full_index,
        args=args,
        device=device,
        seed=args.seed + 1000,
    )

    response_mean = transformations[
        "response_mean"
    ]

    response_sd = transformations[
        "response_standard_deviation"
    ]

    # Coefficients are on the log-price scale. Continuous-predictor
    # coefficients represent the effect of a one-SD predictor increase.
    beta_mean = (
        response_sd
        * final_moments["beta_mean"]
    )

    beta_sd = (
        response_sd
        * np.sqrt(
            final_moments["beta_variance"]
        )
    )

    w_mean = (
        response_sd
        * final_moments["w_mean"]
    )

    w_sd = (
        response_sd
        * np.sqrt(
            final_moments["w_variance"]
        )
    )

    intercept_mean = (
        response_mean
        + response_sd
        * final_moments["intercept_mean"]
    )

    intercept_sd = (
        response_sd
        * np.sqrt(
            final_moments["intercept_variance"]
        )
    )

    surface_output = data[
        [
            "row_id",
            "latitude",
            "longitude",
            "price",
            "log_price",
            *PREDICTORS,
        ]
    ].copy()

    for j, predictor in enumerate(PREDICTORS):
        surface_output[
            f"beta_{predictor}_mean"
        ] = beta_mean[:, j]

        surface_output[
            f"beta_{predictor}_sd"
        ] = beta_sd[:, j]

        surface_output[
            f"beta_{predictor}_lower"
        ] = (
            beta_mean[:, j]
            - NORMAL_QUANTILE * beta_sd[:, j]
        )

        surface_output[
            f"beta_{predictor}_upper"
        ] = (
            beta_mean[:, j]
            + NORMAL_QUANTILE * beta_sd[:, j]
        )

    surface_output["w_mean"] = w_mean
    surface_output["w_sd"] = w_sd
    surface_output["w_lower"] = (
        w_mean - NORMAL_QUANTILE * w_sd
    )
    surface_output["w_upper"] = (
        w_mean + NORMAL_QUANTILE * w_sd
    )

    surface_output.to_csv(
        args.result_dir / "coefficient_surfaces.csv",
        index=False,
    )

    intercept_row = {
        "n": n,
        "intercept_mean_log_price": intercept_mean,
        "intercept_sd_log_price": intercept_sd,
        "intercept_lower_log_price": (
            intercept_mean
            - NORMAL_QUANTILE * intercept_sd
        ),
        "intercept_upper_log_price": (
            intercept_mean
            + NORMAL_QUANTILE * intercept_sd
        ),
        "overall_cv_mse_log_price": overall_cv_mse,
        "overall_cv_rmse_log_price": overall_cv_rmse,
        "cv_runtime_minutes": total_cv_runtime,
        "final_model_runtime_minutes": final_runtime,
        "epochs": args.epochs,
        "posterior_samples": args.posterior_samples,
        "hidden_width": args.hidden_width,
        "dropout_probability": args.dropout,
        "device": str(device),
    }

    write_csv_rows(
        args.result_dir / "intercept_summary.csv",
        [intercept_row],
    )

    with (
        args.result_dir / "transformations.json"
    ).open("w") as file:
        json.dump(
            transformations,
            file,
            indent=2,
        )

    print()
    print(f"Overall CV MSE: {overall_cv_mse:.6f}")
    print(f"Overall CV RMSE: {overall_cv_rmse:.6f}")
    print(
        f"Results saved under: {args.result_dir}",
        flush=True,
    )


if __name__ == "__main__":
    main()
