#!/usr/bin/env python3
"""Adaptive piecewise-linear lookup table for approximating a continuous function."""

import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def target_function(x):
    return np.sin(1.0 / x)


def calculate_rmse(model, sample_x, sample_y):
    return float(np.sqrt(np.mean((model.predict(sample_x) - sample_y) ** 2)))


class AdaptiveTable:
    def __init__(self, lower_bound, upper_bound, initial_knots=32, initial_value=0.0, max_points=5000):
        self.knot_x = np.linspace(lower_bound, upper_bound, initial_knots)
        self.knot_y = np.full(initial_knots, initial_value, dtype=float)
        self.knot_age = np.zeros(initial_knots, dtype=int)
        self.max_points = max_points

    def _locate(self, query_x):
        point_count = len(self.knot_x)
        segment_indices = np.clip(np.searchsorted(self.knot_x, query_x, side="right") - 1, 0, point_count - 2)
        interpolation_fractions = (query_x - self.knot_x[segment_indices]) / (self.knot_x[segment_indices + 1] - self.knot_x[segment_indices])
        return segment_indices, np.clip(interpolation_fractions, 0.0, 1.0)

    def predict(self, query_x):
        segment_indices, fractions = self._locate(query_x)
        left_values = self.knot_y[segment_indices]
        right_values = self.knot_y[segment_indices + 1]
        return left_values * (1 - fractions) + right_values * fractions

    def train_step(self, sample_x, sample_y, learning_rate=0.8, epsilon=1e-3):
        """Update knots using the weighted prediction errors of nearby samples."""
        point_count = len(self.knot_x)
        segment_indices, fractions = self._locate(sample_x)
        left_weights = 1 - fractions
        right_weights = fractions
        prediction_errors = self.knot_y[segment_indices] * left_weights + self.knot_y[segment_indices + 1] * right_weights - sample_y
        weighted_error_sums = np.bincount(segment_indices, left_weights * prediction_errors, point_count)
        weighted_error_sums += np.bincount(segment_indices + 1, right_weights * prediction_errors, point_count)
        weight_sums = np.bincount(segment_indices, left_weights, point_count) + np.bincount(segment_indices + 1, right_weights, point_count)
        self.knot_y -= learning_rate * weighted_error_sums / (weight_sums + epsilon)
        return float(np.sqrt(np.mean(prediction_errors**2)))

    def segment_stats(self, sample_x, sample_y):
        segment_count = len(self.knot_x) - 1
        segment_indices, _ = self._locate(sample_x)
        residuals = self.predict(sample_x) - sample_y
        sample_counts = np.bincount(segment_indices, minlength=segment_count)
        segment_rmse = np.sqrt(np.bincount(segment_indices, residuals**2, segment_count) / np.maximum(sample_counts, 1))
        return sample_counts, segment_rmse

    def refine(
        self,
        sample_x,
        sample_y,
        insertion_tolerance,
        max_value_change,
        max_segment_width,
        min_segment_width,
        min_samples,
        rng,
    ):
        self.knot_age += 1
        sample_counts, segment_rmse = self.segment_stats(sample_x, sample_y)
        segment_widths = np.diff(self.knot_x)
        value_changes = np.abs(np.diff(self.knot_y))

        high_residual = (sample_counts >= min_samples) & (segment_rmse > insertion_tolerance)
        steep_or_wide = (value_changes > max_value_change) | (segment_widths > max_segment_width)
        should_refine = high_residual | steep_or_wide
        should_refine &= segment_widths > 4 * min_segment_width
        segment_indices = np.flatnonzero(should_refine)

        available_points = self.max_points - len(self.knot_x)
        if len(segment_indices) > available_points:
            segment_indices = segment_indices[np.argsort(-segment_rmse[segment_indices])[: max(available_points, 0)]]
        if len(segment_indices) == 0:
            return 0

        new_knot_x = self.knot_x[segment_indices] + segment_widths[segment_indices] * rng.uniform(0.3, 0.7, len(segment_indices))
        new_knot_y = np.interp(new_knot_x, self.knot_x, self.knot_y)
        sorted_indices = np.argsort(np.concatenate([self.knot_x, new_knot_x]))

        self.knot_x = np.concatenate([self.knot_x, new_knot_x])[sorted_indices]
        self.knot_y = np.concatenate([self.knot_y, new_knot_y])[sorted_indices]
        new_knot_ages = np.zeros(len(new_knot_x), dtype=int)
        self.knot_age = np.concatenate([self.knot_age, new_knot_ages])[sorted_indices]
        return len(segment_indices)

    def prune(
        self,
        sample_x,
        sample_y,
        removal_tolerance,
        insertion_tolerance,
        grace_period,
        parity,
        min_segment_width,
    ):
        point_count = len(self.knot_x)
        if point_count < 4:
            return 0

        left_x, middle_x, right_x = (self.knot_x[:-2], self.knot_x[1:-1], self.knot_x[2:])
        chord_values = self.knot_y[:-2] + (self.knot_y[2:] - self.knot_y[:-2]) * (middle_x - left_x) / (right_x - left_x)
        chord_deviations = np.abs(self.knot_y[1:-1] - chord_values)
        _, segment_rmse = self.segment_stats(sample_x, sample_y)

        can_remove = (chord_deviations < removal_tolerance) & (segment_rmse[:-1] < 0.5 * insertion_tolerance) & (segment_rmse[1:] < 0.5 * insertion_tolerance)
        can_remove &= self.knot_age[1:-1] >= grace_period
        can_remove &= np.arange(1, point_count - 1) % 2 == parity

        keep_knot = np.ones(point_count, dtype=bool)
        keep_knot[1:-1][can_remove] = False

        close_segments = (np.diff(self.knot_x) < min_segment_width) & (np.abs(np.diff(self.knot_y)) < removal_tolerance)
        right_knot_indices = np.flatnonzero(close_segments) + 1
        right_knot_indices = right_knot_indices[right_knot_indices < point_count - 1]
        keep_knot[right_knot_indices] = False

        removed_count = int((~keep_knot).sum())
        self.knot_x = self.knot_x[keep_knot]
        self.knot_y = self.knot_y[keep_knot]
        self.knot_age = self.knot_age[keep_knot]
        return removed_count


def train_adaptive(
    sample_x,
    sample_y,
    validation_x,
    validation_y,
    rng,
    lower_bound,
    upper_bound,
    max_steps=4000,
    batch_size=20000,
    structure_interval=20,
    pruning_interval=3,
    stop_tolerance=0.02,
    initial_knots=32,
    max_points=5000,
):
    model = AdaptiveTable(lower_bound, upper_bound, initial_knots=initial_knots, max_points=max_points)
    insertion_tolerance = 0.5 * stop_tolerance
    training_history = []
    structure_round = 0

    for step in range(1, max_steps + 1):
        batch_indices = rng.integers(0, len(sample_x), batch_size)
        batch_rmse = model.train_step(sample_x[batch_indices], sample_y[batch_indices])

        if step % structure_interval != 0:
            continue

        structure_round += 1
        validation_rmse = calculate_rmse(model, validation_x, validation_y)
        segment_counts, segment_rmse = model.segment_stats(validation_x, validation_y)
        sufficiently_sampled = segment_counts >= 3
        worst_segment_rmse = (float(segment_rmse[sufficiently_sampled].max()) if sufficiently_sampled.any() else np.inf)
        training_history.append((step, batch_rmse, validation_rmse, len(model.knot_x)))

        if structure_round % 10 == 0:
            print(
                f"  step {step:5d}  batch-rmse {batch_rmse:.4f}  "
                f"val-rmse {validation_rmse:.4f}  "
                f"worst-seg {worst_segment_rmse:.4f}  "
                f"knots {len(model.knot_x)}"
            )

        if worst_segment_rmse < stop_tolerance:
            print(
                f"  stopped at step {step}: worst segment rmse "
                f"{worst_segment_rmse:.4f} < {stop_tolerance}"
            )
            break

        model.refine(sample_x, sample_y, insertion_tolerance, max_value_change=0.25, max_segment_width=0.05, min_segment_width=1e-6, min_samples=3, rng=rng)
        if structure_round % pruning_interval == 0:
            removal_tolerance = 0.1 * stop_tolerance
            parity = structure_round % 2
            model.prune(sample_x, sample_y, removal_tolerance, insertion_tolerance, grace_period=3, parity=parity, min_segment_width=1e-6)

    return model, np.array(training_history), step


def train_fixed_grid(knot_positions, sample_x, sample_y, rng, steps, batch_size=20000):
    model = AdaptiveTable(knot_positions[0], knot_positions[-1], initial_knots=len(knot_positions))
    model.knot_x = np.asarray(knot_positions, dtype=float).copy()

    for _ in range(steps):
        batch_indices = rng.integers(0, len(sample_x), batch_size)
        model.train_step(sample_x[batch_indices], sample_y[batch_indices])
    return model


def main():
    rng = np.random.default_rng(0)
    lower_bound, upper_bound = 0.01, 1.0
    sample_count = 400_000
    validation_count = 50_000
    test_count = 400_000

    sample_x = rng.uniform(lower_bound, upper_bound, sample_count)
    sample_y = target_function(sample_x)
    validation_x = rng.uniform(lower_bound, upper_bound, validation_count)
    validation_y = target_function(validation_x)
    test_x = np.linspace(lower_bound, upper_bound, test_count)
    test_y = target_function(test_x)

    print("Adaptive table:")
    start_time = time.time()
    adaptive_model, training_history, steps_used = train_adaptive(sample_x, sample_y, validation_x, validation_y, rng, lower_bound, upper_bound)
    elapsed_seconds = time.time() - start_time
    knot_count = len(adaptive_model.knot_x)
    test_rmse = calculate_rmse(adaptive_model, test_x, test_y)
    test_max_error = np.max(np.abs(adaptive_model.predict(test_x) - test_y))
    print(f"  -> {knot_count} knots, {steps_used} steps, {elapsed_seconds:.1f}s, test-rmse {test_rmse:.4f}, test-max-err {test_max_error:.3f}")

    print("Baselines with the same number of knots (3x training steps):")
    baseline_models = {}
    knot_grids = [
        ("uniform grid", np.linspace(lower_bound, upper_bound, knot_count)),
        ("log-spaced grid", np.geomspace(lower_bound, upper_bound, knot_count)),
    ]
    for model_name, knot_positions in knot_grids:
        baseline_model = train_fixed_grid(
            knot_positions,
            sample_x,
            sample_y,
            rng,
            steps=3 * steps_used,
        )
        baseline_models[model_name] = baseline_model
        baseline_rmse = calculate_rmse(baseline_model, test_x, test_y)
        baseline_max_error = np.max(np.abs(baseline_model.predict(test_x) - test_y))
        print(f"  {model_name:16s} test-rmse {baseline_rmse:.4f}  max-err {baseline_max_error:.3f}")

    _, axes = plt.subplots(2, 2, figsize=(13, 8))
    zoom_x = np.linspace(0.010, 0.030, 5000)
    axes[0, 0].plot(zoom_x, target_function(zoom_x), "k", lw=1, label="target")
    axes[0, 0].plot(zoom_x, adaptive_model.predict(zoom_x), "r--", lw=1, label=f"adaptive ({knot_count} knots)")
    axes[0, 0].plot(zoom_x, baseline_models["uniform grid"].predict(zoom_x), "b:", lw=1, label="uniform grid")
    axes[0, 0].plot(zoom_x, baseline_models["log-spaced grid"].predict(zoom_x), "g:", lw=1, label="log grid")
    axes[0, 0].set_title("zoom on the hardest region [0.01, 0.03]")
    axes[0, 0].legend(fontsize=8)

    axes[0, 1].semilogx(test_x, target_function(test_x), "k", lw=0.5)
    axes[0, 1].semilogx(test_x, adaptive_model.predict(test_x), "r", lw=0.5)
    axes[0, 1].set_title("full range (log x): target vs adaptive")

    history = np.asarray(training_history)
    axes[1, 0].semilogy(history[:, 0], history[:, 1], label="batch RMSE")
    axes[1, 0].semilogy(history[:, 0], history[:, 2], label="val RMSE")
    axes[1, 0].set_xlabel("step")
    axes[1, 0].legend(loc="upper right")
    knot_axis = axes[1, 0].twinx()
    knot_axis.plot(history[:, 0], history[:, 3], "g", alpha=0.5)
    knot_axis.set_ylabel("knots", color="g")
    axes[1, 0].set_title("training curve")

    axes[1, 1].hist(np.log10(adaptive_model.knot_x), bins=60, color="r", alpha=0.7)
    axes[1, 1].set_xlabel("log10(x) of knot")
    axes[1, 1].set_title("where the knots ended up")

    plt.tight_layout()
    plt.savefig("continuous.png", dpi=110)


if __name__ == "__main__":
    main()
