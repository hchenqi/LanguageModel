#!/usr/bin/env python3
"""Nearest-prototype mapping table for memorisation and structured data."""

import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


class Table:
    """Sorted one-dimensional prototype table with nearest-key lookup."""

    def __init__(self, keys, values):
        sort_indices = np.argsort(keys, kind="stable")
        self.keys = np.asarray(keys, dtype=float)[sort_indices]
        self.values = np.asarray(values, dtype=float)[sort_indices]

    def __len__(self):
        return len(self.keys)

    def nearest_indices(self, query_keys):
        point_count = len(self.keys)
        right_indices = np.clip(np.searchsorted(self.keys, query_keys), 1, point_count - 1)
        left_indices = right_indices - 1
        right_is_closer = self.keys[right_indices] - query_keys < query_keys - self.keys[left_indices]
        return np.where(right_is_closer, right_indices, left_indices)

    def predict(self, query_keys):
        return self.values[self.nearest_indices(query_keys)]

    def sort_by_key(self):
        sort_indices = np.argsort(self.keys, kind="stable")
        self.keys = self.keys[sort_indices]
        self.values = self.values[sort_indices]

    def add(self, new_keys, new_values):
        self.keys = np.concatenate([self.keys, new_keys])
        self.values = np.concatenate([self.values, new_values])
        self.sort_by_key()

    def keep(self, keep_mask):
        self.keys = self.keys[keep_mask]
        self.values = self.values[keep_mask]


def initialize_table(initial_points=16):
    return Table(np.linspace(0, 1, initial_points), np.full(initial_points, 0.5))


def calculate_metrics(table, sample_x, sample_y, tolerance):
    absolute_errors = np.abs(table.predict(sample_x) - sample_y)
    mean_absolute_error = float(absolute_errors.mean())
    max_absolute_error = float(absolute_errors.max())
    recall = float((absolute_errors <= tolerance).mean())
    return mean_absolute_error, max_absolute_error, recall


def train_literal_design(sample_x, sample_y, neighbor_count, settings, rng, reporting_tolerance):
    table = initialize_table()
    sample_count = len(sample_x)
    training_history = []
    stable_rounds = 0
    previous_mean_absolute_error = None

    for step in range(1, settings["steps"] + 1):
        learning_rate = settings["initial_learning_rate"] * settings["learning_rate_decay"] ** step
        batch_indices = rng.integers(0, sample_count, settings["batch_size"])
        batch_x = sample_x[batch_indices]
        batch_y = sample_y[batch_indices]
        point_count = len(table)

        right_indices = np.clip(np.searchsorted(table.keys, batch_x), 1, point_count - 1)
        left_indices = right_indices - 1
        left_distances = np.abs(batch_x - table.keys[left_indices])
        right_distances = np.abs(batch_x - table.keys[right_indices])

        if neighbor_count == 1:
            left_weights = (left_distances <= right_distances).astype(float)
            right_weights = 1 - left_weights
        else:
            total_distances = left_distances + right_distances + 1e-12
            left_weights = right_distances / total_distances
            right_weights = left_distances / total_distances

        weight_sums = np.bincount(left_indices, left_weights, point_count) + np.bincount(right_indices, right_weights, point_count)
        weighted_key_deltas = (
            np.bincount(
                left_indices,
                left_weights * (batch_x - table.keys[left_indices]),
                point_count,
            )
            + np.bincount(
                right_indices,
                right_weights * (batch_x - table.keys[right_indices]),
                point_count,
            )
        )
        weighted_value_deltas = (
            np.bincount(
                left_indices,
                left_weights * (batch_y - table.values[left_indices]),
                point_count,
            )
            + np.bincount(
                right_indices,
                right_weights * (batch_y - table.values[right_indices]),
                point_count,
            )
        )
        table.keys += learning_rate * weighted_key_deltas / (weight_sums + 1.0)
        table.values += learning_rate * weighted_value_deltas / (weight_sums + 1.0)
        table.sort_by_key()

        if step % settings["structure_interval"] != 0:
            continue

        structure_round = step // settings["structure_interval"]
        point_count = len(table)
        owner_indices = table.nearest_indices(sample_x)
        assigned_sample_counts = np.bincount(owner_indices, minlength=point_count)
        mean_values = np.bincount(owner_indices, sample_y, point_count) / np.maximum(assigned_sample_counts, 1)
        value_variances = np.bincount(owner_indices, (sample_y - mean_values[owner_indices]) ** 2, point_count) / np.maximum(assigned_sample_counts, 1)
        split_indices = np.flatnonzero(
            (assigned_sample_counts >= 2)
            & (value_variances > settings["split_variance"])
        )

        available_split_slots = (settings["max_points"] - point_count) // settings["extra_points_per_split"]
        if len(split_indices) > available_split_slots:
            split_indices = rng.choice(split_indices, max(available_split_slots, 0), replace=False)

        if len(split_indices):
            left_gaps = np.r_[np.inf, np.diff(table.keys)]
            right_gaps = np.r_[np.diff(table.keys), np.inf]
            half_widths = 0.5 * np.minimum(left_gaps, right_gaps)[split_indices]
            random_offsets = rng.uniform(-1, 1, (len(split_indices), settings["extra_points_per_split"]))
            new_keys = (table.keys[split_indices, None] + random_offsets * half_widths[:, None]).ravel()
            new_values = np.repeat(table.values[split_indices], settings["extra_points_per_split"])
            table.add(new_keys, new_values)

        merged_count = 0
        if structure_round % settings["merge_interval"] == 0 and len(table) > 3:
            close_neighbors = (np.diff(table.keys) < settings["merge_key_tolerance"]) & (np.abs(np.diff(table.values)) < settings["merge_value_tolerance"])
            merge_indices = np.flatnonzero(close_neighbors & (np.arange(len(table) - 1) % 2 == structure_round % 2))
            if len(merge_indices):
                table.keys[merge_indices] = 0.5 * (table.keys[merge_indices] + table.keys[merge_indices + 1])
                table.values[merge_indices] = 0.5 * (table.values[merge_indices] + table.values[merge_indices + 1])
                keep_mask = np.ones(len(table), dtype=bool)
                keep_mask[merge_indices + 1] = False
                table.keep(keep_mask)
                merged_count = len(merge_indices)

        mean_absolute_error, _, recall = calculate_metrics(table, sample_x, sample_y, reporting_tolerance)
        training_history.append((step, len(table), mean_absolute_error, recall))
        has_stabilized = (
            len(split_indices) == 0
            and merged_count == 0
            and previous_mean_absolute_error is not None
            and abs(mean_absolute_error - previous_mean_absolute_error) < 1e-4
        )
        stable_rounds = stable_rounds + 1 if has_stabilized else 0
        previous_mean_absolute_error = mean_absolute_error
        if stable_rounds >= settings["patience"]:
            break

    return table, np.array(training_history), step


def prune_redundant_points(table, sample_x, sample_y, tolerance, parity):
    point_count = len(table)
    if point_count < 4:
        return 0

    owner_indices = table.nearest_indices(sample_x)
    left_indices = np.clip(owner_indices - 1, 0, point_count - 1)
    right_indices = np.clip(owner_indices + 1, 0, point_count - 1)
    use_left_neighbor = (np.abs(sample_x - table.keys[left_indices]) <= np.abs(sample_x - table.keys[right_indices])) | (owner_indices == point_count - 1)
    alternative_indices = np.where(use_left_neighbor, left_indices, right_indices)

    worst_errors = np.zeros(point_count)
    np.maximum.at(worst_errors, owner_indices, np.abs(sample_y - table.values[alternative_indices]))
    can_remove = (worst_errors <= tolerance) & (np.arange(point_count) % 2 == parity)
    can_remove[0] = can_remove[-1] = False
    table.keep(~can_remove)
    return int(can_remove.sum())


def train_improved_design(sample_x, sample_y, settings, rng, reporting_tolerance):
    table = initialize_table()
    sample_count = len(sample_x)
    prediction_tolerance = settings["prediction_tolerance"]
    training_history = []
    stable_rounds = 0

    for step in range(1, settings["steps"] + 1):
        learning_rate = settings["initial_learning_rate"] * settings["learning_rate_decay"] ** step
        batch_indices = rng.integers(0, sample_count, settings["batch_size"])
        batch_x = sample_x[batch_indices]
        batch_y = sample_y[batch_indices]
        point_count = len(table)
        owner_indices = table.nearest_indices(batch_x)
        prediction_errors = batch_y - table.values[owner_indices]
        is_novel = np.abs(prediction_errors) > prediction_tolerance
        is_acceptable = ~is_novel

        if is_acceptable.any():
            assigned_counts = np.bincount(owner_indices[is_acceptable], minlength=point_count)
            key_updates = np.bincount(
                owner_indices[is_acceptable],
                batch_x[is_acceptable] - table.keys[owner_indices[is_acceptable]],
                point_count,
            )
            value_updates = np.bincount(owner_indices[is_acceptable], prediction_errors[is_acceptable], point_count)
            table.keys += learning_rate * key_updates / (assigned_counts + 1.0)
            table.values += learning_rate * value_updates / (assigned_counts + 1.0)

        novel_sample_indices = np.flatnonzero(is_novel)
        if len(novel_sample_indices):
            error_order = np.lexsort((-np.abs(prediction_errors[novel_sample_indices]), owner_indices[novel_sample_indices]))
            novel_sample_indices = novel_sample_indices[error_order]
            first_sample_per_cell = np.r_[
                True,
                owner_indices[novel_sample_indices][1:]
                != owner_indices[novel_sample_indices][:-1],
            ]
            novel_sample_indices = novel_sample_indices[first_sample_per_cell]

            duplicates_existing_key = (
                np.abs(
                    batch_x[novel_sample_indices]
                    - table.keys[owner_indices[novel_sample_indices]]
                )
                < settings["minimum_key_separation"]
            )
            duplicate_sample_indices = novel_sample_indices[duplicates_existing_key]
            table.values[owner_indices[duplicate_sample_indices]] = batch_y[duplicate_sample_indices]

            insertion_indices = rng.permutation(novel_sample_indices[~duplicates_existing_key])[: max(settings["max_points"] - point_count, 0)]
            if len(insertion_indices):
                table.add(batch_x[insertion_indices], batch_y[insertion_indices])

        table.sort_by_key()

        if step % settings["structure_interval"] != 0:
            continue

        structure_round = step // settings["structure_interval"]
        removed_count = prune_redundant_points(
            table,
            sample_x,
            sample_y,
            settings["removal_tolerance"],
            structure_round % 2,
        )
        mean_absolute_error, max_absolute_error, recall = calculate_metrics(table, sample_x, sample_y, reporting_tolerance)
        training_history.append((step, len(table), mean_absolute_error, recall))
        point_count_changed = len(training_history) > 1 and training_history[-1][1] != training_history[-2][1]
        structure_changed = removed_count > 0 or point_count_changed
        meets_tolerance = max_absolute_error <= prediction_tolerance or len(table) >= settings["max_points"]
        stable_rounds = stable_rounds + 1 if meets_tolerance and not structure_changed else 0
        if stable_rounds >= settings["patience"]:
            break

    return table, np.array(training_history), step


def main():
    rng = np.random.default_rng(0)
    sample_count = 3000
    recall_tolerance = 0.01

    sample_x = rng.uniform(0, 1, sample_count)
    assert len(np.unique(sample_x)) == sample_count
    sample_y = rng.uniform(0, 1, sample_count)

    literal_settings = {
        "steps": 2000,
        "batch_size": 512,
        "initial_learning_rate": 0.5,
        "learning_rate_decay": 0.997,
        "structure_interval": 10,
        "split_variance": 1e-4,
        "extra_points_per_split": 2,
        "max_points": 2 * sample_count,
        "merge_interval": 3,
        "merge_key_tolerance": 0.25 / sample_count,
        "merge_value_tolerance": 0.02,
        "patience": 5,
    }
    improved_settings = {
        "steps": 600,
        "batch_size": 1024,
        "initial_learning_rate": 0.3,
        "learning_rate_decay": 0.97,
        "structure_interval": 5,
        "prediction_tolerance": recall_tolerance,
        "removal_tolerance": 0.9 * recall_tolerance,
        "max_points": 2 * sample_count,
        "minimum_key_separation": 1e-12,
        "patience": 3,
    }

    print(f"E1  random memorisation, N={sample_count}, recall tolerance {recall_tolerance}")
    print(f"{'variant':26s} {'points':>7s} {'MAE':>8s} {'max err':>8s} {'recall':>7s} {'steps':>6s} {'time':>6s}")
    e1_histories = {}
    e1_variants = [
        ("A  literal (k=2)", lambda: train_literal_design(sample_x, sample_y, 2, literal_settings, rng, recall_tolerance)),
        ("A  winner-only (k=1)", lambda: train_literal_design(sample_x, sample_y, 1, literal_settings, rng, recall_tolerance)),
        ("B  improved", lambda: train_improved_design(sample_x, sample_y, improved_settings, rng, recall_tolerance)),
    ]
    for variant_name, train_variant in e1_variants:
        start_time = time.time()
        table, history, steps_used = train_variant()
        elapsed_seconds = time.time() - start_time
        mean_absolute_error, max_absolute_error, recall = calculate_metrics(table, sample_x, sample_y, recall_tolerance)
        print(
            f"{variant_name:26s} {len(table):7d} {mean_absolute_error:8.4f} "
            f"{max_absolute_error:8.3f} {recall:7.3f} {steps_used:6d} "
            f"{elapsed_seconds:5.1f}s"
        )
        e1_histories[variant_name] = history

    plateau_count = 40
    structured_sample_count = 20000
    noise_standard_deviation = 0.02
    breakpoints = np.sort(rng.uniform(0, 1, plateau_count - 1))
    plateau_values = rng.uniform(0, 1, plateau_count)

    def step_function(query_x):
        return plateau_values[np.searchsorted(breakpoints, query_x)]

    structured_x = rng.uniform(0, 1, structured_sample_count)
    structured_y = step_function(structured_x) + rng.normal(0, noise_standard_deviation, structured_sample_count)
    test_grid = np.linspace(0, 1, 200_000)
    literal_structured_settings = {
        **literal_settings,
        "max_points": 3000,
        "split_variance": 0.05**2,
        "merge_key_tolerance": 0.01,
        "merge_value_tolerance": 0.08,
        "steps": 1500,
    }
    improved_structured_settings = {
        **improved_settings,
        "prediction_tolerance": 0.1,
        "removal_tolerance": 0.09,
        "max_points": 3000,
    }

    e2_description = (
        f"\nE2  noisy piecewise-constant target ({plateau_count} plateaus, "
        f"noise {noise_standard_deviation}, N={structured_sample_count}); "
        f"ideal ~{plateau_count} points"
    )
    print(e2_description)
    print(f"{'variant':26s} {'points':>7s} {'train MAE':>10s} {'test RMSE':>10s} {'steps':>6s}")
    structured_fits = {}
    e2_variants = [
        ("A  literal (k=2)", lambda: train_literal_design(structured_x, structured_y, 2, literal_structured_settings, rng, 0.1)),
        ("B  improved", lambda: train_improved_design(structured_x, structured_y, improved_structured_settings, rng, 0.1)),
    ]
    for variant_name, train_variant in e2_variants:
        table, _, steps_used = train_variant()
        train_mae = calculate_metrics(table, structured_x, structured_y, 0.1)[0]
        test_rmse = float(np.sqrt(np.mean((table.predict(test_grid) - step_function(test_grid)) ** 2)))
        print(
            f"{variant_name:26s} {len(table):7d} {train_mae:10.4f} "
            f"{test_rmse:10.4f} {steps_used:6d}"
        )
        structured_fits[variant_name] = table

    print(
        f"\nE3  capacity sweep, B on random data (N={sample_count}) -- "
        "no structure to exploit, so memory is the limit"
    )
    print(
        f"{'cap (fraction of N)':>20s} {'points':>7s} {'recall':>7s} "
        f"{'MAE':>7s} {'(chance MAE of 1/3 on the rest)':>34s}"
    )
    capacity_results = []
    for capacity_fraction in (0.25, 0.5, 0.75, 1.0):
        capacity_settings = {
            **improved_settings,
            "max_points": int(capacity_fraction * sample_count),
            "steps": 800,
        }
        table, _, _ = train_improved_design(sample_x, sample_y, capacity_settings, rng, recall_tolerance)
        mean_absolute_error, _, recall = calculate_metrics(table, sample_x, sample_y, recall_tolerance)
        capacity_results.append((capacity_fraction, recall, mean_absolute_error))
        chance_mean_absolute_error = (1 - recall) / 3
        print(
            f"{capacity_fraction:20.2f} {len(table):7d} {recall:7.3f} "
            f"{mean_absolute_error:7.4f} {chance_mean_absolute_error:34.4f}"
        )

    _, axes = plt.subplots(2, 2, figsize=(13, 8))
    for variant_name, history in e1_histories.items():
        axes[0, 0].semilogy(history[:, 0], np.maximum(history[:, 2], 1e-5), label=variant_name)
        axes[0, 1].plot(history[:, 0], history[:, 1], label=variant_name)
    axes[0, 0].set_title("E1 random memorisation: mean abs error")
    axes[0, 0].set_xlabel("step")
    axes[0, 0].legend(fontsize=8)
    axes[0, 1].axhline(sample_count, color="k", ls=":", lw=1)
    axes[0, 1].set_title("E1: number of points (dotted = N)")
    axes[0, 1].set_xlabel("step")

    plot_grid = test_grid[::40]
    axes[1, 0].plot(plot_grid, step_function(plot_grid), "k", lw=2, label="true")
    fit_colors = {
        "A  literal (k=2)": "tab:blue",
        "B  improved": "tab:red",
    }
    for variant_name, table in structured_fits.items():
        axes[1, 0].plot(plot_grid, table.predict(plot_grid), color=fit_colors[variant_name], lw=1, label=f"{variant_name} ({len(table)} pts)")
    axes[1, 0].set_title("E2 noisy step function")
    axes[1, 0].legend(fontsize=8)

    capacity_array = np.array(capacity_results)
    axes[1, 1].plot(capacity_array[:, 0], capacity_array[:, 1], "o-", label="exact recall")
    axes[1, 1].plot([0, 1], [0, 1], "k:", label="y = capacity")
    axes[1, 1].set_xlabel("memory cap / N")
    axes[1, 1].set_title("E3 capacity vs recall (random data)")
    axes[1, 1].legend()

    plt.tight_layout()
    plt.savefig("discrete.png", dpi=110)


if __name__ == "__main__":
    main()
