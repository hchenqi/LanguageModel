# 1-D Mapping Examples

These standalone NumPy examples explore scalar `x -> y` mappings without a neural network:

- [continuous.py](continuous.py) implements an adaptive piecewise-linear table.
- [discrete.py](discrete.py) implements a nearest-prototype table.

Together, they illustrate two complementary approaches:

1. **Continuous mapping:** allocate more resolution where a function changes rapidly.
2. **Discrete mapping:** retain prototypes for exact or tolerance-bounded recall.

## Requirements

- Python
- NumPy
- Matplotlib

Install the dependencies:

```powershell
pip install numpy matplotlib
```

## Run the Examples

From the repository root:

```powershell
Set-Location mapping/example
python continuous.py
python discrete.py
```

The scripts use fixed random seeds and write their figures in the current working directory:

- `continuous.png`
- `discrete.png`

The scripts currently write these files relative to the process working directory, so run them from the repository root as shown above.

## Continuous Mapping

The adaptive interpolation example approximates:

```text
y = sin(1 / x),  x in [0.01, 1]
```

The table starts with 32 evenly spaced knots `(x, y)` and predicts values by linear interpolation between the two knots bracketing the input.

### Training

At each batch step:

1. Predict each sample using its bracketing knots.
2. Update both knot values according to the prediction error and interpolation weight.
3. Periodically refine the table structure.

Refinement adds knots where the sampled error is high, the segment is wide, or the mapped values change steeply. Pruning removes a knot when it lies close to the interpolation chord and the surrounding segments are already accurate. New knots receive a short grace period to prevent them from being removed immediately after insertion.

Stopping is based on the worst sufficiently sampled validation segment, rather than only global RMSE. This avoids overlooking large errors in the rapidly oscillating region near `x = 0.01`.

The adaptive table is compared with uniform and log-spaced grids that contain the same number of knots. The fixed grids receive three times as many training steps.

### Results

| Model | Knots | Test RMSE | Maximum error |
|---|---:|---:|---:|
| Adaptive | 456 | 0.0021 | 0.044 |
| Uniform grid | 456 | 0.093 | 1.17 |
| Log-spaced grid | 456 | 0.0018 | 0.101 |

The adaptive table discovers a non-uniform resolution without being initialized with a log grid. A uniform grid would require roughly 30,000 knots to approach comparable accuracy; this is an estimate, not a measured run.

A separate pruning check reduced an over-resolved 3,000-knot table to 797 knots with RMSE `0.0008`.

![Continuous mapping: fit, training curves, and knot distribution](continuous.png)

### Scope

This approach is intended for one-dimensional interpolation. Neighbor interpolation becomes harder in higher dimensions, and noisy targets require enough samples per segment to avoid fitting noise.

## Discrete Mapping

The discrete example stores sorted `(x, y)` prototypes. At inference time, it returns the value associated with the nearest `x`; it does not interpolate.

Two training designs are compared:

### Literal design

- Updates the two nearest prototypes, or only the winning prototype in the `k=1` ablation.
- Splits prototypes whose assigned samples have high value variance.
- Merges adjacent prototypes when their `x` and `y` values are close.

### Improved design

- Uses winner-take-all updates.
- Nudges a prototype toward a sample only when the prediction is outside tolerance.
- Stores an unexpected sample as a new prototype.
- Removes a prototype only when its neighbors already predict the samples in that cell within tolerance.
- Inserts at most one sample per prototype cell in a batch.
- Prunes alternate points so adjacent prototypes are not removed together.

### Experiments

#### E1: Random memorization

`3,000` unique random `x` values map to random `y` values. The recall tolerance is `0.01`.

| Variant | Points | Mean absolute error | Maximum error | Recall within 0.01 | Steps |
|---|---:|---:|---:|---:|---:|
| Literal, `k=2` | 4,535 | 0.0046 | 0.47 | 92.0% | 2,000; not stabilized |
| Literal, winner-only (`k=1`) | 4,676 | 0.0004 | 0.24 | 99.6% | 440 |
| Improved | 2,958 | 0.0001 | 0.008 | 100% | 100 |

Random labels provide little structure to compress, so recall requires roughly one prototype per sample. Updating several neighbors blends unrelated values; storing an unexpected sample directly is more effective.

#### E2: Noisy step function

The target contains 40 plateaus and 20,000 noisy samples with noise standard deviation `0.02`.

| Variant | Points | Test RMSE |
|---|---:|---:|
| Literal, `k=2` | 190 | 0.089 |
| Improved | 92 | 0.023 |

The improved design is close to the noise floor and uses about half the points of the literal design.

#### E3: Memory-capacity sweep

On random data, exact recall tracks the available memory closely:

| Capacity | Recall |
|---|---:|
| 25% of `N` | 26% |
| 50% of `N` | 51% |
| 75% of `N` | 76% |
| 100% of `N` | 100% |

With random labels, remaining samples have approximately chance-level error.

![Discrete mapping: memorization, point counts, step-function fit, and memory capacity](discrete.png)

### Scope

The one-dimensional implementation uses a sorted array for nearest-key lookup. Higher-dimensional applications require a suitable nearest-neighbor index and a separate safe-pruning strategy.
