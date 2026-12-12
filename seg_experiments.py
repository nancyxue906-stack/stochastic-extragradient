
import argparse
import csv
from dataclasses import dataclass
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


@dataclass
class Game:
    matrix: np.ndarray
    components: np.ndarray
    offsets: np.ndarray
    mu: float
    initial: np.ndarray

    @property
    def lipschitz(self):
        return np.sqrt(self.mu**2 + np.linalg.norm(self.components, ord=2, axis=(1, 2))**2)

    def full(self, z):
        x, y = np.split(z, 2)
        return self.mu * z + np.r_[self.matrix @ y, -self.matrix.T @ x]

    def sampled(self, z, indices, probabilities=None):
        x, y = np.split(z, 2)
        matrices = self.components[indices]
        values = self.mu * z + self.offsets[indices] + np.concatenate(
            (matrices @ y, -(matrices.transpose(0, 2, 1) @ x)), axis=1
        )
        if probabilities is not None:
            values = values / (len(self.components) * probabilities[indices, None])
        return values.mean(axis=0)

    def gap(self, z):
        x, y = np.split(z, 2)
        return np.linalg.norm(self.matrix.T @ x, 1) + np.linalg.norm(self.matrix @ y, 1)


def make_game(seed, n, d, mu, noise, spread):
    rng = np.random.default_rng(seed)
    left, _ = np.linalg.qr(rng.normal(size=(d, d)))
    right, _ = np.linalg.qr(rng.normal(size=(d, d)))
    matrix = (left * np.linspace(0.5, 1.0, d)) @ right.T

    # Opposite perturbations keep the average matrix fixed. For large spread,
    # a few components have a much larger Lipschitz constant than the rest.
    count = max(1, n // 32)
    perturbations = rng.normal(size=(count, d, d))
    perturbations *= spread / np.linalg.norm(
        perturbations, ord=2, axis=(1, 2)
    )[:, None, None]
    components = np.repeat(matrix[None, :, :], n, axis=0)
    components[:count] += perturbations
    components[count:2 * count] -= perturbations

    offsets = rng.normal(size=(n, 2 * d))
    offsets -= offsets.mean(axis=0)
    offsets *= noise / np.sqrt(np.mean(np.sum(offsets**2, axis=1)))
    initial = rng.uniform(-0.75, 0.75, size=2 * d)
    return Game(matrix, components, offsets, mu, initial)


@dataclass(frozen=True)
class Method:
    name: str
    sampling: str
    batch: int = 1
    schedule: str = "constant"


def run(game, method, budget, seed, projected, step_scale):
    n = len(game.components)
    full = method.sampling == "full"
    batch = n if full else method.batch
    iterations = budget // (2 * batch)
    if iterations < 1:
        raise ValueError(f"Budget too small to run {method.name} for one iteration")

    rng = np.random.default_rng(seed)
    lipschitz = game.lipschitz
    probabilities = None
    if method.sampling == "importance":
        probabilities = lipschitz / lipschitz.sum()
    if full:
        smoothness = np.hypot(game.mu, np.linalg.norm(game.matrix, 2))
    elif probabilities is not None:
        smoothness = lipschitz.mean()
    else:
        smoothness = lipschitz.max()

    base = step_scale / smoothness
    if method.schedule == "mirror":
        # Compact-domain, finite-horizon step with a variance-dependent cap.
        noise_sq = np.mean(np.sum(game.offsets**2, axis=1))
        noise_sq += 2 * game.matrix.shape[0] * np.mean(
            np.linalg.norm(game.components - game.matrix, ord=2, axis=(1, 2))**2
        )
        if noise_sq > 0:
            radius = np.sqrt(game.initial.size)
            base = min(base, radius * np.sqrt(batch / (2 * iterations * noise_sq)))
    if method.schedule == "double":
        min_sv = np.linalg.svd(game.matrix, compute_uv=False)[-1]
        decay = 2.0 / (base * min_sv**2 * (1 - (base * smoothness)**2))
        offset = decay / base

    z = game.initial.copy()
    average = np.zeros_like(z)
    total_weight = 0.0
    checkpoints = np.unique(np.geomspace(1, iterations, 180).astype(int))
    checkpoints = set(checkpoints) | {iterations}
    rows = []
    for k in range(iterations):
        a = b = base
        if method.schedule in {"ratio", "ratio_decay"}:
            b = a / 4
        if method.schedule == "ratio_decay" and k >= iterations // 2:
            # Fixed-ratio, two-phase decreasing schedule.
            rate = base * game.mu / (32 if method.sampling == "independent" else 8)
            factor = 2 / (2 + rate * (k - iterations // 2))
            a, b = a * factor, b * factor
        if method.schedule == "double":
            b = decay / (k + offset)
        if full:
            prediction = game.full(z)
        else:
            first = rng.choice(n, size=batch, p=probabilities)
            prediction = game.sampled(z, first, probabilities)

        w = z - a * prediction
        if projected:
            w = np.clip(w, -1, 1)
        if full:
            correction = game.full(w)
        else:
            second = rng.integers(n, size=batch) if method.sampling == "independent" else first
            correction = game.sampled(w, second, probabilities)
        z = z - b * correction
        if projected:
            z = np.clip(z, -1, 1)
            total_weight += b
            average += (b / total_weight) * (w - average)
        if k + 1 in checkpoints:
            error = game.gap(average) if projected else np.dot(z, z)
            if not np.isfinite(error):
                raise FloatingPointError(f"{method.name} became unstable. Try a smaller --step-scale.")
            rows.append((k + 1, 2 * batch * (k + 1), error))
    return np.asarray(rows)


def evaluate(args, panel, methods, mu, noise, spread, projected, writer):
    curves = {}
    games = [make_game(args.seed + rep, args.components, args.dimension, mu, noise, spread)
             for rep in range(args.replicates)]
    for method in methods:
        trials = np.stack([
            run(game, method, args.budget, args.seed + 10000 + rep, projected, args.step_scale)
            for rep, game in enumerate(games)
        ])
        errors = trials[:, :, 2]
        mean = errors.mean(axis=0)
        se = errors.std(axis=0, ddof=1) / np.sqrt(args.replicates)
        iterations, work = trials[0, :, :2].T
        curves[method.name] = (iterations, work, mean, se)
        for t, cost, error, uncertainty in zip(iterations, work, mean, se):
            writer.writerow((panel, method.name, int(t), int(cost), error, uncertainty))
    return curves


def plot(ax, curves, xlabel, ylabel, title, by_iteration=False):
    smallest = np.finfo(float).tiny
    for name, (iterations, work, mean, se) in curves.items():
        x = iterations if by_iteration else work
        line, = ax.loglog(x, np.maximum(mean, smallest), label=name)
        lower = np.maximum(mean - se, 0.1 * np.maximum(mean, smallest))
        ax.fill_between(x, lower, np.maximum(mean + se, smallest),
                        alpha=0.15, color=line.get_color())
    ax.set(xlabel=xlabel, ylabel=ylabel, title=title)
    ax.grid(alpha=0.2)
    ax.legend(fontsize=8)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("seg_results"))
    parser.add_argument("--dimension", type=int, default=8)
    parser.add_argument("--components", type=int, default=256)
    parser.add_argument("--budget", type=int, default=16000)
    parser.add_argument("--replicates", type=int, default=6)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--step-scale", type=float, default=0.5)
    parser.add_argument("--quick", action="store_true", help="Run all panels with a small budget.")
    args = parser.parse_args()
    if args.quick:
        args.dimension, args.components, args.budget, args.replicates = 4, 64, 768, 2
    if (args.dimension < 1 or args.components < 32 or args.budget < 2 * args.components
            or args.replicates < 2 or not 0 < args.step_scale < 1):
        parser.error("Use dimension >= 1, components >= 32, budget >= 2*components, "
                     "replicates >= 2, and 0 < step-scale < 1.")
    args.output.mkdir(parents=True, exist_ok=True)
    work_label = "Component evaluations"
    distance_label = "Mean squared distance"
    with (args.output / "curves.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("panel", "method", "iteration", "component_evaluations", "mean", "se"))

        methods = [Method("Full-gradient EG", "full")]
        for batch in (1, 32):
            methods.extend([
                Method(f"Stochastic Mirror-Prox (B={batch})", "independent", batch, "mirror"),
                Method(f"Same-sample SEG (B={batch})", "same", batch, "mirror"),
            ])
        fig, axes = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)
        for row, noise in enumerate((0.1, 1.0)):
            curves = evaluate(args, f"gap_noise_{noise}", methods, 0, noise, 0.5, True, writer)
            title = f"Averaged gap, solution noise RMS = {noise}"
            plot(axes[row, 0], curves, "Iterations", "Mean saddle gap", title, True)
            plot(axes[row, 1], curves, work_label, "Mean saddle gap", title)
        fig.savefig(args.output / "averaged_gap.png", dpi=180)
        plt.close(fig)

        methods = [
            Method("Full-gradient EG", "full"),
            Method("Independent SEG, equal steps", "independent"),
            Method("Same-sample SEG, equal steps", "same"),
            Method("Double-step-size SEG", "independent", schedule="double"),
        ]
        fig, axes = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)
        for row, spread in enumerate((0.0, 0.5)):
            for column, noise in enumerate((0.0, 1.0)):
                curves = evaluate(args, f"bilinear_spread_{spread}_noise_{noise}",
                                  methods, 0, noise, spread, False, writer)
                plot(axes[row, column], curves, work_label, distance_label,
                     f"Bilinear, matrix spread = {spread}, noise RMS = {noise}")
        fig.savefig(args.output / "bilinear_last_iterate.png", dpi=180)
        plt.close(fig)

        methods = [
            Method("Uniform same-sample, constant", "same", schedule="ratio"),
            Method("Uniform same-sample, decreasing", "same", schedule="ratio_decay"),
            Method("Importance same-sample, constant", "importance", schedule="ratio"),
            Method("Importance same-sample, decreasing", "importance", schedule="ratio_decay"),
            Method("Independent fixed ratio, constant", "independent", schedule="ratio"),
            Method("Independent fixed ratio, decreasing", "independent", schedule="ratio_decay"),
        ]
        fig, axes = plt.subplots(1, 2, figsize=(13, 5), constrained_layout=True)
        for ax, spread in zip(axes, (0.1, 8.0)):
            curves = evaluate(args, f"curved_spread_{spread}", methods,
                              0.5, 0.5, spread, False, writer)
            plot(ax, curves, work_label, distance_label,
                 f"Positive curvature, matrix spread = {spread}")
        fig.savefig(args.output / "sampling_last_iterate.png", dpi=180)
        plt.close(fig)
    print(f"Wrote three figures and curves.csv to {args.output.resolve()}")


if __name__ == "__main__":
    main()
