"""
Week 02 Practical Assignment: Mathematics & Statistics for Machine Learning
Study-time statistics, vector operations, correlation, and gradient descent.
"""
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
OUT.mkdir(exist_ok=True)

study_hours = np.array([1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0], dtype=float)
quiz_marks = np.array([42, 48, 55, 62, 68, 74, 81, 88], dtype=float)

def describe(values):
    return {
        "mean": float(np.mean(values)),
        "median": float(np.median(values)),
        "population_variance": float(np.var(values, ddof=0)),
        "sample_variance": float(np.var(values, ddof=1)),
        "population_std": float(np.std(values, ddof=0)),
        "sample_std": float(np.std(values, ddof=1)),
    }

def gradient_descent(x, y, learning_rate, iterations=1000):
    """Fit y = slope*x + intercept using batch gradient descent and MSE."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    x_scaled = (x - x.mean()) / x.std()
    y_scaled = (y - y.mean()) / y.std()
    slope, intercept = 0.0, 0.0
    losses = []
    n = len(x_scaled)
    for _ in range(iterations):
        prediction = slope * x_scaled + intercept
        error = prediction - y_scaled
        losses.append(float(np.mean(error ** 2)))
        slope_gradient = (2 / n) * np.dot(error, x_scaled)
        intercept_gradient = (2 / n) * np.sum(error)
        slope -= learning_rate * slope_gradient
        intercept -= learning_rate * intercept_gradient
    final_loss = float(np.mean((slope * x_scaled + intercept - y_scaled) ** 2))
    return slope, intercept, losses, final_loss

def safe_correlation(a, b):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if np.std(a) == 0 or np.std(b) == 0:
        return None
    return float(np.corrcoef(a, b)[0, 1])

def main():
    lines = []
    lines.append("WEEK 02 — STUDY-TIME STATISTICS")
    lines.append(f"Study hours: {study_hours.tolist()}")
    lines.append(f"Quiz marks:  {quiz_marks.tolist()}")
    lines.append("\nStudy-hours descriptive statistics:")
    stats = describe(study_hours)
    for key, value in stats.items():
        lines.append(f"  {key}: {value:.4f}")
    lines.append("\nPaired-vector calculations:")
    lines.append(f"  dot product (hours · marks): {np.dot(study_hours, quiz_marks):.4f}")
    lines.append(f"  population covariance: {np.cov(study_hours, quiz_marks, ddof=0)[0, 1]:.4f}")
    lines.append(f"  Pearson correlation: {safe_correlation(study_hours, quiz_marks):.4f}")
    lines.append("\nSmall-vector dot product:")
    lines.append(f"  [1, 2, 3] · [4, 5, 6] = {np.dot([1,2,3], [4,5,6]):.4f}")

    lines.append("\nGradient descent (standardized inputs and target; 1000 iterations):")
    gd_results = {}
    plt.figure(figsize=(8, 5))
    for rate in (0.01, 0.1):
        slope, intercept, losses, final_loss = gradient_descent(study_hours, quiz_marks, rate)
        gd_results[rate] = (slope, intercept, losses, final_loss)
        lines.append(f"  learning rate {rate}: final MSE = {final_loss:.8f}")
        plt.plot(range(1, len(losses) + 1), losses, label=f"learning rate = {rate}")
    plt.title("Gradient Descent: Loss vs Iteration")
    plt.xlabel("Iteration")
    plt.ylabel("Mean Squared Error")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUT / "loss_vs_iteration.png", dpi=160)
    plt.close()

    outlier_hours = study_hours.copy()
    outlier_hours[-1] = 25.0
    original = describe(study_hours)
    changed = describe(outlier_hours)
    lines.append("\nOutlier experiment (replace 5.0 hours with 25.0 hours):")
    lines.append(f"  original mean = {original['mean']:.4f}; outlier mean = {changed['mean']:.4f}")
    lines.append(f"  original median = {original['median']:.4f}; outlier median = {changed['median']:.4f}")
    lines.append(f"  original population variance = {original['population_variance']:.4f}; outlier population variance = {changed['population_variance']:.4f}")

    constant = np.array([5, 5, 5, 5, 5, 5, 5, 5], dtype=float)
    lines.append("\nConstant-vector test:")
    lines.append(f"  values = {constant.tolist()}")
    lines.append(f"  standard deviation = {np.std(constant):.4f}")
    lines.append(f"  correlation with quiz marks = {safe_correlation(constant, quiz_marks)} (undefined because one vector has zero standard deviation)")

    lines.append("\nInterpretation:")
    lines.append("  The synthetic paired data show a strong positive association between study hours and quiz marks.")
    lines.append("  This is correlation, not proof that extra study time alone caused higher marks.")
    lines.append("  Replacing 5 with 25 hours pulls the mean upward and greatly increases variance, while the median changes little.")
    lines.append("  Both learning rates reduce loss; the larger rate converges faster here without diverging.")
    lines.append("  A constant vector has zero standard deviation, so Pearson correlation is undefined; the code returns None rather than dividing by zero.")
    lines.append("\nVariance convention: population variance uses ddof=0; sample variance uses ddof=1.")
    output = "\n".join(lines)
    (OUT / "actual_output.txt").write_text(output + "\n", encoding="utf-8")
    print(output)

if __name__ == "__main__":
    main()
