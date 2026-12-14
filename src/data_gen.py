import os
import numpy as np
import pandas as pd


def generate_lab_dataset(n_samples: int = 1200, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    lab_number = rng.integers(1, 9, size=n_samples)
    complexity = rng.integers(1, 6, size=n_samples)
    attempts = rng.choice([1, 2, 3, 4], size=n_samples, p=[0.55, 0.25, 0.13, 0.07])
    lines_of_code = rng.integers(50, 601, size=n_samples)
    professor_strictness = rng.choice([1, 2, 3], size=n_samples, p=[0.3, 0.45, 0.25])
    is_end_of_semester = rng.choice([0, 1], size=n_samples, p=[0.65, 0.35])

    base_time = 4.0
    duration = (
        base_time
        + lab_number * 1.1
        + complexity * 2.1
        + (attempts - 1) * 2.8
        + (lines_of_code / 100.0) * 1.4
        + professor_strictness * 2.2
        + is_end_of_semester * 2.5
        + rng.normal(0, 1.8, size=n_samples)
    )

    duration = np.clip(np.round(duration, 1), 3.0, 45.0)

    df = pd.DataFrame(
        {
            "lab_number": lab_number,
            "complexity": complexity,
            "attempts": attempts,
            "lines_of_code": lines_of_code,
            "professor_strictness": professor_strictness,
            "is_end_of_semester": is_end_of_semester,
            "duration_minutes": duration,
        }
    )

    os.makedirs("data", exist_ok=True)
    df.to_csv("data/lab_history.csv", index=False)
    return df


if __name__ == "__main__":
    df = generate_lab_dataset()
    print(f"Dataset generated: {len(df)} rows saved to data/lab_history.csv")
