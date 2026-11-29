
import json
from pathlib import Path

BASELINE = Path("baseline_results.json")
TRAINING = Path("outputs/metrics/training_metrics.json")
EVALUATION = Path("outputs/metrics/evaluation_metrics.json")

with BASELINE.open(encoding="utf-8-sig") as f:
    baseline = json.load(f)

with TRAINING.open(encoding="utf-8-sig") as f:
    training = json.load(f)

with EVALUATION.open(encoding="utf-8-sig") as f:
    evaluation = json.load(f)

checks = {
    "loss_generator": (
        training["loss_generator"][0],
        baseline["training"]["loss_generator"]
    ),
    "loss_discriminator": (
        training["loss_discriminator"][0],
        baseline["training"]["loss_discriminator"]
    ),
    "generated_pixel_mean": (
        evaluation["generated_pixel_mean"],
        baseline["evaluation"]["generated_pixel_mean"]
    ),
    "generated_pixel_std": (
        evaluation["generated_pixel_std"],
        baseline["evaluation"]["generated_pixel_std"]
    ),
    "mean_discriminator_score": (
        evaluation["mean_discriminator_score"],
        baseline["evaluation"]["mean_discriminator_score"]
    ),
    "std_discriminator_score": (
        evaluation["std_discriminator_score"],
        baseline["evaluation"]["std_discriminator_score"]
    )
}

print("\n===== DCGAN REPRODUCIBILITY REPORT =====")

all_match = True

for name, (actual, expected) in checks.items():
    match = actual == expected
    all_match &= match

    status = "MATCH" if match else "DIFFERENT"

    print(f"{name}: {status}")
    print(f"  Expected: {expected}")
    print(f"  Actual:   {actual}")

print("\n========================================")

if all_match:
    print("RESULT: ALL METRICS MATCH BASELINE")
else:
    print("RESULT: REPRODUCIBILITY DIFFERENCE DETECTED")
