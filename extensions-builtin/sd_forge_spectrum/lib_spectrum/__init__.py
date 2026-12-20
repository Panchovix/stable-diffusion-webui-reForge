"""Spectrum Integrated, adapted from Haoming02/sd-webui-forge-classic (neo)."""
import math

FIELDS = ("spec_w", "spec_m", "spec_lam", "spec_window_size", "spec_flex_window", "spec_warmup_steps", "spec_stop_caching_step")
# Minimum, maximum, step, default, label and description, in the Neo API order.
CONTROLS = (
    (0.0, 1.0, .05, .25, "Prediction Weighting", "Balance the latest change (0) against the fitted trend (1)."),
    (1, 8, 1, 6, "Polynomial Degree", "Lower degrees favor smoother predictions."),
    (0.0, 2.0, .05, .5, "Regularization", "Higher values reduce overfitting."),
    (1, 10, 1, 2, "Cache Window", "Run the model every N evaluations during prediction."),
    (0.0, 2.0, .05, 0.0, "Window Growth", "Increase the window after each full evaluation."),
    (0, 20, 1, 6, "Warmup Steps", "Run the model before predicting. The first evaluation always runs."),
    (0.0, 1.0, .05, .9, "Stop Caching Step", "Run the model for the final part of each pass."),
)


def parameters(values):
    if not isinstance(values, (list, tuple)) or len(values) != len(CONTROLS):
        raise ValueError("Spectrum needs seven numeric settings.")
    result = []
    for v, (lo, hi, step, default, label, _) in zip(values, CONTROLS):
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or not lo <= v <= hi or (step == 1 and int(v) != v):
            raise ValueError(f"Invalid Spectrum {label}. Expected {lo} to {hi}.")
        result.append(int(v) if step == 1 else float(v))
    return result
