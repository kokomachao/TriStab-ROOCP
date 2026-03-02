import csv
import os


def save_errors_to_csv(filepath, n_list, mean_list, log10_list=None, time_elapsed=0.0):
    """
    Save per-dimension results to CSV.

    Columns:
      - N
      - Mean_Error: probabilistic mean error (paper eq. (36))
      - Log10_MeanError
      - Execution_Time_Total_s (written only in the first row)
    """
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    if log10_list is None:
        import math
        log10_list = [math.log10(float(m) + 1e-300) for m in mean_list]

    with open(filepath, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["N", "Mean_Error", "Log10_MeanError", "Execution_Time_Total_s"])
        for i, (n, mean_err, log_err) in enumerate(zip(n_list, mean_list, log10_list)):
            t_str = f"{time_elapsed:.4f}" if i == 0 else ""
            writer.writerow([n, f"{mean_err:.16e}", f"{log_err:.16e}", t_str])
    print(f"  💾 Data saved to: {filepath}")
