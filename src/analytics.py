import os
import time
from datetime import datetime
import pandas as pd
import matplotlib.pyplot as plt


class SessionLogger:
    def __init__(self, log_dir="logs"):
        self.log_dir = log_dir
        os.makedirs(self.log_dir, exist_ok=True)
        self.records = []
        self.last_state = None
        self.session_tag = datetime.now().strftime("%Y%m%d_%H%M%S")

    def log_state(self, state_name):
        now = time.time()
        if state_name != self.last_state:
            self.records.append({"timestamp": now, "state": state_name})
            self.last_state = state_name

    def export_report(self):
        if not self.records:
            print("[FocusFlow] No telemetry recorded.")
            return

        # Close out final state duration up to exit timestamp
        self.records.append({"timestamp": time.time(), "state": "SESSION_END"})
        df = pd.DataFrame(self.records)
        df["duration_sec"] = df["timestamp"].shift(-1) - df["timestamp"]
        df = df[df["state"] != "SESSION_END"].dropna()

        if df.empty or df["duration_sec"].sum() < 1.0:
            print("[FocusFlow] Session too short for analytics export.")
            return

        csv_path = os.path.join(self.log_dir, f"session_{self.session_tag}.csv")
        df.to_csv(csv_path, index=False)

        summary = df.groupby("state")["duration_sec"].sum() / 60.0  # Convert to minutes
        colors = {
            "FOCUSED": "#2ecc71",
            "WRITING_NOTES": "#3498db",
            "PHONE_DISTRACTION": "#e74c3c",
            "DROWSY": "#f39c12",
            "AWAY": "#95a5a6",
        }
        bar_colors = [colors.get(s, "#7f8c8d") for s in summary.index]

        plt.figure(figsize=(8, 4.5))
        bars = plt.bar(summary.index, summary.values, color=bar_colors, edgecolor="black")
        plt.title(f"FocusFlow Session Breakdown ({self.session_tag})", fontsize=13, fontweight="bold")
        plt.ylabel("Time Spent (Minutes)")
        plt.grid(axis="y", linestyle="--", alpha=0.5)

        for bar in bars:
            yval = bar.get_height()
            plt.text(bar.get_x() + bar.get_width() / 2.0, yval + 0.02, f"{yval:.2f}m", ha="center", va="bottom")

        plt.tight_layout()
        png_path = os.path.join(self.log_dir, f"report_{self.session_tag}.png")
        plt.savefig(png_path, dpi=150)
        plt.close()

        print(f"\n[FocusFlow] Session CSV saved -> {csv_path}")
        print(f"[FocusFlow] Analytics Chart saved -> {png_path}")
        