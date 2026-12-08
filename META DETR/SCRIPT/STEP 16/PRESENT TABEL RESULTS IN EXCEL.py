import json
import pandas as pd
from pathlib import Path
from IPython.display import display

RESULTS_DIR = Path(
    "/content/drive/MyDrive/MetaDETR_Thesis/"
    "Stage2_CCTV_Freeze3_FullEpoch_BS8"
)

results = []

for shot in [1, 3, 5]:
    file = RESULTS_DIR / f"{shot}shot/test_metrics.json"

    with open(file, "r") as f:
        metrics = json.load(f)

    results.append({
        "Few-Shot": f"{shot}-Shot",
        "mAP@0.50 (%)": round(metrics["AP50"] * 100, 2),
        "NCAcc (%)": round(metrics["NCAcc_at_IoU50"] * 100, 2),
        "Inference Time (ms/image)": round(
            metrics["latency_ms_mean"], 2
        )
    })

df = pd.DataFrame(results)

print("META-DETR — CCTV TESTING RESULTS")
display(df)
