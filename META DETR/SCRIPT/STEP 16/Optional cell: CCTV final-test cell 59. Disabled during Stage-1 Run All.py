# Optional cell: CCTV final-test cell 59. Disabled during Stage-1 Run All.
if RUN_STAGE2_WORKFLOW and RUN_CCTV_TEST:

    # ============================================================
    # STEP 20C — META-DETR NCAcc & INFERENCE TABLES
    # CCTV VALIDATION VS TESTING
    # 1-SHOT / 3-SHOT / 5-SHOT
    # NO TRAINING / NO INFERENCE
    # ============================================================

    from pathlib import Path
    import json
    import pandas as pd
    import matplotlib.pyplot as plt
    from IPython.display import display

    SHOTS = (1, 3, 5)
    SAVE_DIR = WORKSPACE / "outputs" / "result_tables"
    SAVE_DIR.mkdir(parents=True, exist_ok=True)

    ncacc_rows = []
    inference_rows = []

    # ============================================================
    # 1. READ SAVED METRICS
    # ============================================================

    for shot in SHOTS:

        folder = (
            WORKSPACE / "outputs"
            / f"stage2_cctv_{shot}shot"
        )

        val_file = folder / "val_metrics.json"
        test_file = folder / "test_metrics.json"

        assert val_file.is_file(), f"Missing: {val_file}"
        assert test_file.is_file(), f"Missing: {test_file}"

        val = json.loads(val_file.read_text())
        test = json.loads(test_file.read_text())

        ncacc_rows.append({
            "Few-Shot": f"{shot}-shot",
            "Validation (%)": float(
                val["NCAcc_at_IoU50"]
            ) * 100,
            "Testing (%)": float(
                test["NCAcc_at_IoU50"]
            ) * 100
        })

        inference_rows.append({
            "Few-Shot": f"{shot}-shot",
            "Validation (ms)": float(
                val["latency_ms_mean"]
            ),
            "Testing (ms)": float(
                test["latency_ms_mean"]
            )
        })

    df_ncacc = pd.DataFrame(ncacc_rows).round(2)
    df_inference = pd.DataFrame(inference_rows).round(2)

    # ============================================================
    # 2. DISPLAY SEPARATE TABLES
    # ============================================================

    print("\nTABLE 1 — NCAcc@IoU 0.50 (%)")
    display(df_ncacc)

    print("\nTABLE 2 — INFERENCE TIME (ms/image)")
    display(df_inference)

    # ============================================================
    # 3. EXPORT TABLES TO PNG
    # ============================================================

    def save_table_png(df, title, filename):

        fig, ax = plt.subplots(figsize=(9, 2.8))
        ax.axis("off")
        ax.set_title(
            title,
            fontsize=14,
            fontweight="bold",
            pad=18
        )

        cell_text = [
            [
                str(row.iloc[0]),
                f"{row.iloc[1]:.2f}",
                f"{row.iloc[2]:.2f}"
            ]
            for _, row in df.iterrows()
        ]

        table = ax.table(
            cellText=cell_text,
            colLabels=df.columns.tolist(),
            cellLoc="center",
            loc="center"
        )

        table.auto_set_font_size(False)
        table.set_fontsize(12)
        table.scale(1, 2)

        for (r, c), cell in table.get_celld().items():
            if r == 0:
                cell.set_text_props(weight="bold")

        path = SAVE_DIR / filename

        fig.savefig(
            path,
            dpi=300,
            bbox_inches="tight"
        )

        plt.show()
        plt.close(fig)

        print("Saved:", path)

    save_table_png(
        df_ncacc,
        "Meta-DETR NCAcc@IoU 0.50",
        "MetaDETR_NCAcc_Table.png"
    )

    save_table_png(
        df_inference,
        "Meta-DETR Mean Inference Time",
        "MetaDETR_Inference_Table.png"
    )

    # ============================================================
    # 4. EXPORT CSV
    # ============================================================

    df_ncacc.to_csv(
        SAVE_DIR / "MetaDETR_NCAcc.csv",
        index=False
    )

    df_inference.to_csv(
        SAVE_DIR / "MetaDETR_Inference.csv",
        index=False
    )

    print("\nALL TABLES SAVED")
    print("Directory:", SAVE_DIR)
    print("NO GPU INFERENCE PERFORMED")
else:
    print('CCTV final-test cell 59' + " skipped (Stage-1-only Run All).")
