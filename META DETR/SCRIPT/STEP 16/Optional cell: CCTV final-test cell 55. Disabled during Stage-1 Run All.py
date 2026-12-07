# Optional cell: CCTV final-test cell 55. Disabled during Stage-1 Run All.
if RUN_STAGE2_WORKFLOW and RUN_CCTV_TEST:

    # ============================================================
    # STEP 19 — G6 FINAL CCTV-TEST EVALUATION
    # META-DETR 1 / 3 / 5-SHOT
    #
    # METRICS:
    # - mAP@0.50
    # - NCAcc@IoU 0.50
    # - Precision & Recall
    # - Inference Time (ms/image)
    # - TP / FP / FN
    #
    # NO RETRAINING
    # USE BEST CHECKPOINT FROM CCTV-VAL
    # ============================================================

    from pathlib import Path
    import json
    import io
    import contextlib
    import pandas as pd
    import torch

    from metadetr_pipeline.evaluation import evaluate_cctv_test

    # ============================================================
    # 1. ENABLE FINAL TEST
    # ============================================================

    # Explicit test permission is controlled from Step 11 (default False).
    assert RUN_CCTV_TEST is True, "Set RUN_CCTV_TEST=True ONLY after final model selection"

    SHOTS = (1, 3, 5)

    assert G3_READY, "Stage 1 checkpoint belum approved"
    assert torch.cuda.is_available(), "CUDA GPU tidak tersedia"

    print("=" * 65)
    print("META-DETR — FINAL CCTV-TEST")
    print("DEVICE:", torch.cuda.get_device_name(0))
    print("SHOTS:", SHOTS)
    print("EVALUATION: AP50, NCAcc, Precision, Recall, Latency")
    print("=" * 65)

    # ============================================================
    # 2. TEST EACH FEW-SHOT CONFIGURATION
    # ============================================================

    results = []

    for shot in SHOTS:

        print(f"\n{'=' * 65}")
        print(f"STARTING {shot}-SHOT FINAL EVALUATION")
        print("=" * 65, flush=True)

        output_dir = (
            WORKSPACE / "outputs" /
            f"stage2_cctv_{shot}shot"
        )

        best_checkpoint = output_dir / "best.pth"
        val_metrics_path = output_dir / "val_metrics.json"
        test_metrics_path = output_dir / "test_metrics.json"

        assert best_checkpoint.is_file(), (
            f"Best checkpoint missing: {best_checkpoint}"
        )

        assert val_metrics_path.is_file(), (
            f"CCTV-Val belum dievaluasi: {val_metrics_path}"
        )

        # --------------------------------------------------------
        # 3. RUN TEST ONLY IF RESULTS DO NOT ALREADY EXIST
        # --------------------------------------------------------

        if test_metrics_path.is_file():

            print(
                "Existing final test metrics found. "
                "Loading saved results.",
                flush=True
            )

            metrics = json.loads(
                test_metrics_path.read_text(encoding="utf-8")
            )

            assert metrics["split"] == "test"
            assert metrics["shot_images"] == shot
            assert Path(metrics["checkpoint"]).resolve() == (
                best_checkpoint.resolve()
            )

        else:

            print(
                f"Running Meta-DETR inference on CCTV-Test "
                f"({shot}-shot)...",
                flush=True
            )

            # Suppress full COCO AP table.
            # Only print requested metrics below.
            evaluation_log = io.StringIO()

            with contextlib.redirect_stdout(evaluation_log):

                metrics = evaluate_cctv_test(
                    ROOT,
                    WORKSPACE,
                    CCTV_ROOT,
                    best_checkpoint,
                    shot,
                    seed=SEED
                )

            assert test_metrics_path.is_file(), (
                "Evaluation finished but metrics file missing"
            )

        # --------------------------------------------------------
        # 4. EXTRACT METRICS
        # --------------------------------------------------------

        ap50 = float(metrics["AP50"])
        ncacc = float(metrics["NCAcc_at_IoU50"])

        tp = int(metrics["TP"])
        fp = int(metrics["FP"])
        fn = int(metrics["FN"])

        precision = (
            tp / (tp + fp)
            if (tp + fp) > 0 else 0.0
        )

        recall = (
            tp / (tp + fn)
            if (tp + fn) > 0 else 0.0
        )

        latency_mean = metrics["latency_ms_mean"]
        latency_median = metrics["latency_ms_median"]

        assert latency_mean is not None, (
            "Inference latency missing"
        )

        # --------------------------------------------------------
        # 5. DISPLAY PER-SHOT RESULTS
        # --------------------------------------------------------

        print(f"\nRESULTS — {shot}-SHOT")
        print("-" * 45)

        print(f"Test Images       : {metrics['num_images']}")
        print(f"mAP@0.50          : {ap50 * 100:.2f}%")
        print(f"NCAcc@IoU0.50     : {ncacc * 100:.2f}%")
        print(f"Precision         : {precision * 100:.2f}%")
        print(f"Recall            : {recall * 100:.2f}%")

        print(f"Inference Mean    : {latency_mean:.2f} ms/image")
        print(f"Inference Median  : {latency_median:.2f} ms/image")

        print(f"True Positives    : {tp}")
        print(f"False Positives   : {fp}")
        print(f"False Negatives   : {fn}")

        print(f"STATUS            : PASS", flush=True)

        results.append({
            "Shot": f"{shot}-shot",
            "Images": metrics["num_images"],
            "mAP@0.50 (%)": round(ap50 * 100, 2),
            "NCAcc (%)": round(ncacc * 100, 2),
            "Precision (%)": round(precision * 100, 2),
            "Recall (%)": round(recall * 100, 2),
            "Inference Mean (ms)": round(latency_mean, 2),
            "Inference Median (ms)": round(latency_median, 2),
            "TP": tp,
            "FP": fp,
            "FN": fn
        })

        torch.cuda.empty_cache()

    # ============================================================
    # 6. FINAL COMPARISON TABLE
    # ============================================================

    df_results = pd.DataFrame(results)

    print("\n" + "=" * 65)
    print("META-DETR — FINAL CCTV-TEST COMPARISON")
    print("=" * 65)

    display(df_results)

    # ============================================================
    # 7. SAVE SUMMARY CSV
    # ============================================================

    summary_path = (
        WORKSPACE / "outputs" /
        "MetaDETR_CCTV_TEST_FINAL_RESULTS.csv"
    )

    df_results.to_csv(summary_path, index=False)

    print("\nFINAL RESULTS SAVED")
    print("CSV:", summary_path)

    print("\n" + "=" * 65)
    print("G6 FINAL CCTV-TEST EVALUATION COMPLETED")
    print("ALL 1 / 3 / 5-SHOT RESULTS AVAILABLE")
    print("=" * 65)
else:
    print('CCTV final-test cell 55' + " skipped (Stage-1-only Run All).")
