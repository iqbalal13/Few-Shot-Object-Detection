# Optional cell: CCTV Stage-2 cell 52. Disabled during Stage-1 Run All.
if RUN_STAGE2_WORKFLOW:

    # AKTIFKAN EVALUASI CCTV-VAL
    RUN_CCTV_VAL_EVAL = True

    # Final TEST is enabled only after the best checkpoints are selected by CCTV-Val
    assert RUN_CCTV_TEST is True, 'Final CCTV-Test disabled at Step 11 configuration'

    print("CCTV-Val evaluation enabled")
else:
    print('CCTV Stage-2 cell 52' + " skipped (Stage-1-only Run All).")
