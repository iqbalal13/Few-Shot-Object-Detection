# FINAL STEP — BACK UP CCTV VAL/TEST METRICS, GRAPHS AND TABLES TO DRIVE
# Executes automatically after all three selected best models have been tested.
if RUN_STAGE2_WORKFLOW and RUN_CCTV_TEST:
    from pathlib import Path
    import hashlib
    import json
    import shutil
    import uuid

    final_drive = Path('/content/drive/MyDrive/MetaDETR_Thesis/Stage2_CCTV_Freeze3_FullEpoch_BS8')
    final_drive.mkdir(parents=True, exist_ok=True)
    outputs = WORKSPACE / 'outputs'

    def final_sha256(path):
        hasher = hashlib.sha256()
        with Path(path).open('rb') as stream:
            for part in iter(lambda: stream.read(8 * 1024 * 1024), b''):
                hasher.update(part)
        return hasher.hexdigest()

    def final_backup_verified(src, dst):
        src, dst = Path(src), Path(dst)
        if not src.is_file():
            raise FileNotFoundError('Expected final artifact missing: ' + str(src))
        dst.parent.mkdir(parents=True, exist_ok=True)
        if dst.is_file():
            if (dst.stat().st_size != src.stat().st_size or
                    final_sha256(dst) != final_sha256(src)):
                raise RuntimeError('Existing Drive result differs; refusing overwrite: ' + str(dst))
            print('ALREADY BACKED UP:', dst.relative_to(final_drive))
            return
        tmp = dst.with_name(dst.name + '.verify_' + uuid.uuid4().hex + '.tmp')
        try:
            shutil.copy2(src, tmp)
            if (tmp.stat().st_size != src.stat().st_size or
                    final_sha256(tmp) != final_sha256(src)):
                raise IOError('Final metric backup verification failed: ' + str(src))
            tmp.replace(dst)
        finally:
            if tmp.is_file():
                tmp.unlink()
        print('FINAL BACKUP VERIFIED:', dst.relative_to(final_drive))

    for k in STAGE2_SHOTS:
        src_folder = outputs / f'stage2_cctv_{k}shot'
        for name in ('val_metrics.json', 'test_metrics.json'):
            final_backup_verified(src_folder / name, final_drive / f'{k}shot' / name)

    final_backup_verified(outputs / 'MetaDETR_CCTV_TEST_FINAL_RESULTS.csv',
                          final_drive / 'MetaDETR_CCTV_TEST_FINAL_RESULTS.csv')
    final_backup_verified(outputs / 'MetaDETR_AP50_Val_vs_Test.png',
                          final_drive / 'MetaDETR_AP50_Val_vs_Test.png')

    for folder_name in ('training_curves', 'result_tables'):
        src_folder = outputs / folder_name
        assert src_folder.is_dir(), 'Final results folder missing: ' + str(src_folder)
        for src in sorted(src_folder.iterdir()):
            if src.is_file() and src.suffix.lower() in ('.csv', '.png', '.json'):
                final_backup_verified(src, final_drive / folder_name / src.name)

    print('FULL PIPELINE COMPLETE — COCO80, CCTV 1/3/5, CCTV-Val and CCTV-Test.')
    print('FINAL RESULTS SAVED TO:', final_drive)
else:
    print('Final CCTV backup skipped (Stage2 training or final test disabled).')
