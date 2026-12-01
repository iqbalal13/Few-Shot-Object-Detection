# Optional cell: optional postprocess cell 36. Disabled during Stage-1 Run All.
if RUN_OPTIONAL_STAGE1_POSTPROCESS:
    #save hasil training

    from google.colab import drive
    from pathlib import Path
    import shutil

    # 1. Hubungkan Google Drive
    drive.mount('/content/drive')

    # 2. Lokasi hasil training Meta-DETR
    SOURCE = Path(
        '/content/metadetr_work_freeze3_full_epoch_bs8/outputs/stage1_coco80'
    )

    # 3. Folder penyimpanan permanen
    DEST = Path(
        '/content/drive/MyDrive/MetaDETR_Thesis/Stage1_COCO80_Freeze3_FullEpoch_BS8'
    )
    DEST.mkdir(parents=True, exist_ok=True)

    # 4. File yang perlu diamankan
    files_to_save = [
        'checkpoint.pth',
        'partial_latest.pth',
        'stage1_timebudget_status.json',
        'stage1_console.log',
        'train_steps_metrics.jsonl',
        'results.txt',
    ]

    for filename in files_to_save:
        src = SOURCE / filename

        if src.is_file():
            dst = DEST / filename
            if dst.exists():
                assert dst.stat().st_size == src.stat().st_size, (
                    f'Backup filename collision: {dst}. Refusing overwrite.')
                print(f'ALREADY BACKED UP: {filename}')
            else:
                shutil.copy2(src, dst)
                assert dst.stat().st_size == src.stat().st_size
                print(f'SAVED: {filename}')
        else:
            print(f'NOT FOUND: {filename}')

    # 5. Simpan manifest sampling COCO
    manifest = Path(
        '/content/metadetr_work_freeze3_full_epoch_bs8/source_manifest.json'
    )

    if manifest.is_file():
        manifest_dest = DEST / manifest.name
        if manifest_dest.exists():
            assert manifest_dest.read_bytes() == manifest.read_bytes(), 'Manifest collision on Drive'
        else:
            shutil.copy2(manifest, manifest_dest)
        print('SOURCE MANIFEST BACKUP VERIFIED')

    # 6. Verifikasi
    print('\nFiles in Google Drive:')
    for f in DEST.iterdir():
        print(f.name, f.stat().st_size / (1024**2), 'MB')
else:
    print('optional postprocess cell 36' + " skipped (Stage-1-only Run All).")
