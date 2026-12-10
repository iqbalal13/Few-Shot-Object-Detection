%%writefile tests/test_fast_downloader.py
import tempfile, unittest
from pathlib import Path
from unittest.mock import patch
import cv2
import numpy as np
from sape_da import data

class TestFastDownloader(unittest.TestCase):
    def test_cached_jpeg_is_complete(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / 'one.jpg'
            a = np.zeros((64,64,3), dtype=np.uint8)
            ok, encoded = cv2.imencode('.jpg', a)
            self.assertTrue(ok)
            p.write_bytes(encoded.tobytes())
            self.assertTrue(data._coco_cached_jpeg_complete(p, min_bytes=100))
            p.write_bytes(encoded.tobytes()[:-2])
            self.assertFalse(data._coco_cached_jpeg_complete(p, min_bytes=100))

    def test_full_cache_requires_no_network(self):
        with tempfile.TemporaryDirectory() as d:
            a = np.random.default_rng(42).integers(0,256,size=(96,96,3),dtype=np.uint8)
            ok,encoded = cv2.imencode('.jpg', a)
            self.assertTrue(ok)
            p = Path(d) / '000000000001.jpg'
            p.write_bytes(encoded.tobytes())
            manifest={'images':[{'file_name':p.name,
               'coco_url':'https://images.cocodataset.org/train2017/'+p.name}]}
            with patch.object(data,'_coco_fast_download_one',side_effect=AssertionError('Unexpected network')):
                r=data.download_images_from_manifest(manifest,d,workers=16)
            self.assertEqual(r['total'],1)
            self.assertEqual(r['new'],0)
            self.assertEqual(r['cached'],1)

    def test_parallel_resume_does_not_redownload_cached_files(self):
        with tempfile.TemporaryDirectory() as d:
            a = np.random.default_rng(42).integers(0,256,size=(96,96,3),dtype=np.uint8)
            ok,encoded = cv2.imencode('.jpg', a)
            self.assertTrue(ok)
            names=[f'{x:012}.jpg' for x in range(5)]
            (Path(d)/names[0]).write_bytes(encoded.tobytes())
            manifest={'images':[{'file_name':name,
                'coco_url':'https://images.cocodataset.org/train2017/'+name} for name in names]}
            calls=[]
            def fake_download(url,dest,retries=2):
                calls.append(Path(dest).name)
                Path(dest).write_bytes(encoded.tobytes())
                return dest
            with patch.object(data,'_coco_fast_download_one',side_effect=fake_download):
                r=data.download_images_from_manifest(manifest,d,workers=3,report_every=2)
            self.assertEqual(r['total'],5)
            self.assertEqual(r['cached'],1)
            self.assertEqual(r['new'],4)
            self.assertEqual(sorted(calls),sorted(names[1:]))
            self.assertEqual(len(list(Path(d).glob('*.jpg'))),5)

if __name__=='__main__': unittest.main()
