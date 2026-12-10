%%writefile tests/test_download.py
import unittest, tempfile, hashlib, zipfile, io, json
from pathlib import Path
from unittest.mock import patch
import numpy as np, cv2, requests
from sape_da import data

class Reply:
    def __init__(self,url,b):self.url=url; self.b=b
    def raise_for_status(self):return None
    def __enter__(self):return self
    def __exit__(self,*a):return None
    def iter_content(self,n):
        for i in range(0,len(self.b),n):yield self.b[i:i+n]

class DownloaderTests(unittest.TestCase):
    def test_annotation_https_error_then_checksum_valid_mirror(self):
        # Mock original SSL failure and mirror returning exactly the real
        # annotation *format*. Patch digest to the synthetic fixture digest.
        mem=io.BytesIO()
        with zipfile.ZipFile(mem,'w',compression=zipfile.ZIP_STORED) as z:
            z.writestr('annotations/instances_train2017.json','{"images":[],"annotations":[]}')
            z.writestr('annotations/instances_val2017.json','{"images":[],"annotations":[]}')
            z.writestr('padding.bin',np.random.default_rng(42).integers(0,256,size=5_100_000,dtype=np.uint8).tobytes())
        contents=mem.getvalue()
        digest=hashlib.sha256(contents).hexdigest()
        hosts=[]
        def fake_get(u,**kwargs):
            hosts.append(u)
            if 'images.cocodataset.org' in u and 'storage.googleapis.com' not in u:
                raise requests.exceptions.SSLError('hostname mismatch')
            if 'storage.googleapis.com' in u:
                raise requests.exceptions.HTTPError('404')
            return Reply(u,contents)
        with tempfile.TemporaryDirectory() as root, patch.object(data,'ANNOTATIONS_SHA256',digest), patch('sape_da.data.requests.get',side_effect=fake_get):
            a,b=data.download_official_annotations(root)
            self.assertTrue(a.is_file() and b.is_file())
            self.assertEqual(data._hash(Path(root)/'annotations_trainval2017.zip'),digest)
            self.assertTrue(any('huggingface.co' in u for u in hosts))
            # cache file is verified and no network re-download
            a2,b2=data.download_official_annotations(root)
            self.assertEqual(len(hosts),3)
    def test_images_probe_once_and_retry_official_http(self):
        im=np.random.default_rng(0).integers(0,255,size=(96,96,3),dtype=np.uint8)
        ok,encoded=cv2.imencode('.jpg',im)
        self.assertTrue(ok and len(encoded)>1024)
        hosts=[]
        def fake_get(u,**kwargs):
            hosts.append(u)
            if u.startswith('https://images.cocodataset.org'):
                raise requests.exceptions.SSLError('hostname mismatch')
            if u.startswith('https://storage.googleapis.com'):
                raise requests.exceptions.HTTPError('not found')
            return Reply(u,encoded.tobytes())
        manifest={'images':[{'file_name':f'{x:012}.jpg','coco_url':f'https://images.cocodataset.org/train2017/{x:012}.jpg'} for x in (9,10,11)]}
        def fake_session_get(_session, u, **kwargs):
            return fake_get(u, **kwargs)
        with tempfile.TemporaryDirectory() as root,patch('sape_da.data.requests.Session.get', autospec=True, side_effect=fake_session_get):
            data.download_images_from_manifest(manifest,root,workers=2)
            self.assertEqual(len(list(Path(root).glob('*.jpg'))),3)
            self.assertEqual(sum('https://images.cocodataset.org' in u for u in hosts),1)
            self.assertEqual(sum('https://storage.googleapis.com' in u for u in hosts),1)
            data.download_images_from_manifest(manifest,root,workers=2)
            self.assertEqual(len(hosts),5)

if __name__=='__main__':unittest.main()
