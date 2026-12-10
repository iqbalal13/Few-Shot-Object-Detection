%%writefile tests/test_cctv_io.py
import tempfile, unittest, json
from pathlib import Path
from PIL import Image
from sape_da.cctv_io import prepare_all_cctv, prepare_cctv_split

class TestCCTVMountPreparation(unittest.TestCase):
    def _basic_folders(self,root):
        for split in ['TRAIN','VALIDATION','TESTING']:
            (root/split/'IMAGE').mkdir(parents=True)
            (root/split/'LABEL').mkdir(parents=True)
    def test_yolo_converts_to_coco(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)/'GAMBAR CCTV'; self._basic_folders(root)
            for ix,split in enumerate(['TRAIN','VALIDATION','TESTING']):
                Image.new('RGB',(100,80),color=(ix*40,0,0)).save(root/split/'IMAGE'/f'im{ix}.png')
                (root/split/'LABEL'/f'im{ix}.txt').write_text('0 0.50 0.50 0.40 0.25\n')
            result=prepare_all_cctv(root,Path(tmp)/'work',yolo_person_class_id=0)
            data=json.loads(Path(result['test']['annotation_json']).read_text())
            self.assertEqual(len(data['annotations']),1)
            self.assertEqual(data['categories'][0]['name'],'person')
            self.assertEqual(data['annotations'][0]['bbox'],[30.0,30.0,40.0,20.0])
    def test_coco_json_converts_to_one_class(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)/'GAMBAR CCTV'; self._basic_folders(root)
            im=root/'TRAIN'/'IMAGE'/'abc.jpg'; Image.new('RGB',(150,100)).save(im)
            coco={'images':[{'id':12,'file_name':'abc.jpg','width':150,'height':100}],
                  'annotations':[{'id':3,'image_id':12,'category_id':7,'bbox':[30,20,45,60],'iscrowd':0}],
                  'categories':[{'id':7,'name':'person'}]}
            (root/'TRAIN'/'LABEL'/'instances_default.json').write_text(json.dumps(coco))
            result=prepare_cctv_split(root,Path(tmp)/'work','train')
            self.assertEqual(result['person_instances'],1)
    def test_missing_yolo_label_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)/'GAMBAR CCTV'; self._basic_folders(root)
            Image.new('RGB',(100,80)).save(root/'TRAIN'/'IMAGE'/'im.png')
            (root/'TRAIN'/'LABEL'/'other.txt').write_text('0 0.5 0.5 0.2 0.2\n')
            with self.assertRaises(ValueError):
                prepare_cctv_split(root,Path(tmp)/'work','train')
    def test_real_user_yolo_txt_five_person_boxes(self):
        """Actual five YOLO annotations supplied for one CCTV snapshot (2048x1152).
        Validate class 0, 5 boxes, pixel conversion, and pairing by filename stem.
        """
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)/'GAMBAR CCTV'; self._basic_folders(root)
            image_name='00M07S_1706342407_frame_0.jpg'
            Image.new('RGB',(2048,1152)).save(root/'TRAIN'/'IMAGE'/image_name)
            (root/'TRAIN'/'LABEL'/'00M07S_1706342407_frame_0.txt').write_text(
                "0 0.441706 0.557387 0.16288 0.813322\n"
                "0 0.178288 0.567476 0.138407 0.627618\n"
                "0 0.794932 0.634641 0.110242 0.710579\n"
                "0 0.375223 0.281194 0.0386587 0.109238\n"
                "0 0.136695 0.323848 0.0279454 0.111555\n")
            result=prepare_cctv_split(root,Path(tmp)/'work','train',yolo_person_class_id=0)
            self.assertEqual(result['format'],'yolo')
            self.assertEqual(result['images'],1)
            self.assertEqual(result['person_instances'],5)
            coco=json.loads(Path(result['annotation_json']).read_text())
            self.assertEqual(len(coco['annotations']),5)
            for a in coco['annotations']:
                self.assertEqual(a['category_id'],1)
                self.assertTrue(all(v >= 0 for v in a['bbox']))
            x,y,w,h = coco['annotations'][0]['bbox']
            self.assertAlmostEqual(x,(0.441706-0.16288/2)*2048,places=3)
            self.assertAlmostEqual(y,(0.557387-0.813322/2)*1152,places=3)
            self.assertAlmostEqual(w,0.16288*2048,places=3)
            self.assertAlmostEqual(h,0.813322*1152,places=3)

    def test_non_normalized_yolo_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)/'GAMBAR CCTV'; self._basic_folders(root)
            Image.new('RGB',(100,80)).save(root/'TRAIN'/'IMAGE'/'im.png')
            (root/'TRAIN'/'LABEL'/'im.txt').write_text('0 50 40 20 20\n')
            with self.assertRaises(ValueError):
                prepare_cctv_split(root,Path(tmp)/'work','train')

if __name__=='__main__': unittest.main()
