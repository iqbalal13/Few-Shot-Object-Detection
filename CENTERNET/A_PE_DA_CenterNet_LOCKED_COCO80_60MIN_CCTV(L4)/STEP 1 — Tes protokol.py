%%writefile tests/test_locked_protocol.py
import json
import tempfile
import unittest
from pathlib import Path
import numpy as np
import torch
from sape_da.data import OFFICIAL_COCO80_IDS,build_multiclass_targets
from sape_da.model import CenterNetResDCN101, SAPEDACenterNet, decode_coco80, decode_detections
from sape_da.shared import source_classwise_quota,coverage_first_order,shared_cctv_support,resolve_support_ids
from sape_da.evaluate import ncacc_iou50
from sape_da.cctv_io import _person_from_yolo


class TestLockedProtocol(unittest.TestCase):
    def test_official_categories(self):
        self.assertEqual(len(OFFICIAL_COCO80_IDS),80)
        self.assertEqual(len(set(OFFICIAL_COCO80_IDS)),80)
        self.assertEqual(OFFICIAL_COCO80_IDS[0],1)

    def test_actual_80ch_head(self):
        model=CenterNetResDCN101()
        self.assertEqual(model.hm[-1].out_channels,80)
        self.assertEqual(model.wh[-1].out_channels,2)
        self.assertEqual(model.reg[-1].out_channels,2)

    def test_phase_trainability(self):
        m=SAPEDACenterNet()
        n=m.freeze_phase('source')
        self.assertGreater(n,119236)
        self.assertTrue(m.base.hm[-1].weight.requires_grad)
        self.assertFalse(m.base.layer4[0].conv1.weight.requires_grad)
        n=m.freeze_phase('target')
        self.assertEqual(n,128)
        self.assertFalse(m.base.hm[-1].weight.requires_grad)
        self.assertFalse(m.fusion.eta.requires_grad)

    def test_multiclass_targets_with_person_and_class79(self):
        tar=build_multiclass_targets(np.array([[10,10,30,50],[40,20,90,70]],dtype=float),[0,79],
                     width=128,height=96)
        self.assertEqual(tuple(tar['hm'].shape),(80,24,32))
        self.assertEqual(int((tar['hm'][0]==1).sum()),1)
        self.assertEqual(int((tar['hm'][79]==1).sum()),1)
        self.assertEqual(int(tar['mask'].sum()),2)
        self.assertEqual(float(tar['hm'][10].max()),0.)

    def test_decode_all_classes(self):
        hm=torch.full((1,80,4,4),-14.)
        hm[0,0,1,1]=14.;hm[0,79,2,2]=12.
        outs={'hm':hm,'wh':torch.ones(1,2,4,4)*2,
              'reg':torch.zeros(1,2,4,4)}
        det=decode_coco80(outs,16,16,score_threshold=.9,k=5)[0]
        self.assertEqual(det.shape[1],6)
        self.assertEqual(set(det[:,5].to(torch.int).tolist()),{0,79})
        person=decode_detections(outs,16,16,score_threshold=.9,k=5)[0]
        self.assertEqual(len(person),1)

    def test_meta_sampling_equal_reproduction(self):
        cats=[{'id':c,'name':f'c{c}'} for c in OFFICIAL_COCO80_IDS]
        images=[{'id':i} for i in range(1,9501)]
        anns=[]
        for i in range(1,9501):
            anns.append({'image_id':i,'category_id':1,'area':25.,'iscrowd':0,'bbox':[0,0,5,5]})
            if i%7==0:
                anns.append({'image_id':i,'category_id':OFFICIAL_COCO80_IDS[i%80],
                             'area':35.,'iscrowd':0,'bbox':[0,0,5,7]})
        # Guarantee quota eligibility for 80 categories
        for idx,cid in enumerate(OFFICIAL_COCO80_IDS):
            for iid in range(1+idx*100,1+(idx+1)*100):
                anns.append({'image_id':iid,'category_id':cid,'area':25.,'iscrowd':0,'bbox':[0,0,5,5]})
        coco={'images':images,'categories':cats,'annotations':anns}
        ids,summary=source_classwise_quota(coco,seed=42)
        self.assertEqual(len(ids),8000)
        self.assertEqual(len(set(ids)),8000)
        self.assertEqual(summary['person_image_count'],8000)
        order,cover=coverage_first_order(self._write_json(coco),ids)
        self.assertEqual(set(ids),set(order))
        self.assertEqual(cover['category_count'],80)
        seen=set()
        for iid in order[:cover['coverage_prefix_images']]:
            seen.update(int(a['category_id']) for a in anns if int(a['image_id'])==iid)
        self.assertEqual(len(seen),80)

    def _write_json(self, obj):
        tmp=Path(tempfile.mkdtemp())/'test.json';tmp.write_text(json.dumps(obj));return tmp

    def test_cctv_support_nested_by_filename(self):
        raw={'categories':[{'id':1,'name':'person'}],
             'images':[{'id':i,'file_name':f'{i:06d}_cctv_frame_{i}.jpg'} for i in range(1,8)],
             'annotations':[{'image_id':i,'category_id':1,'bbox':[0,0,10,10]} for i in range(1,8)]}
        j=self._write_json(raw);out=j.parent/'supports.json'
        shared_cctv_support(j,out,seed=42)
        manifest=json.loads(out.read_text())
        a=manifest['shots']
        self.assertEqual(set(a['1']),set(a['3'][:1]))
        self.assertEqual(set(a['3']),set(a['5'][:3]))
        self.assertEqual(len(resolve_support_ids(j,out,5)),5)
        self.assertTrue(all(not n[:6].isdigit() for n in a['5']))

    def test_yolo_example(self):
        val='''0 0.441706 0.557387 0.16288 0.813322
0 0.178288 0.567476 0.138407 0.627618
0 0.794932 0.634641 0.110242 0.710579
0 0.375223 0.281194 0.0386587 0.109238
0 0.136695 0.323848 0.0279454 0.111555'''
        p=Path(tempfile.mkdtemp())/'frame.txt';p.write_text(val)
        boxes=_person_from_yolo(p,1600,900,0)
        self.assertEqual(len(boxes),5)
        self.assertTrue(all(b[2]>0 and b[3]>0 for b in boxes))

    def test_ncacc_fixed_formula(self):
        class Mini:
            def getAnnIds(self,imgIds=None,catIds=None,iscrowd=False):return [1]
            def loadAnns(self,ids):return [{'bbox':[0,0,10,10]}]
        results=[{'image_id':7,'category_id':1,'score':.8,'bbox':[0,0,10,10]},
                 {'image_id':7,'category_id':1,'score':.7,'bbox':[40,40,10,10]}]
        r=ncacc_iou50(Mini(),[7],1,results,.5)
        self.assertEqual((r['TP'],r['FP'],r['FN']),(1,1,0))
        self.assertAlmostEqual(r['NCAcc50'],.5)

if __name__=='__main__':unittest.main()
