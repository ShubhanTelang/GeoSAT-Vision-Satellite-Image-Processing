"""Tests do not require Flask nor Gemini network access."""
import unittest
import numpy as np
from mission_engine import create_spatial_evidence, make_analytics, rank_mission, MISSIONS, render_mission_overlay, csv_for_mission
from processor import LAND_COVER_COLORS

CLASSES=list(LAND_COVER_COLORS)

class MissionEngineTests(unittest.TestCase):
    def setUp(self):
        # 80 x 80 synthetic segmentation exercising four classes and transitions.
        labels=np.ones((80,80),dtype=np.uint8)
        labels[:, :20]=0
        labels[10:50, 21:45]=2
        labels[60:75, 45:75]=3
        labels[:5,:]=4
        self.labels=labels
        self.evidence=create_spatial_evidence(labels,CLASSES)

    def test_grid_and_composition(self):
        self.assertEqual(len(self.evidence['tiles']),64)
        self.assertEqual(sum(t['pixel_count'] for t in self.evidence['tiles']),6400)
        for t in self.evidence['tiles']:
            self.assertAlmostEqual(sum(t['shares'].values()),100,delta=.05)

    def test_mission_rankings(self):
        for mission in MISSIONS:
            with self.subTest(mission=mission):
                plan=rank_mission(self.evidence,mission,[50,30,20],4)
                self.assertEqual(plan['selected_count'],min(4,plan['eligible_count']))
                self.assertTrue(all(p['score']>=0 for p in plan['shortlist']))
                self.assertEqual(plan['shortlist'],sorted(plan['shortlist'],key=lambda t:(-t['score'],-t['usable_share_pct'],t['id'])))

    def test_distinct_sensitivity_and_zero_weights(self):
        a=rank_mission(self.evidence,'urban_canopy',[95,3,2],4)
        b=rank_mission(self.evidence,'urban_canopy',[5,85,10],4)
        self.assertNotEqual(a['normalized_weights'],b['normalized_weights'])
        with self.assertRaises(ValueError):rank_mission(self.evidence,'urban_canopy',[0,0,0],4)

    def test_export_and_preview(self):
        plan=rank_mission(self.evidence,'water_buffer',[55,30,15],3)
        rgb=np.zeros((80,80,3),dtype=np.uint8)
        img=render_mission_overlay(rgb,self.evidence,plan['ranked'],plan['shortlist'])
        self.assertEqual(img.shape,(80,80,3))
        data=csv_for_mission(plan,{'filename':'fake.png'})
        self.assertIn('FIELD SCREENING ONLY',data)
        self.assertIn('cell',data.lower())

    def test_analytics_profiles(self):
        percentages={k:0 for k in CLASSES}
        out=make_analytics(self.evidence,percentages)
        self.assertEqual(len(out['profiles']),8)
        self.assertEqual(len(out['tiles']),64)

if __name__=='__main__':unittest.main()
