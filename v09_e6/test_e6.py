"""Small tests run without torch. Dummy learner tests plumbing, never a scientific result."""
import unittest,tempfile
from pathlib import Path
import pandas as pd
import numpy as np
from e6_core import run,partition,NEURAL,BASE,CALIBRATED,guard_trigger,historical_probability,make_batches
from analysis_e6 import analyze,choose_validation
from run_v09 import jobs_for

class DummyLearner:
    def __init__(self,method,seed,device,gamma):
        self.steps=0
    def add(self,*args):self.steps+=1
    def action(self,x,training):return int(x[3]<.4)
    def weights_hash(self):return "a"*64

class TestE6(unittest.TestCase):
    def test_partition(self):
        d=partition()
        self.assertEqual(len(d),2237)
        self.assertTrue(d._candidate_id.is_unique)
    def test_probabilities(self):
        for r in (.01,.2,.5,.9):
            self.assertEqual(historical_probability(0,r),0)
            self.assertEqual(historical_probability(1,r),1)
            self.assertAlmostEqual(historical_probability(.5,r),r)
        self.assertTrue(guard_trigger("fixed",8,32));self.assertFalse(guard_trigger("fixed",9,32))
        self.assertFalse(guard_trigger("capacity",32,32))
    def test_job_counts(self):
        j=list(jobs_for([32,128],30,[i/20 for i in range(21)]))
        self.assertEqual(len(j),9000)
        self.assertEqual(sum(v[0] in NEURAL for v in j),1200)
        self.assertEqual(len(set(j)),len(j))
    def test_real_baseline_endpoints(self):
        d=partition()
        base={m:run((m,0,32,0.,.05,0.),data=d) for m in BASE}
        for m,guard in CALIBRATED.items():
            for p in (0.,1.):
                rows=run((m,0,32,0.,.05,p),data=d)
                if p==0. and guard=="none":
                    self.assertTrue(all(r["selected"]==0 for r in rows));continue
                ctrl="random_fill" if p==1. else f"guard_only_{guard}"
                self.assertEqual([r["action_sha256"] for r in rows],[r["action_sha256"] for r in base[ctrl]])
        # Same validation/test base order despite different epochs, capacity and policy.
        a=run(("random_fill",0,128,0.,.05,0.),data=d)
        self.assertEqual([x["base_order_sha256"] for x in a],[x["base_order_sha256"] for x in base["random_fill"]])
    def test_analysis_mock_neural(self):
        d=partition(); rows=[]
        # This temporary dataset is a plumbing test only; use true CPU replay and dummy learned action.
        for j in jobs_for([32],2,[0.,.5,1.]):
            rows.extend(run(j,epochs=1,data=d,learner_factory=DummyLearner))
        f=pd.DataFrame(rows)
        grid,s,m=choose_validation(f[f.split=="validation"])
        self.assertEqual(len(s),5);self.assertEqual(len(m),10)
        altered=f.copy();altered.loc[altered.split=="test","coverage"]=999
        pd.testing.assert_frame_equal(s,choose_validation(altered[altered.split=="validation"])[1])
        pd.testing.assert_frame_equal(m,choose_validation(altered[altered.split=="validation"])[2])
        with tempfile.TemporaryDirectory() as tmp:
            analyze(f,Path(tmp))
            p=pd.read_csv(Path(tmp)/"paired_primary_tests.csv")
            self.assertEqual(len(p),42) # 14 comparisons * 3 metric families for one capacity
            self.assertEqual(len(pd.read_csv(Path(tmp)/"paired_architecture_tests.csv")),4)
if __name__=="__main__":unittest.main(verbosity=2)
