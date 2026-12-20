"""Reduced functional integration, not a performance benchmark. Run from project root."""
from dataclasses import replace

import torch

import config as c
import data as d
import engine as e
import report


def main():
    torch.set_num_threads(1)
    p=replace(c.PROFILES['smoke'],name='integration',n_train=2,n_val=1,n_test=1,n_ood=1,n_normal=2,n_seeds=1,epochs=1,window=8,stride=32,batch_size=64,d_model=8,d_node=8,n_heads=2,n_layers=1,coverage=(4,),memory_cap=200,shots=(1,),bootstrap=20,hgb_iter=3)
    s,sc=d.build_dataset(p,workers=1)
    ex=e.Experiment(c.RunConfig(p,device='cpu',models=('STRATA',),amp=False),s,sc)
    ex.stage_main()
    ex.stage_ablation()
    ex.stage_zeroday()
    report.revision_tables(p.name)
    print('INTEGRATION PASS')

if __name__ == '__main__':
    main()
