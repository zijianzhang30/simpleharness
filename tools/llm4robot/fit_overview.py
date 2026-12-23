"""Fit the R5 overview from sensor-only data. No simulator or task imports."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from simpleharness.adapters.llm4robot.r5_calibration import calibrate, quality


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('sweep',type=Path)
    parser.add_argument('meshes',type=Path)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    cam,stats,issues=calibrate(args.sweep,args.meshes)
    passed=quality(stats)
    data=dict(schema='r5-overview-v1', width=cam.width,height=cam.height,
              intrinsics=cam.intrinsics.tolist(),camera_to_world=cam.camera_to_world.tolist(),
              stats=stats,skipped=issues,accepted=passed)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open('x') as f:
        json.dump(data,f,indent=2,allow_nan=False)
    for arm in ('right','left'):
        for split in ('fit','check'):
            group=[s for s in stats if s['split']==split and s['arm']==arm]
            print(arm,split,len(group),'frames',np.round([np.median([s[k] for s in group])
                  for k in ('surface_median_mm','surface_p90_mm','within_2mm')],4))
    print('skipped',issues)
    if not passed:
        raise SystemExit('Independent surface checks failed')


if __name__=='__main__':
    main()
