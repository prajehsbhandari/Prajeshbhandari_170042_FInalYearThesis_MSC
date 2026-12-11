

import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))  # works from any folder

STEPS = {0: "test_s4_stats.py", 1: "s4_1_features.py", 2: "s4_2_model_eval.py",
         3: "s4_3_route_stats.py", 4: "s4_4_dem_sensitivity.py", 5: "s4_5_siting_framework.py"}

wanted = [int(a) for a in sys.argv[1:]] or list(STEPS)
for k in wanted:
    t0 = time.time()
    print(f"\n===== step {k}: {STEPS[k]} =====", flush=True)
    subprocess.run([sys.executable, STEPS[k]], check=True, cwd=HERE)
    print(f"----- step {k} done in {time.time() - t0:.0f} s", flush=True)
print("\nsprint 4 finished: results are in prototype/outputs/sprint4/")
