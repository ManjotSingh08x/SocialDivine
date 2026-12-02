"""Parity: the T-tier matcher path of sd.disklg.DiskLG (featnet_extract + match_feats, fp16 autocast) vs Manjot's
cascade_v2 harness matcher = fine_retrieval_exp/exp.py FreLG("disk", "disk", ckpt, adaptive=False, max_kp=2048,
fp16=True, subpixel=False, disk_weights="epipolar") driven through cascade_v2_engine.extract_disk_features /
match_preextracted_disk, on real pipeline pairs (query north-up image, satellite crop).

For every pair: subpixel False / True keypoints + scores + descriptors of both images, then matches + scores at
filter_threshold 0.10 and 0.05. Both in one process, same cuDNN settings.

    cd coarse-retrieval-explore
    PYTHONPATH=<pip kornia 0.9.2 + lightglue>:<kornia_rs>:<scipy>:fine_retrieval_exp:fine_match_candidates:fine_sweep:\
fine-retrieval-ablation:. TORCH_HOME=<has epipolar-save.pth> \
      python ../submission/scripts/ttiers_parity.py PAIRS.npz MODELS_DIR CKPT_NAME
"""
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(REPO, "submission", "code"))
sys.path.insert(0, os.path.join(REPO, "fine_ret_cascade_integration"))
import exp  # noqa: E402  (fine_retrieval_exp/exp.py: FreLG)
import cascade_v2_engine as E  # noqa: E402

from sd.disklg import DiskLG  # noqa: E402
from sd import ttiers as O  # noqa: E402
from sd import settings  # noqa: E402

pairs_path, mdir, ck_name = sys.argv[1], sys.argv[2], sys.argv[3]
Z = np.load(pairs_path)
n = int(Z["n"])
torch.backends.cudnn.benchmark = False
ck = os.path.join(mdir, "disklg", ck_name)

ref = exp.FreLG("disk", "disk", ck, max_kp=2048, adaptive=False, fp16=True, subpixel=False,
                disk_weights="epipolar")
his_m = type("M", (), {})()
his_m.inner = ref
mine = DiskLG(os.path.join(mdir, "disklg", "epipolar-save.pth"), ck, device="cuda", impl="ref")
assert settings.T_DISK_AMP
same_w = all(torch.equal(a, b) for a, b in zip(mine.disk.state_dict().values(), ref.ext.ext.model.state_dict().values()))
same_lg = all(torch.equal(a, b) for a, b in zip(mine.lg_full.state_dict().values(), ref.lg.state_dict().values()))
print(f"weights identical: DISK {same_w}, LightGlue {same_lg}; ckpt {ck_name}")


def feq(f, g):
    return all(torch.equal(f[k].float(), g[k].float()) for k in ("keypoints", "keypoint_scores", "descriptors",
                                                                   "image_size"))


tot = {"feat": 0, "feat_n": 0, "match": 0, "match_n": 0}
for i in range(n):
    q, qm, s, sm = Z[f"q_{i}"], Z[f"qm_{i}"], Z[f"s_{i}"], Z[f"sm_{i}"]
    line = []
    for sub in (False, True):
        hq, hs = E.extract_disk_features(his_m, q, qm, sub), E.extract_disk_features(his_m, s, sm, sub)
        oq, os_ = O.extract_disk_features(mine, q, qm, sub), O.extract_disk_features(mine, s, sm, sub)
        ok = feq(hq, oq) and feq(hs, os_)
        tot["feat"] += ok
        tot["feat_n"] += 1
        for ft in (0.10, 0.05):
            a = E.match_preextracted_disk(his_m, hq, hs, ft)
            b = O.match_preextracted_disk(mine, oq, os_, ft)
            okm = all(np.array_equal(a[k], b[k]) for k in ("p0", "p1", "scores"))
            tot["match"] += okm
            tot["match_n"] += 1
            line.append(f"sub{int(sub)} ft{ft:.2f} kp {int(hq['keypoints'].shape[1])}/{int(hs['keypoints'].shape[1])} "
                        f"feat {'=' if ok else 'DIFF'} matches {len(a['p0'])} {'=' if okm else 'DIFF'}")
    print(f"pair {i:2d}: " + " | ".join(line), flush=True)
print(f"TOTAL features identical {tot['feat']}/{tot['feat_n']}, matches identical {tot['match']}/{tot['match_n']}")
