#!/usr/bin/env python3
"""Pre-declared gate decisions and small helpers for run_colab.sh (kept out of the shell script).

  python gates.py 1a S1_disk <out prefix>   gate 1a: stage-1 descriptor-NN precision @6 px on the 180 tune true tiles must
                                            rise by >= 0.05 (absolute) over official DISK -> <out>.pass / <out>.fail
  python gates.py 1b                        gate 1b: trained arms whose median GT-consistent true-tile inliers @12 px beat
                                            official DISK-LG -> runs/gate1b_pass.txt
  python gates.py restore <drive> <local>   copy the bank from Drive to local disk, print its summary
Both gates read results/gate_m0.10_s0.csv (written by `exp.py gate` just before).
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
GATE_CSV = os.path.join(HERE, "results", "gate_m0.10_s0.csv")
NNPREC_GAIN = 0.05


def medians():
    import pandas as pd
    return pd.read_csv(GATE_CSV).groupby("arm").median(numeric_only=True)


def gate_1a(arm, out):
    d = medians()
    base, new = d.loc["F_disk"], d.loc[arm]
    ok = bool(new.nnprec6 >= base.nnprec6 + NNPREC_GAIN)
    open(out + (".pass" if ok else ".fail"), "w").write(f"nnprec6 {base.nnprec6:.3f} -> {new.nnprec6:.3f}\n")
    print(f"gate 1a {arm}: nnprec6 {base.nnprec6:.3f} -> {new.nnprec6:.3f} (need +{NNPREC_GAIN}): {'PASS' if ok else 'FAIL'}")


def gate_1b():
    d = medians()
    ok = [a for a in d.index if a != "F_disk" and d.loc[a, "inl_gt12"] > d.loc["F_disk", "inl_gt12"]]
    open(os.path.join(HERE, "runs", "gate1b_pass.txt"), "w").write("\n".join(ok) + "\n")
    print("gate 1b (median true-tile GT-consistent inliers @12 px above F_disk):", d["inl_gt12"].round(1).to_dict(),
          "pass:", ok)


def restore(drive, local):
    from fre import bank
    bank.restore(drive, local)
    print("bank", bank.summary(local))


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "1a":
        gate_1a(sys.argv[2], sys.argv[3])
    elif cmd == "1b":
        gate_1b()
    elif cmd == "restore":
        restore(sys.argv[2], sys.argv[3])
    else:
        raise SystemExit(__doc__)
