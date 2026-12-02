"""sys.path set-up shared by every entry point: this folder, ../fine_sweep, ../fine_match_candidates,
../fine-retrieval-ablation and coarse-retrieval-explore itself (same convention as fine-retrieval-ablation)."""
import os
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))       # fine_retrieval_exp/
CRE = os.path.dirname(HERE)                                               # coarse-retrieval-explore/
ABL = os.path.join(CRE, "fine-retrieval-ablation")


def setup():
    for p in (os.path.join(CRE, "fine_match_candidates"), os.path.join(CRE, "fine_sweep"), ABL, CRE, HERE):
        if p not in sys.path:
            sys.path.insert(0, p)
