"""Coarse mode "h_heldout" (settings.COARSE): port of coarse-retrieval-explore's H_heldout online pipeline.

    caevl.py            CAEVL + CNN-VLAD encoder (cre/ext/caevl.py, cre/pca.py, cre/scorers/vlad.py)
    dsmac.py            cre/dsmac.py verbatim
    handcrafted_gpu.py  fusion_sweep/handcrafted_gpu.py GpuMatcher (CFOG + phase congruency on the GPU)
    handcrafted_ref.py  clean_mask, log_gabor_bank, rift_match (fusion_sweep/handcrafted_ref.py)
    rift_cpu.py         fusion_sweep/rift_cpu.py
    pipeline.py         query preview, retrieval, il_8 interleave, mode-B rerank, zw fusion (online_bench.py)
    build.py            the tile stores (preprocess)
    query_means.json    tune-180 query means (tools/hheld_query_means.py)
"""
