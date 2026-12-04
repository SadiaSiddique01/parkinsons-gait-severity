"""Step 3. Compare CARE-PD's 2D inputs (made by their script in step 2) with ours (notebook 07, step 1).

Run on the LOGIN node after step 2 (CPU, under a minute):
    conda activate carepd
    python ~/carepd_replication/jobs/03_compare_inputs.py \
        ~/carepd_replication/CARE-PD/assets/datasets/h36m/PD-GaM \
        ~/carepd_replication/ours/pdgam_h36m_views.npz

Why: our 2D conversion is our own rewrite of their script. If both give the same pixels, the only
real difference left between our result and theirs is how augmentation is drawn.
Reads files only; changes nothing.
"""
import sys
import numpy as np

their_dir, our_file = sys.argv[1], sys.argv[2]
ours = np.load(our_file)
VIEWS = {"backright": "backright", "sideright": "sideright"}      # their file name -> our key suffix

def candidates(k):
    """Their key is '<subject>__<walk>'. Try the plausible ways our walk names were built."""
    return [k, k.replace("__", "-"), k.replace("__", "_"), k.split("__", 1)[-1]]

all_ok = True
for their_view, our_view in VIEWS.items():
    theirs = np.load(f"{their_dir}/h36m_3d_world2cam2img_{their_view}_floorXZZplus_30f_or_longer.npz", allow_pickle=True)
    our_walks = {k.rsplit("__", 1)[0] for k in ours.files if k.endswith("__" + our_view)}
    # pick the name mapping that matches the most walks
    best = max(range(4), key=lambda i: sum(candidates(k)[i] in our_walks for k in theirs.files))
    pairs = [(k, candidates(k)[best]) for k in theirs.files if candidates(k)[best] in our_walks]
    print(f"\n== {their_view}: theirs {len(theirs.files)} walks | ours {len(our_walks)} walks | matched {len(pairs)} (name rule {best})")

    same_len, diffs = 0, []
    for tk, ok in pairs:
        a = np.asarray(theirs[tk], dtype=np.float64)
        b = np.asarray(ours[f"{ok}__{our_view}"], dtype=np.float64)
        if a.shape == b.shape:
            same_len += 1
            diffs.append((np.abs(a - b).max(), tk))
        else:
            diffs.append((np.inf, tk))
    print(f"same number of frames: {same_len} of {len(pairs)}")
    finite = np.array([d for d, _ in diffs if np.isfinite(d)])
    if len(finite):
        print(f"largest pixel difference per walk: median {np.median(finite):.4f} | 99th pct {np.percentile(finite, 99):.4f} | max {finite.max():.4f}")
    worst = sorted(diffs, reverse=True)[:5]
    print("5 worst walks:", [(k, round(d, 3) if np.isfinite(d) else "different length") for d, k in worst])

    ok_view = len(pairs) >= 0.99 * len(theirs.files) and same_len == len(pairs) and len(finite) and finite.max() < 1.0
    print("VERDICT:", "SAME INPUT (all matched, same length, < 1 px)" if ok_view else "DIFFERENT -> stop and look before training")
    all_ok &= bool(ok_view)

print("\nOVERALL:", "inputs match ours" if all_ok else "inputs differ from ours (does not block their run, but must be understood)")
