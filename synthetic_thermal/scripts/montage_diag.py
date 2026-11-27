"""Grid: real thermal | satellite rendered at the same pose (both 2-98 % stretched)."""
import csv, os, sys
import cv2, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from st.core import stretch
d, drone, out = sys.argv[1], os.path.expanduser("~/SocialDivine/refdata/drone/d1/frames"), sys.argv[2]
rows = list(csv.DictReader(open(os.path.join(d, "diag.csv"))))
tiles = []
for r in rows:
    t = cv2.imread(os.path.join(drone, r["filename"]), cv2.IMREAD_UNCHANGED).astype(np.float32)
    s = np.load(os.path.join(d, r["filename"][:-4] + "_sat.npy"))
    v = s > 0
    a, b = (stretch(t, np.ones_like(v)) * 255).astype(np.uint8), (stretch(s, v) * 255).astype(np.uint8)
    pair = np.hstack([a, np.full((256, 4), 255, np.uint8), b])
    lab = f"{float(r['alt']):.0f}m corr={float(r.get('corr') or 0):+.2f} shift={float(r.get('shift_m') or 0):.0f}m"
    pair = cv2.copyMakeBorder(pair, 22, 6, 6, 6, cv2.BORDER_CONSTANT, value=40)
    cv2.putText(pair, lab, (8, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, 255, 1, cv2.LINE_AA)
    tiles.append(pair)
cols = 2
while len(tiles) % cols: tiles.append(np.zeros_like(tiles[0]))
grid = np.vstack([np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)])
cv2.imwrite(out, grid)
