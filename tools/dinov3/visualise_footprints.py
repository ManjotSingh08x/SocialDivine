"""Show, for a few random frames, which part of the satellite map each thermal frame sees.

For every picked frame one figure with four panels:
  1. the raw thermal frame (16-bit, percentile-stretched);
  2. the satellite map north-up around the frame, with the ground footprint (yellow; tilt + lens distortion,
     flat ground at take-off height), the largest north-up square inside it (cyan), the satellite tile of
     the chosen level centred on that square (magenta, dashed) and the point below the UAV (red);
  3. the satellite square at the level GSD (what Option B compares against);
  4. the thermal frame rendered into the same square (north-up, same GSD), for a side-by-side check.

The frame position comes from lat_gtruth/lon_gtruth: this is a visual check of the geometry, not localisation.
Uses the geometry and level settings of option_b.py (levels.json if present, else a sqrt(2) ladder).
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from pyproj import Transformer

import option_b as ob

PANEL = 420  # panel height in pixels


def draw_poly(img, ne, to_px, colour, thickness=2, dashed=False):
    pts = np.array([to_px(n, e) for n, e in ne], np.int32)
    if not dashed:
        cv2.polylines(img, [pts], True, colour, thickness, cv2.LINE_AA)
        return
    for a, b in zip(pts, np.roll(pts, -1, axis=0)):
        n = max(1, int(np.hypot(*(b - a)) // 8))
        for i in range(0, n, 2):
            p = a + (b - a) * i / n
            q = a + (b - a) * min(i + 1, n) / n
            cv2.line(img, tuple(p.astype(int)), tuple(q.astype(int)), colour, thickness, cv2.LINE_AA)


def square_ne(cn, ce, side):
    h = side / 2
    return [(cn + h, ce - h), (cn + h, ce + h), (cn - h, ce + h), (cn - h, ce - h)]


def label(img, lines):
    for i, text in enumerate(lines):
        y = 18 + 18 * i
        cv2.putText(img, text, (6, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(img, text, (6, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return img


def fit(img, height=PANEL):
    return cv2.resize(img, (round(img.shape[1] * height / img.shape[0]), height),
                      interpolation=cv2.INTER_AREA if img.shape[0] > height else cv2.INTER_NEAREST)


def figure(row, sat, to_map, cfg, levels, images, percentiles):
    ne = ob.footprint(row, cfg["frame_wh"], cfg["margin_px"])
    cn, ce, side = ob.inscribed_square(ne, cfg["square_res_px"] * row.alt / row.cam_fx)
    k = int(ob.choose_level(levels, side / cfg["size"]))
    g = levels[k]
    tile_side = cfg["size"] * g
    E0, N0 = to_map.transform(row.lon_gtruth, row.lat_gtruth)

    # panel 2: north-up map around the footprint and the tile, 0.3-m map resampled to PANEL x PANEL
    corners = np.vstack([ne, square_ne(cn, ce, tile_side)])
    mid_n, mid_e = (corners[:, 0].max() + corners[:, 0].min()) / 2, (corners[:, 1].max() + corners[:, 1].min()) / 2
    extent = 1.1 * max(np.ptp(corners[:, 0]), np.ptp(corners[:, 1]))
    overview, valid = sat.read(E0 + mid_e, N0 + mid_n, extent, PANEL)
    overview = np.ascontiguousarray(cv2.cvtColor(overview, cv2.COLOR_RGB2BGR))
    gsd_view = extent / PANEL

    def to_px(n, e):
        return (PANEL / 2 + (e - mid_e) / gsd_view, PANEL / 2 - (n - mid_n) / gsd_view)

    draw_poly(overview, ne, to_px, (0, 255, 255))
    draw_poly(overview, square_ne(cn, ce, side), to_px, (255, 255, 0))
    draw_poly(overview, square_ne(cn, ce, tile_side), to_px, (255, 0, 255), 1, dashed=True)
    cv2.circle(overview, tuple(int(v) for v in to_px(0, 0)), 5, (0, 0, 255), -1, cv2.LINE_AA)
    cv2.arrowedLine(overview, (PANEL - 25, 55), (PANEL - 25, 20), (255, 255, 255), 2, tipLength=0.3)
    cv2.putText(overview, "N", (PANEL - 31, 72), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    bar_m = 10 ** np.floor(np.log10(extent / 3))
    bar_px = int(bar_m / gsd_view)
    cv2.line(overview, (10, PANEL - 15), (10 + bar_px, PANEL - 15), (255, 255, 255), 3)
    cv2.putText(overview, f"{bar_m:g} m", (10, PANEL - 22), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1,
                cv2.LINE_AA)
    label(overview, [f"map {extent:.0f} m wide, north up",
                     f"footprint {cv2.contourArea(ne[:, ::-1].astype(np.float32)) / 1e6:.3f} km2 (yellow)",
                     f"square {side:.0f} m (cyan), tile {tile_side:.0f} m (magenta)"])

    # panel 3: the satellite square at the level GSD; panel 4: thermal rendered into the same square
    px = max(16, min(cfg["size"], int(side / g) // 16 * 16))
    sat_sq, _ = sat.read(E0 + ce, N0 + cn, px * g, px)
    sat_sq = label(fit(cv2.cvtColor(sat_sq, cv2.COLOR_RGB2BGR)),
                   [f"satellite square, L{k} {g:.2f} m/px", f"{px} px = {px * g:.0f} m"])
    raw = ob.read_frame(images / row.filename)
    ir_sq = ob.to_rgb(ob.render_square(raw, row, cn, ce, g, px), percentiles)
    ir_sq = label(fit(ir_sq), ["thermal rendered north-up", f"same square, {g:.2f} m/px"])

    # panel 1: raw frame
    ir_raw = label(fit(ob.to_rgb(raw, percentiles)),
                   [f"{row.filename[:8]}  raw {raw.shape[1]}x{raw.shape[0]}",
                    f"alt {row.alt:.0f} m  yaw {row.yaw:.0f}",
                    f"pitch {float(ob.wrap(row.pitch)):.1f}  roll {float(ob.wrap(row.roll)):.1f}",
                    f"tilt {np.degrees(np.arccos(ob.camera(row)[2][2, 2])):.1f} deg"])

    sep = np.full((PANEL, 6, 3), 255, np.uint8)
    info = {"filename": row.filename, "alt": row.alt, "yaw": row.yaw, "pitch": float(ob.wrap(row.pitch)),
            "roll": float(ob.wrap(row.roll)), "footprint_km2": cv2.contourArea(ne[:, ::-1].astype(np.float32)) / 1e6,
            "footprint_EW_m": np.ptp(ne[:, 1]), "footprint_NS_m": np.ptp(ne[:, 0]), "square_side_m": side,
            "square_centre_N_m": cn, "square_centre_E_m": ce, "level": k, "level_gsd_m": g, "tile_side_m": tile_side,
            "map_valid_fraction": valid}
    return np.hstack([ir_raw, sep, overview, sep, sat_sq, sep, ir_sq]), info


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--images", type=Path, default=Path("data-reference/d1/images"))
    parser.add_argument("--metadata", type=Path, help="Default: <images>/metadata.csv")
    parser.add_argument("--tif", type=Path,
                        default=Path("data-reference/small_sat_area/PNEO3_acq20260114_dela3b31007.tif"))
    parser.add_argument("--rgb-bands", type=int, nargs=3, metavar=("R", "G", "B"))
    parser.add_argument("--levels", type=Path, default=Path("artifacts/option-b/levels.json"),
                        help="option_b.py levels output; if missing, a sqrt(2) ladder from all frames is built.")
    parser.add_argument("--n", type=int, default=5, help="Number of random frames.")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--frames", nargs="+", help="Use these filenames instead of random ones.")
    parser.add_argument("--percentiles", type=float, nargs=2, default=[2, 98])
    parser.add_argument("--output", type=Path, default=Path("artifacts/option-b/footprint-views"))
    args = parser.parse_args()

    meta = pd.read_csv(args.metadata or args.images / "metadata.csv")
    if args.levels.exists():
        cfg = json.loads(args.levels.read_text(encoding="utf-8"))
    else:
        cfg = {"size": 256, "frame_wh": [320, 256], "margin_px": 2, "square_res_px": 2, "step": 2 ** 0.5}
        need = [ob.square_geometry(r, cfg)[2] / cfg["size"] for r in meta.itertuples()]
        n = int(np.floor(np.log(max(need) / min(need)) / np.log(cfg["step"]))) + 1
        cfg["gsd_m"] = list(max(need) / cfg["step"] ** np.arange(n)[::-1])
    levels = np.array(cfg["gsd_m"])

    picked = meta[meta.filename.isin(args.frames)] if args.frames else meta.sample(args.n, random_state=args.seed)
    sat = ob.SatMap(args.tif, args.rgb_bands, args.percentiles)
    to_map = Transformer.from_crs("EPSG:4326", sat.src.crs, always_xy=True)
    args.output.mkdir(parents=True, exist_ok=True)
    infos = []
    for row in picked.sort_values("alt").itertuples():
        fig, info = figure(row, sat, to_map, cfg, levels, args.images, args.percentiles)
        cv2.imwrite(str(args.output / f"{row.filename[:-4]}_footprint.png"), fig)
        infos.append(info)
        print(f"{row.filename}  alt {row.alt:5.1f} m  pitch {info['pitch']:6.1f}  roll {info['roll']:6.1f}  "
              f"footprint {info['footprint_km2']:.3f} km2 ({info['footprint_EW_m']:.0f} x {info['footprint_NS_m']:.0f} m)  "
              f"square {info['square_side_m']:.0f} m  L{info['level']} {info['level_gsd_m']:.2f} m/px", flush=True)
    pd.DataFrame(infos).to_csv(args.output / "footprints.csv", index=False)
    print(f"Wrote {len(infos)} figures to {args.output}")


if __name__ == "__main__":
    main()
