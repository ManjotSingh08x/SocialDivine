"""colab/ helpers on tiny fake zips: Drive-zip verification, BAND.tif extraction, d1 layout, manifest consistency."""
import json
import os
import sys
import zipfile
import zlib

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "colab"))

import fetch_gdrive as F  # noqa: E402
import unpack_inputs as U  # noqa: E402


def _band_zip(path, payload=b"tif-bytes" * 100):
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("2684532111/BAND.tif", payload)
        z.writestr("2684532111/BAND_META.txt", "meta")
    return {"band_crc32": zlib.crc32(payload), "band_size": len(payload)}


def test_band_ok_and_extract(tmp_path):
    zp = tmp_path / "2684532111.zip"
    want = _band_zip(zp)
    assert F.band_ok(str(zp), want)
    assert not F.band_ok(str(zp), {**want, "band_crc32": want["band_crc32"] + 1})
    assert not F.band_ok(str(tmp_path / "missing.zip"), want)
    out = tmp_path / "sat" / "sceneX" / "sceneX.tif"
    msg = U.extract_band((str(zp), str(out), want["band_size"]))
    assert msg.startswith("extracted") and out.read_bytes() == b"tif-bytes" * 100
    assert U.extract_band((str(zp), str(out), want["band_size"])).startswith("have")


def test_drone_layout(tmp_path):
    zp = tmp_path / "d1.zip"
    with zipfile.ZipFile(zp, "w") as z:
        for i in range(3):
            z.writestr(f"images/f{i}.png", b"png")
        z.writestr("images/metadata.csv", "filename\n")
    assert F.frames_ok(str(zp), 3) and not F.frames_ok(str(zp), 4)
    out = tmp_path / "d1"
    assert "3 frames" in U.unpack_drone(str(zp), str(out), 3)
    assert sorted(os.listdir(out / "frames")) == ["f0.png", "f1.png", "f2.png"]
    assert (out / "metadata.csv").exists()
    assert U.unpack_drone(str(zp), str(out), 3).startswith("have")


def test_manifest_consistent():
    m = json.load(open(os.path.join(HERE, "colab", "manifest.json")))
    scenes = {v["scene"] for v in m["maps"].values()}
    assert len(m["maps"]) == 4 and len(scenes) == 4
    idx = json.load(open(os.path.join(os.path.dirname(HERE), "processed_data", "map_index.json"))) \
        if os.path.exists(os.path.join(os.path.dirname(HERE), "processed_data", "map_index.json")) else None
    if idx:                                   # every map in the index has a delivery zip, and vice versa
        assert {os.path.dirname(x["file"]) for x in idx["maps"]} == scenes
    pyr = [k for k in m["sha256"] if k.startswith("pyramid/")]
    assert len(pyr) == 20 and "map_index.json" in m["sha256"]
    assert {"models/splg/superpoint_v1.pth", "models/splg/minima_lightglue.pth"} <= set(m["sha256"])
