"""Qdrant vector database for the satellite tile CLS descriptors (coarse retrieval).

One collection holds every tile of every level. Each point is one tile:
  vector   L2-normalised DINOv3 CLS token of the tile (cosine distance)
  payload  where the tile is and at what scale:
             map_id, crs, model                  which map / CRS / encoder produced it
             level, gsd_m, tile_px, tile_side_m  scale: index level, metres per pixel, tile size
             tile_row, tile_col                  grid position at that level (row 0 = north, col 0 = west)
             centre_E, centre_N                  tile centre in the map CRS (metres)
             top_left_E, top_left_N              north-west corner in the map CRS (metres)
             top_left_lat, top_left_lon          north-west corner in WGS84
             centre_lat, centre_lon, centre_geo  tile centre in WGS84 (centre_geo is indexed for radius filters)
             valid_fraction                      share of the tile with map data
Point ids are deterministic (uuid5 of map_id / level GSD / row / col), so re-ingesting overwrites instead of
duplicating. Payload indexes: level (integer), map_id (keyword), centre_geo (geo).

Connection: --qdrant-url http://host:6333 for a server (docker run -p 6333:6333 qdrant/qdrant), or
--qdrant-path DIR for the embedded local mode (no server; fine for tests and small maps, slow for big ones).
An API key, if the server needs one, is read from the QDRANT_API_KEY environment variable.

CLI:
  ingest   load an existing index folder (L{k}_desc.npy + L{k}_tiles.csv + levels.json + build.json from
           tools/dinov3/option_b.py build) into Qdrant
  info     tile count per level in a collection

Example:
  python tools/option_b/vector_db.py ingest --index artifacts/option-b-index --qdrant-url http://localhost:6333
"""

import argparse
import json
import os
import uuid
from pathlib import Path

import numpy as np
import pandas as pd
from pyproj import Transformer

DEFAULT_COLLECTION = "sat_tiles"


# ---------------------------------------------------------------- connection / collection

def connect(url=None, path=None):
    """QdrantClient for a server (url) or the embedded local mode (path). Exactly one must be given."""
    from qdrant_client import QdrantClient
    if bool(url) == bool(path):
        raise ValueError("give exactly one of --qdrant-url (server) or --qdrant-path (embedded)")
    if url:
        return QdrantClient(url=url, api_key=os.environ.get("QDRANT_API_KEY"), timeout=60)
    return QdrantClient(path=str(path))


def ensure_collection(client, name, dim, recreate=False):
    """Create the collection (cosine, `dim`-d) and its payload indexes, or check an existing one's size."""
    from qdrant_client import models
    if recreate and client.collection_exists(name):
        client.delete_collection(name)
    if client.collection_exists(name):
        size = client.get_collection(name).config.params.vectors.size
        if size != dim:
            raise ValueError(f"collection {name!r} stores {size}-d vectors, these are {dim}-d "
                             "(different model?); use another --collection or --recreate")
        return
    client.create_collection(name, vectors_config=models.VectorParams(size=dim, distance=models.Distance.COSINE))
    for field, schema in (("level", models.PayloadSchemaType.INTEGER),
                          ("map_id", models.PayloadSchemaType.KEYWORD),
                          ("centre_geo", models.PayloadSchemaType.GEO)):
        client.create_payload_index(name, field, field_schema=schema)


# ---------------------------------------------------------------- write

def point_id(map_id, gsd_m, row, col):
    """Deterministic id: the same tile of the same map and level always maps to the same point."""
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"{map_id}/gsd{gsd_m:.6f}/r{int(row)}/c{int(col)}"))


def tile_payloads(tiles, level, gsd_m, tile_px, crs, map_id, model):
    """Payload dicts for the rows of a L{k}_tiles.csv table (row, col, centre_E, centre_N[, valid_fraction])."""
    side = tile_px * gsd_m
    E, N = tiles.centre_E.to_numpy(float), tiles.centre_N.to_numpy(float)
    to_wgs = Transformer.from_crs(crs, "EPSG:4326", always_xy=True)
    c_lon, c_lat = to_wgs.transform(E, N)
    tl_E, tl_N = E - side / 2, N + side / 2  # north-west corner: west = smaller E, north = larger N
    tl_lon, tl_lat = to_wgs.transform(tl_E, tl_N)
    vf = tiles.valid_fraction.to_numpy(float) if "valid_fraction" in tiles else np.full(len(tiles), np.nan)
    out = []
    for i in range(len(tiles)):
        out.append({"map_id": map_id, "crs": crs, "model": model,
                    "level": int(level), "gsd_m": float(gsd_m), "tile_px": int(tile_px), "tile_side_m": float(side),
                    "tile_row": int(tiles["row"].iat[i]), "tile_col": int(tiles["col"].iat[i]),
                    "centre_E": float(E[i]), "centre_N": float(N[i]),
                    "top_left_E": float(tl_E[i]), "top_left_N": float(tl_N[i]),
                    "top_left_lat": float(tl_lat[i]), "top_left_lon": float(tl_lon[i]),
                    "centre_lat": float(c_lat[i]), "centre_lon": float(c_lon[i]),
                    "centre_geo": {"lat": float(c_lat[i]), "lon": float(c_lon[i])},
                    "valid_fraction": None if np.isnan(vf[i]) else float(vf[i])})
    return out


def upsert_level(client, name, descs, tiles, level, gsd_m, tile_px, crs, map_id, model, batch=512):
    """Write one level's descriptors (n x d) and tile table (n rows, same order) to the collection."""
    from qdrant_client import models
    descs = np.asarray(descs, np.float32)
    if len(descs) != len(tiles):
        raise ValueError(f"L{level}: {len(descs)} descriptors but {len(tiles)} tiles")
    if len(descs) == 0:
        return 0
    norms = np.linalg.norm(descs, axis=1, keepdims=True)
    if not np.isfinite(descs).all() or (norms <= 0).any():
        raise ValueError(f"L{level}: non-finite or zero descriptors")
    descs = descs / norms  # float16 storage loses a little unit length; renormalise
    ensure_collection(client, name, descs.shape[1])
    payloads = tile_payloads(tiles, level, gsd_m, tile_px, crs, map_id, model)
    for s in range(0, len(descs), batch):
        pts = [models.PointStruct(id=point_id(map_id, gsd_m, p["tile_row"], p["tile_col"]),
                                  vector=descs[i].tolist(), payload=p)
               for i, p in zip(range(s, min(s + batch, len(descs))), payloads[s:s + batch])]
        client.upsert(name, points=pts, wait=True)
    return len(descs)


def ingest_index(client, name, index_dir, map_id=None, recreate=False):
    """Load L{k}_desc.npy + L{k}_tiles.csv of every level of an option_b.py build folder into Qdrant."""
    index_dir = Path(index_dir)
    cfg = json.loads((index_dir / "levels.json").read_text(encoding="utf-8"))
    build = json.loads((index_dir / "build.json").read_text(encoding="utf-8"))
    tile_px = int(cfg.get("size", cfg.get("tile_px", 0)))
    map_id = map_id or Path(build.get("tif", "map")).stem
    first = True
    for k, g in enumerate(cfg["gsd_m"]):
        d = np.load(index_dir / f"L{k}_desc.npy")
        t = pd.read_csv(index_dir / f"L{k}_tiles.csv")
        if first:
            ensure_collection(client, name, d.shape[1], recreate=recreate)
            first = False
        n = upsert_level(client, name, d, t, k, g, tile_px, build["crs"], map_id, build.get("model"))
        print(f"L{k}: {g:.3f} m/px  {n} tiles -> {name}", flush=True)


# ---------------------------------------------------------------- read

def count(client, name, level=None):
    from qdrant_client import models
    flt = None if level is None else models.Filter(must=[
        models.FieldCondition(key="level", match=models.MatchValue(value=int(level)))])
    return client.count(name, count_filter=flt, exact=True).count


def search(client, name, q, level, top_k, near_latlon=None, radius_m=None, map_id=None, exact=False):
    """Top-K tiles of `level` by cosine similarity to the query CLS `q`.

    near_latlon + radius_m: only tiles whose centre is within radius_m metres (great circle) of (lat, lon).
    exact=True: brute force instead of the approximate HNSW index (use for evaluation).
    Returns a list of (score, payload, point id), best first.
    """
    from qdrant_client import models
    must = [models.FieldCondition(key="level", match=models.MatchValue(value=int(level)))]
    if map_id:
        must.append(models.FieldCondition(key="map_id", match=models.MatchValue(value=map_id)))
    if radius_m:
        lat, lon = near_latlon
        must.append(models.FieldCondition(key="centre_geo", geo_radius=models.GeoRadius(
            center=models.GeoPoint(lat=float(lat), lon=float(lon)), radius=float(radius_m))))
    flt = models.Filter(must=must)
    res = client.query_points(name, query=np.asarray(q, np.float32).tolist(), query_filter=flt, limit=int(top_k),
                              with_payload=True, search_params=models.SearchParams(exact=True) if exact else None)
    n_pool = client.count(name, count_filter=flt, exact=True).count
    return [(float(p.score), p.payload, str(p.id)) for p in res.points], n_pool


# ---------------------------------------------------------------- CLI

def add_connection_args(p):
    p.add_argument("--qdrant-url", help="Qdrant server, e.g. http://localhost:6333 (API key: $QDRANT_API_KEY)")
    p.add_argument("--qdrant-path", type=Path, help="Embedded Qdrant folder instead of a server")
    p.add_argument("--collection", default=DEFAULT_COLLECTION)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("ingest", help="Load an option_b.py build folder into Qdrant")
    add_connection_args(p)
    p.add_argument("--index", type=Path, required=True, help="Folder with levels.json, build.json, L{k}_*")
    p.add_argument("--map-id", help="Map name stored with every tile (default: GeoTIFF file stem)")
    p.add_argument("--recreate", action="store_true", help="Delete the collection first")
    p = sub.add_parser("info", help="Tile count per level")
    add_connection_args(p)
    args = ap.parse_args(argv)

    client = connect(args.qdrant_url, args.qdrant_path)
    if args.cmd == "ingest":
        ingest_index(client, args.collection, args.index, args.map_id, args.recreate)
    if not client.collection_exists(args.collection):
        raise SystemExit(f"no collection {args.collection!r}")
    total, seen, k = count(client, args.collection), 0, 0
    print(f"{args.collection}: {total} tiles")
    while seen < total and k < 1000:  # levels are 0..n-1 (option_b.py build writes every level)
        n = count(client, args.collection, k)
        if n:
            print(f"  L{k}: {n} tiles")
        seen, k = seen + n, k + 1


if __name__ == "__main__":
    main()
