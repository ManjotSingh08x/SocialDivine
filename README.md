# SocialDivine

Thermal UAV image localisation on an EO map: tiling, descriptor storage,
coarse retrieval and fine coordinate mapping. The current implementation is
the data-independent foundation, not an operational thermal localiser.

## Setup and checks

Requires Python 3.10 or newer. From the repository root:

```powershell
python -m pip install -e ".[dev]"
python -m pytest -q
python -m geoloc.demo --config config.yaml --output artifacts/demo
```

`make test` and `make demo` provide equivalent shortcuts where Make is installed.
Installation may access the network; the demo itself performs no downloads.

The demo writes a synthetic north-up map (`synthetic_map.npz` and its JSON
georeferencing), a per-cell binary descriptor index, and `summary.json` beneath
the ignored `artifacts/demo/` directory. It uses random descriptors and reuses
one tile vector as its query. Success verifies storage, ranking and tile IDs;
it says nothing about real IR-to-EO accuracy. Repeating the same command opens
the compatible existing index. Use a new output directory after changing config;
incompatible indexes are rejected instead of overwritten.

## Implementation map

| Module | Responsibility |
|---|---|
| `geoloc/config.py` | Validated configuration, log-scale level selection and search radius |
| `geoloc/geometry.py` | Pixel-centre/metric transforms and final WGS84 conversion |
| `geoloc/tiling.py` | Tile grid, centre ownership and masked/padded windows |
| `geoloc/store.py` | Batched fp16 descriptor shards, manifest compatibility and radius loading |
| `geoloc/retrieve.py` | CPU exact cosine ranking and coverage-aware translation NMS |
| `geoloc/contracts.py` | North-up nadir output contract and satellite encoder interface |
| `geoloc/score.py` | Reference sigma, inclusive score boundaries and geodesic error |
| `geoloc/synthetic.py` | Reproducible synthetic map pixels and validity mask |

See [plan.md](plan.md), especially ADR-012, for the design and
[WORK_LOG.md](WORK_LOG.md) for completed work, assumptions and pending integration.

## Deployment status

`Dockerfile` is a scaffold with the synthetic demo as its default command.
It requires the organisers' actual base image through `JETSON_BASE_IMAGE`.
The base image, Python compatibility, ARM dependency builds and Jetson execution
have not been validated. This is not yet the competition submission container.
Orthorectification, production COG pyramids, model adapters, fine matching,
verification integration and the final batch entry point remain pending.
