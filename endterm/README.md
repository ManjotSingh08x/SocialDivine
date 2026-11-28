# End-term submission (ideaForge guidelines)

`make_package.sh <out_dir> <models_dir> [report.pdf] [presentation.pdf]` assembles the required layout from this
repository:

| Path | Contents |
|---|---|
| `container_jetson/` | Dockerfile (Jetson base image), entry point and code (`code/run`), models, build/run README |
| `container_gpu/` | Dockerfile (x86_64 CUDA base image), the same code and models, build/run README |
| `preprocessing/` | the same code and models, Dockerfile, `run_preprocessing.sh` (single command), README with runtime and resources |
| `report/team4389_endterm_report.pdf` | technical report |
| `presentation/team4389_endterm_presentation.pdf` | final presentation |

The source of truth is `submission/code` (pipeline), `submission/DECLARATIONS.md` (models, data, licences) and the
files in this folder. The package copies them, so the three folders build independently.
