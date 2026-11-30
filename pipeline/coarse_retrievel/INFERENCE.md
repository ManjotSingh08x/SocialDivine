# DINOv3 CLS inference
 
Use the existing environment:
 
```bash
source /home/box/uav_env/bin/activate
cd /home/box/SocialDivine/pipeline/coarse_retrievel
python inference.py /path/to/image.jpg
```
 
The command prints only a JSON array of 1,024 numbers to stdout. To save it:
 
```bash
python inference.py /path/to/image.jpg > cls_token.json
```
 
To process a whole folder of images, add `--out`. Each image gets a token file
with the same name (`tile.png` -> `tile.npy`, float32, shape `(1024,)`). Existing
files are skipped, so an interrupted run can be restarted; use `--overwrite` to
recompute them and `--format json` to save JSON instead of `.npy`:
 
```bash
python inference.py /path/to/tiles --out /path/to/cls_tokens
```
 
Python usage (reuse the extractor to avoid reloading weights):
 
```python
from inference import DinoV3CLSExtractor
 
extractor = DinoV3CLSExtractor()
cls_token = extractor("/path/to/image.jpg")  # CPU float32 tensor, shape (1024,)
```
 
A PIL image is also accepted. Images are oriented using EXIF, converted to RGB,
and resized directly to 256 × 256 without cropping, then normalized using
`preprocessor_config.json`. Non-square images are stretched to this square size.
The result is `last_hidden_state[0, 0, :]`, after the model's final LayerNorm.
No L2 normalization is added. Register tokens and patch tokens are excluded.
 
Weights and configuration are loaded from this script's directory with network
access disabled for model loading. CUDA is selected when available, otherwise CPU.
Use `--device cpu` or `--device cuda:0` to choose explicitly; the Python constructor
accepts the same `device` argument. An alternate local checkpoint folder can be
passed with `--model-dir` or the constructor's `model_dir` argument.
 
The dependencies in `requirements.txt` are already installed in `uav_env`.
The preprocessing and output convention follow the
[Transformers DINOv3 documentation](https://huggingface.co/docs/transformers/model_doc/dinov3).
 