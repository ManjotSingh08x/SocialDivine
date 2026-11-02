# Running the encoder profiling on the Jetson, step by step

These are the exact steps from SSH-ing into the Orin NX to having the results on Google Drive and analysed on the laptop. Every command is meant to be copied as is. Replace `<…>` placeholders with your values. For what the benchmark measures and what each CSV column means, see [README.md](README.md).

Before you start, check you have:

- [ ] the `drone-encoder-profiling` branch pushed to GitHub (step 0)
- [ ] network access on the Jetson, for GitHub, Docker Hub and Google Drive
- [ ] the Jetson's sudo password, needed once to set the 15 W power mode

---

## 0. On the laptop: push the branch (once)

```bash
git push -u origin drone-encoder-profiling
```

## 1. SSH into the Jetson

```bash
ssh <user>@<jetson-ip>
```

## 2. Check the board (once)

```bash
cat /etc/nv_tegra_release      # must start with "# R36" (JetPack 6). Note the REVISION, e.g. 4.0 -> R36.4
docker info | grep -i runtimes # must list "nvidia"
nvpmodel -q                    # current power mode; run.sh switches it to 15W for you
```

If `docker info` says *permission denied*, add yourself to the docker group, then log out and SSH in again:

```bash
sudo usermod -aG docker $USER
exit
```

If you'd rather not do that, use `DOCKER="sudo docker"` in front of every `bash run.sh` command below.

## 3. Get the code

The repository is private, so the Jetson needs read access to it. Your GitHub password won't work here.

**Recommended: a read-only deploy key.** It covers only this repo and can't push, so it's safe on a shared Jetson.

1. On the Jetson, create a key and print it:
   ```bash
   ssh-keygen -t ed25519 -C "jetson-$(hostname)" -f ~/.ssh/id_ed25519 -N ""
   cat ~/.ssh/id_ed25519.pub
   ```
2. On GitHub, open the `SocialDivine` repo → Settings → Deploy keys → Add deploy key. Paste the key and leave "Allow write access" **unticked**.
3. Clone only this branch. Type `yes` at the host-fingerprint prompt the first time.
   ```bash
   cd ~
   git clone --branch drone-encoder-profiling --single-branch git@github.com:ManjotSingh08x/SocialDivine.git
   cd ~/SocialDivine/random-input-profile
   ```

**Alternative: HTTPS with a fine-grained personal access token.** Create it at GitHub → Settings → Developer settings → Fine-grained tokens, with these settings:
- Resource owner: `ManjotSingh08x`
- Repository access: *Only select repositories* → `SocialDivine`
- Repository permissions → **Contents: Read-only**

Then clone, entering your username and pasting the token as the password:
```bash
git clone --branch drone-encoder-profiling --single-branch https://github.com/ManjotSingh08x/SocialDivine.git
```
If this gives `403 … Write access to repository not granted`, the token was accepted but can't read this repo. Recreate it with the settings above.

If the repo is already cloned on the Jetson, fetch and switch to the branch:

```bash
cd ~/SocialDivine
git fetch origin drone-encoder-profiling
git switch drone-encoder-profiling          # first time: git switch -c drone-encoder-profiling --track origin/drone-encoder-profiling
git pull
cd random-input-profile
```

Later, to pick up new changes: `cd ~/SocialDivine && git pull && cd random-input-profile`.

**If `git pull` asks for your username and token every time,** the clone uses HTTPS. Switch it to SSH with the deploy key from above (create and add the key first if you haven't):

```bash
cd ~/SocialDivine
git remote set-url origin git@github.com:ManjotSingh08x/SocialDivine.git
ssh -T git@github.com        # expect "Hi ManjotSingh08x/SocialDivine! You've successfully authenticated"
git pull                     # no prompt from now on
```

To keep HTTPS instead, `git config --global credential.helper 'cache --timeout=86400'` remembers the token in memory for 24 h. Avoid `credential.helper store` on a shared Jetson: it saves the token in plain text in `~/.git-credentials`.

## 4. Choose the base image (once)

The container's PyTorch must match the board's L4T release. That's the `REVISION` from step 2.

| `/etc/nv_tegra_release` | `BASE_IMAGE` |
|---|---|
| R36, REVISION 2.x | `dustynv/l4t-pytorch:r36.2.0` |
| R36, REVISION 3.x or 4.x | `dustynv/l4t-pytorch:r36.4.0` (the default) |

Check that the image pulls. It's several GB, so this also gets the slow download out of the way:

```bash
docker pull dustynv/l4t-pytorch:r36.4.0
```

If you need a different tag, edit `BASE_IMAGE` in `config.env` (`nano config.env`), or put `BASE_IMAGE=<tag>` in front of each `bash run.sh`.

## 5. Set up the Google Drive upload (once)

Results are uploaded with rclone. On the Jetson it runs from its Docker image, so you don't install it there.

1. **On the laptop**, install rclone (`sudo pacman -S rclone`, or see rclone.org/install), then run:
   ```bash
   rclone authorize "drive"
   ```
   Log in in the browser that opens, and copy the token JSON it prints, `{"access_token": ...}`.
2. **On the Jetson**:
   ```bash
   mkdir -p ~/.config/rclone
   docker run --rm -it --user "$(id -u):$(id -g)" -v ~/.config/rclone:/config/rclone rclone/rclone:1.68.2 config
   ```
   Answer the prompts:
   - `n` for a new remote
   - name: `gdrive`
   - storage: `drive`
   - client_id and client_secret: leave empty
   - scope: `1`
   - service_account_file: leave empty
   - edit advanced config: `n`
   - use web browser to authenticate: `n`
   - config_token: paste the token from the laptop
   - configure as a Shared Drive: `n`
   - then `y` to keep the remote and `q` to quit
3. Test it from the Jetson:
   ```bash
   docker run --rm --user "$(id -u):$(id -g)" -v ~/.config/rclone:/config/rclone rclone/rclone:1.68.2 lsd gdrive:
   ```
   It should list your Drive folders.

The laptop needs rclone only for `rclone authorize` in item 1. Getting results onto the laptop uses SSH (step 8), not Drive.

**Alternative: log in through an SSH tunnel.** Don't run `rclone authorize` on the Jetson by itself: its `http://127.0.0.1:53682/…` link points at the Jetson, so your laptop's browser can't open it. Forward the port instead:
1. Reconnect from the laptop with `ssh -L 53682:127.0.0.1:53682 <user>@<jetson-ip>`.
2. On the Jetson, run `rclone config`, either a host install (`sudo apt install rclone`) or the docker command above. Give the same answers, but say `y` to "use web browser / auto config".
3. Open the printed `http://127.0.0.1:53682/auth?…` link in your laptop's browser and log in. The tunnel carries the reply back to the Jetson.

To skip Drive entirely, put `UPLOAD=0` in front of `bash run.sh`. The results still reach the laptop over SSH (step 8).

## 6. Smoke test (about 5–10 minutes the first time, most of it the Docker build)

```bash
cd ~/SocialDivine/random-input-profile
SMOKE=1 MODELS=dinov3_s16 PRECISIONS=fp16 UPLOAD=0 bash run.sh
```

What happens:

1. **Checks.** It confirms JetPack 6 and Docker, then switches to 15 W, so **type your sudo password if asked**. It refuses to run if `jetson_clocks` has locked the clocks.
2. It prints `Running in the background; safe to disconnect` and starts showing the log.
3. **`Step 1/3`**: Docker build. The first build downloads the dinov2 and dinov3 source code. There are no weights.
4. **`Step 2/3`**: the run. You'll see a `[1/1] dinov3_s16 fp16 224x224 …` header, the load, warmup and timing lines, then a `result:` line.
5. **`Step 3/3`**: upload skipped, then `Done (exit 0)`.

Check the result:

```bash
column -s, -t < results/latest/results.csv | less -S
```

- `status` should be `ok`.
- `device` should be the Orin GPU, not `cpu`.
- **`gpu_util_mean`, `power_in_mean_mW` and `gpu_temp_max_C` should have numbers.** If they're blank, the board's `/sys` paths differ from the ones in `bench/sysfs_sampler.py`. Send the output of the commands below so the globs can be fixed. The latency and memory columns are valid either way.
  ```bash
  ls /sys/devices/platform/bus@0/ | grep gpu
  ls /sys/class/devfreq/
  ls /sys/bus/i2c/drivers/ina3221/*/hwmon/*/
  ```

When it works, test the upload by itself:

```bash
bash upload.sh results/latest
```

## 7. Full run (about 35–45 minutes)

```bash
cd ~/SocialDivine/random-input-profile
bash run.sh
```

It runs 2 input sizes (224×224 and 336×336) × 11 models × 2 precisions (fp32 and fp16), which is 44 runs. Each run times 100 images for at least 5 s, with a 5 s cooldown between runs. Each header shows `[k/44] … | elapsed | ETA | failed`.

**You can disconnect now.** Close the terminal, or press Ctrl-C to stop the log view. The run continues in the background. To check on it later:

```bash
ssh <user>@<jetson-ip>
cd ~/SocialDivine/random-input-profile
bash run.sh --attach
```

`--attach` shows the latest run's log from the start. When the run is over, it prints the exit code and where the results are.

Variations:

```bash
SMOKE=1 bash run.sh                                # every model, 10 images each, quick
INPUT_SIZES="336x336" bash run.sh                  # pipeline size only
PRECISIONS="fp16" MODELS="dinov3_s16 convnext_t" bash run.sh
INPUT_SIZES="336x336 448x448" NUM_IMAGES=200 bash run.sh
```

Don't start a second run while one is going, because two runs share the GPU and skew each other's numbers. To check whether a run is active: `docker ps` (a running container is named `rip_<stamp>`).

## 8. Get the results

With `UPLOAD=1` (the default), the run ends with `Uploaded to gdrive:drone-encoder-profiling/<host>_<stamp>`. The folder holds:

| File | Contents |
|---|---|
| `results.csv` | one row per (model, precision, input size) |
| `run_meta.json` | power mode before and after, clocks, commits, settings |
| `run.log` | the full console log |
| `tegrastats.log` | power, temperature and clocks for the whole run |

If the upload failed, the results are still on the Jetson. Retry with `bash upload.sh results/<host>_<stamp>`. The SSH copy below doesn't depend on the upload.

### Copy results to the laptop: `pull_results.sh` (recommended)

On the laptop, pass the Jetson's SSH target, i.e. the same `user@host` you SSH with, Tailscale name included:

```bash
cd SocialDivine/random-input-profile/analysis
bash pull_results.sh box@white
```

It copies every finished run from the Jetson's `~/SocialDivine/random-input-profile/results/` into `analysis/data/<host>_<stamp>/` using scp.
- Runs already copied are skipped, so running it again only fetches new runs. Use `FORCE=1 bash pull_results.sh box@white` to copy everything again.
- A run still in progress is skipped with a note. Pull again once it has finished.
- The `latest` shortcut is ignored, since it is only a pointer to one of the runs.
- Only the newest run: `bash pull_results.sh box@white latest`.
- One specific run, or a results folder somewhere other than `~/SocialDivine/random-input-profile/results`: give its path as the second argument, e.g. `bash pull_results.sh box@white '~/SocialDivine/random-input-profile/results/white_20261102_005348'`. Quote paths that start with `~` so the Jetson expands them, not your laptop. Don't type the square brackets from the usage line.

### Copy results by hand with scp

These are the same copies as manual commands. Run them **on the laptop**, from the repo root (`SocialDivine/`). They put the run straight into `analysis/data/`, where `analyze.py` looks.

**The latest run.** `results/latest` is only a shortcut to the newest `<host>_<stamp>` folder. Look up the real folder first, so the copy keeps its name: `analyze.py` labels runs by folder name, and copying `latest` itself would create a folder called `latest` that the next copy overwrites.

```bash
JETSON=<user>@<jetson-ip>                                  # e.g. box@192.168.1.50
RUN=$(ssh "$JETSON" 'readlink -f ~/SocialDivine/random-input-profile/results/latest')
echo "$RUN"                                                # e.g. /home/box/.../results/white_20261102_005348
mkdir -p random-input-profile/analysis/data
scp -r "$JETSON:$RUN" random-input-profile/analysis/data/
```

**A specific run:**
```bash
scp -r "$JETSON:~/SocialDivine/random-input-profile/results/white_20261102_005348" random-input-profile/analysis/data/
```

**Every run on the Jetson:**
```bash
scp -r "$JETSON:~/SocialDivine/random-input-profile/results/*_*" random-input-profile/analysis/data/
```

Check what arrived with `ls random-input-profile/analysis/data/`. Each run should be one `<host>_<stamp>` folder containing `results.csv`.

Smoke runs (`SMOKE=1`) end up in `analysis/data/` like any other run. Delete their folders before running `analyze.py` if you don't want them in the summary. You can identify one by `"smoke": "1"` in its `run_meta.json`.

## 9. Analyse on the laptop

```bash
cd SocialDivine/random-input-profile/analysis
source ~/Files/Code/InterIIT/SocialDivine/.venv/bin/activate   # the repo's single venv (setup: docs/dev_setup.md)
bash pull_results.sh box@white       # Jetson -> analysis/data/ over SSH (your user@host)
python analyze.py                    # -> analysis/out/
```

Open the files in `analysis/out/`:

| File | Contents |
|---|---|
| `summary.csv` | mean ± std, p99, memory, GPU utilisation, power and energy per model, size and precision |
| `latency.png`, `memory.png`, `gpu_util.png`, `energy.png`, `latency_vs_memory.png` | plots |
| `failed.csv` | runs that failed, e.g. out of memory |
| `issues.csv` | rows not run at 15 W, or where the GPU clock dropped (throttling). Re-run those configurations |

---

## Troubleshooting

| Message | Fix |
|---|---|
| `git clone`: `403 … Write access to repository not granted` | The token can't read this repo. Use a deploy key, or a token with the step 3 settings |
| `git clone`: `Remote branch drone-encoder-profiling not found` | The branch hasn't been pushed yet; run step 0 on the laptop |
| `git clone`: `Permission denied (publickey)` | The deploy key wasn't added to the repo, or a different key is in use. Check with `ssh -T git@github.com` |
| `power mode is '…', not 15W (the switch may need a reboot)` | `sudo reboot`, SSH back in, run again. The mode persists across reboots |
| `clocks are locked … run 'sudo jetson_clocks --restore'` | Run `sudo jetson_clocks --restore` (or reboot), then run again |
| `docker: permission denied` | Step 2: add yourself to the docker group, or use `DOCKER="sudo docker"` |
| `docker has no nvidia runtime` | Run `sudo apt install nvidia-container-toolkit`, then `sudo systemctl restart docker` |
| `CUDA is not available inside the container` | The `BASE_IMAGE` doesn't match the L4T release; see step 4 |
| Build fails at `FROM` | Wrong or unavailable `BASE_IMAGE` tag; see step 4 |
| `UPLOAD=1 but no rclone config` | Do step 5, or add `UPLOAD=0` |
| Rows with `status=failed`, `error=… code 137` | The process was killed for running out of memory. That model/size/precision doesn't fit; this is a valid result |
| `gpu_util_mean`, power or temperature columns blank | See the end of step 6 |
| `run.sh --attach` says the worker is not running and left no exit code | The Jetson rebooted or the run was killed. Partial results are in `results/latest/`; start again |
