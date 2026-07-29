# ICTP Downscaling Hackathon — Student Kit

Train a deep learning model for statistical downscaling of **precipitation** over **New Zealand**, then submit predictions for the **Perfect Interpolation** experiment (2041–2060).

Evaluation and the leaderboard are run by the organizers. Your deliverable is a single NetCDF file.

## Exercise summary

| Item | Value |
|------|-------|
| Domain | New Zealand (NZ) |
| Variable | Precipitation (`pr`, mm/day) |
| Training experiment | RCM Emulator (`Emulator_hist_future`) |
| Training period | 1961–1980 + 2080–2099 |
| Evaluation | Perfect Interpolation, mid-century 2041–2060 |
| Predictors at test time | Perfect (coarsened RCM), ACCESS-CM2 |

Your goal: learn the mapping from coarse predictors (16×16, 15 atmospheric variables) to high-resolution daily precipitation (128×128).

## 1. Data

Student data on Leonardo:

```
$WORK/NZ_domain_student
```

Layout:

```
NZ_domain_student/
├── train/Emulator_hist_future/
│   ├── predictors/ACCESS-CM2_1961-1980_2080-2099.nc
│   ├── predictors/Static_fields.nc          # optional orography
│   └── target/pr_tasmax_ACCESS-CM2_1961-1980_2080-2099.nc
└── test/mid_century/predictors/perfect/ACCESS-CM2_2041-2060.nc
```

**You do not receive** the mid-century ground-truth target; that is used only for evaluation.

### Quick inspection with xarray

```python
import os
import xarray as xr

data_root = os.path.expandvars("$WORK/NZ_domain_student")
predictors = xr.open_dataset(f"{data_root}/train/Emulator_hist_future/predictors/ACCESS-CM2_1961-1980_2080-2099.nc")
target = xr.open_dataset(f"{data_root}/train/Emulator_hist_future/target/pr_tasmax_ACCESS-CM2_1961-1980_2080-2099.nc")
print(predictors.dims)   # time=14600, lat=16, lon=16
print(target["pr"].dims) # time=14600, lat=128, lon=128
```

## 2. Install dependencies (Leonardo)

These steps assume you already have a Conda init script at `$HOME/Conda_init.txt`.
If you do not, copy `testing-Jupyter/Conda_init.txt` from
[Accessing_Leonardo](https://github.com/Sera91/Accessing_Leonardo/) into your home directory.

### One-time environment setup (login node)

```bash
source $HOME/Conda_init.txt
module purge
module load profile/deeplrn
module load cuda/11.8
module load gcc/11.3.0

cd ICTP-Downscaling-Hackathon-student

conda create -n ictp-hackathon python=3.10 pip -y
conda activate ictp-hackathon

pip install --upgrade pip setuptools wheel
pip install -r requirements/torch-cu118.txt   # PyTorch CUDA 11.8 wheels
pip install -r requirements.txt
```

Use `requirements/torch-cu118.txt` rather than a plain `pip install torch` — default wheels may pull a newer CUDA build that fails on Leonardo’s driver.

### Access a GPU compute node
To access a GPU compute node in Leonardo with a trial account you must run the following in the login node:

```bash
srun -A tra26_ictpai   -p boost_usr_prod   --gres=gpu:1   --time=01:00:00   -N 1   --ntasks-per-node=1   --cpus-per-task=8   --pty bash
```

Once you have passed the queue you will get access to a node with one A100 GPU.

### Activate on a GPU compute node

After `salloc` / `srun` (or inside a batch job), load the same modules and activate the env:

```bash
source $HOME/Conda_init.txt
module purge
module load profile/deeplrn
module load cuda/11.8
module load gcc/11.3.0
conda activate ictp-hackathon
```

## 3. Train a baseline model

We provide a minimal **DeepESD-style CNN** in [`model.py`](model.py). You are encouraged to improve it (deeper network, orography, different loss for precipitation, etc.).

Give each training run a **model name**. Artifacts are stored under `outputs/<model-name>/` so you can keep several models side by side:

```bash
python train.py \
  --data-root $WORK/NZ_domain_student \
  --model-name baseline_cnn \
  --epochs 10 \
  --output-dir outputs
```

This saves:

- `outputs/baseline_cnn/model.pt` — model weights
- `outputs/baseline_cnn/predictor_stats.nc` — normalization statistics
- `outputs/baseline_cnn/training_meta.json` — metadata

Train another variant with a different `--model-name` (e.g. `deepesd_v2`) when you experiment.

## 3.1 Evaluate your model internally

If you want to plot some maps or run some evaluation in your model you can see some examples on how to do it in the officla CORDEX-ML-Bench repository: https://github.com/WCRP-CORDEX/ml-benchmark/

## 4. Generate your submission

Select which trained model to use with `--model-name`, then write a single NetCDF **in your working directory**:

```bash
python make_submission.py \
  --data-root $WORK/NZ_domain_student \
  --model-name baseline_cnn \
  --team-name my_team \
  --output-dir submissions
```

`--model-name` must match a folder under `outputs/` from a previous `train.py` run.

Output: `submissions/my_team.nc`

## 5. Check your submission

Before transferring the file, validate the format:

```bash
python check_submission.py submissions/my_team.nc \
  --data-root $WORK/NZ_domain_student
```

The checker verifies:

- File is readable NetCDF
- Variable `pr` with dims `(time, lat, lon)`
- 7300 time steps, 128×128 grid
- Coordinates match the training-target reference grid
- Values are finite and plausible

## 6. Submit

Once the checker passes, copy your file into the shared submissions folder:

```bash
cp submissions/my_team.nc $WORK/hackathon-submissions/
```

Ranking is done by the organizers against the held-out mid-century target.

## Submission requirements

| Requirement | Value |
|-------------|-------|
| Filename | `<team_name>.nc` |
| Variable | `pr` only |
| Units | mm/day |
| Time steps | 7300 (2041–2060) |
| Spatial grid | 128 × 128 lat/lon |

## Files in this repository

| File | Purpose |
|------|---------|
| `model.py` | Baseline PyTorch CNN |
| `train.py` | Training script |
| `make_submission.py` | Generate submission NetCDF |
| `check_submission.py` | Validate submission before sending |
| `requirements.txt` | Scientific Python dependencies |
| `requirements/torch-cu118.txt` | PyTorch CUDA 11.8 wheels for Leonardo |
