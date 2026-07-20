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
/leonardo/home/userexternal/jgonzal4/NZ_domain_student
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
import xarray as xr

data_root = "/leonardo/home/userexternal/jgonzal4/NZ_domain_student"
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

```bash
python train.py \
  --data-root /leonardo/home/userexternal/jgonzal4/NZ_domain_student \
  --epochs 10 \
  --output-dir outputs
```

This saves:

- `outputs/model.pt` — model weights
- `outputs/predictor_stats.nc` — normalization statistics
- `outputs/training_meta.json` — metadata

## 4. Generate your submission

Run inference on the **mid-century perfect predictors** and write a single NetCDF:

```bash
python make_submission.py \
  --data-root /leonardo/home/userexternal/jgonzal4/NZ_domain_student \
  --model-dir outputs \
  --team-name my_team \
  --output-dir submissions
```

Output: `submissions/my_team.nc`

## 5. Check your submission

Before sending the file to the organizers, validate it:

```bash
python check_submission.py submissions/my_team.nc \
  --data-root /leonardo/home/userexternal/jgonzal4/NZ_domain_student
```

The checker verifies:

- File is readable NetCDF
- Variable `pr` with dims `(time, lat, lon)`
- 7300 time steps, 128×128 grid
- Coordinates match the training-target reference grid
- Values are finite and plausible

## 6. Submit

Send `my_team.nc` to the organizers (email, shared folder, etc.). Ranking is done by the organizers against the held-out mid-century target.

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
