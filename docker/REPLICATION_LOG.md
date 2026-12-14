---
venue: ICRA
year: 2023
repo: kev-in-ta__l2e
url: https://github.com/kev-in-ta/l2e
commit: 5e632c5
paper: "L2E: Lasers to Events for 6-DoF Extrinsic Calibration of Lidars and Event Cameras"
languages: Python
ros: none (extract.py needs ROS 1 Noetic rosbag; not containerized)
upstream_docker: none
replication_files: Dockerfile, .dockerignore, docker/run_demo.sh, docker/demo.py
base_image: python:3.8-slim-bullseye
gpu_required: "no"
data: downloaded authors' sample_data.zip (Google Drive, 282 MB, 93 event/lidar scenes; gdown inside the container if not mounted)
demo: MI-maximization lidar/event-camera extrinsic calibration (optimize.py, SLSQP) on 40 random sample scenes from the CAD seed and from a perturbed seed (5.8 cm, 2 deg); checks MI improves and the perturbed run converges back
run_command: docker build -t osrr/kev-in-ta__l2e:demo . && docker run --rm --cpus=3 -e NVIDIA_VISIBLE_DEVICES=void osrr/kev-in-ta__l2e:demo
result: partial
result_detail: "40 scenes: -MI -0.3406 -> -0.3649 (CAD seed); perturbed seeds (5.3-12.6 cm, 2.1-3.1 deg) converge to 0.07-0.22 deg / 0.9-3.2 cm of the CAD-seed result; spread over 6 runs 0.27 deg max, translation std 0.6-1.1 cm per axis (paper 0.04 deg / 3 mm); 93 scenes in 22 min; RESULT: PASS"
fixes: opencv-python==4.5.5.64 replaced by opencv-python-headless==4.5.5.64 (bullseye apt mirrors return 404 for libgl1/libglib2.0-0); config/ is read relative to cwd, so demo runs optimize.py in a work dir with a config copy (needed for perturbed seeds)
image_size: 481 MB
build_minutes: 1
work_minutes: 85
date: "2026-12-14"
---

## Summary

L2E calibrates a lidar to an event camera by maximizing the mutual information (MI) between projected lidar intensities and "laser images" (accumulated events triggered by the lidar's 905 nm returns). The optimization code (`optimize.py` + `utilities.py`, pure Python) was containerized on `python:3.8-slim` with the repository's pinned versions and run on the authors' 93-scene sample data. It runs unchanged and reproduces the paper's qualitative claims: the bounded SLSQP optimizer raises the MI from the CAD seed and has a convergence basin that brings perturbed seeds (up to 12.6 cm / 3.1 deg off) back to the same extrinsics, with rotation agreeing to within 0.27 deg across all runs. Translation is less consistent than the paper reports (std 0.6-1.1 cm per axis over 6 runs vs. 3 mm over 40 noisy runs in the paper), so the result is logged as `partial`. The rosbag extraction step (`extract.py`, ROS 1) was not run; the sample data are already extracted.

## Repository

- `optimize.py` (fire CLI; reads `config/config.json` intrinsics + CAD seed and `config/optimizer.json` relative to the cwd; writes a timestamped JSON with the optimized `x` and `fun` = -MI), `utilities.py` (projection, joint histograms, KDE smoothing, MI), `extract.py` (rosbag -> `event/*.png`, `lidar/*.txt`; needs `rosbag`, `sensor_msgs`).
- `requirements.txt` (Python 3.8 pins: numpy 1.22.3, scipy 1.8.0, opencv-python 4.5.5.64, fire, tqdm, ...), `environment.txt` (conda explicit list with ROS for extraction). No tests, no Docker, no GPU, no neural networks. Last commit "Rotation-only support." (5e632c5).

## Steps

1. Read README/code. The sample data link (`gdown 1QuxNBCBNYBv8LCTTewQFRE_vFg0PBBeS`) still works: 282 MB zip, `scenes/event/sceneNN.png` (1280x720) and `scenes/lidar/sceneNN.txt` (~75k points, x,y,z,intensity), 93 scenes.
2. `Dockerfile` on `python:3.8-slim-bullseye`. First attempt installed `libgl1 libglib2.0-0` for the GUI OpenCV wheel: `404 Not Found ... bullseye-security/main amd64 libglapi-mesa` (bullseye has left the main mirrors). Fix: no apt at all; install every pin from `requirements.txt` except `opencv-python`, which is replaced by the same version of `opencv-python-headless`, plus `gdown==5.2.0`. Image 481 MB, build < 1 min. Runs as non-root user `l2e`.
3. `docker/demo.py` (wrapped by `docker/run_demo.sh`, the image's CMD): finds the data in `L2E_DATA` or downloads it with the gdown Python API into a temp dir; sub-samples 40 of 93 scenes (the paper's default, fixed RNG seed); runs `optimize.py` as a subprocess in a work dir holding a copy of `config/` (needed because `optimize.py` reads `config/` relative to the cwd), first from the CAD seed and then from a perturbed seed (+4/-3/+3 cm, 2 deg about a random axis); PASS if both runs lower -MI and the perturbed run ends within 5 cm / 1 deg of the CAD-seed result. pyflakes and bandit clean.
4. Smoke tests with 5 scenes (~1 min per optimization) and a 2-3 scene run without a data mount (gdown download inside the container) both PASS.
5. A first full 93-scene run was killed externally (exit 137) after 19 min, with no OOM (host had > 100 GB free); re-run completed (below). Ran the default 40-scene demo and the 93-scene CAD-seed run in parallel (`--cpus=3` each), then three more perturbed-seed runs on the same 40 scenes with uniform perturbations as in the paper (translation +-10 cm per axis, rotation +-0.05 rad per axis, half the paper's 0.1 rad because `optimize.py`'s default bounds are +-5 deg around the seed), calling `optimize.py` directly.
6. Paper numbers (arXiv 2207.01009v5): no ground-truth extrinsics; evaluation via MI on held-out scenes (Table III, ours 0.441 vs uncalibrated 0.288), SLSQP runtime 134 +- 25 s on 40 scenes (Table II), and robustness to perturbed seeds: rotation std 0.0007 rad (0.04 deg), translation std 3 mm over 40 runs.

All containers ran with `--cpus=3` and `-e NVIDIA_VISIBLE_DEVICES=void`; nothing to compile, so no parallel build jobs (pip only).

## Result

Default demo (40 scenes, `docker run --rm --cpus=3 -e NVIDIA_VISIBLE_DEVICES=void -v <data>:/data:ro osrr/kev-in-ta__l2e:demo`, 23 min):

```
[demo] using 40 scenes: scene01 scene02 scene03 scene05 ... scene90 scene92
[demo] [cad_seed] scenes=40 evals=300 time=509.4s MI -0.340556 -> -0.364928
[demo] [cad_seed] t = [0.1869, 0.0007, -0.0332] m, rvec = [1.2032, -1.2077, 1.2140] rad; change from seed: 1.69 cm, 0.375 deg
[demo] perturbed seed: 5.83 cm, 2.000 deg away from the CAD seed
[demo] [perturbed_seed] scenes=40 evals=505 time=844.7s MI -0.254714 -> -0.361709
[demo] [perturbed_seed] t = [0.1949, -0.0281, -0.0208] m, rvec = [1.2003, -1.2055, 1.2168] rad; change from seed: 3.31 cm, 2.131 deg
[demo] perturbed run vs CAD-seed result: 5.30 cm / 2.078 deg before, 3.24 cm / 0.221 deg after optimization (tol 5.0 cm / 1.00 deg)
[demo] RESULT: PASS
```

All 93 scenes, CAD seed (22 min): `MI -0.338491 -> -0.362770`, t = [0.1830, 0.0007, -0.0435] m, rvec = [1.2033, -1.2079, 1.2128].

Extra perturbed seeds (40 scenes, `optimize.py` directly, 9-17 min each):

| run | seed offset vs CAD-seed result | final offset | -MI initial -> final |
|---|---|---|---|
| p1 | 12.55 cm, 3.05 deg | 0.89 cm, 0.096 deg | -0.1705 -> -0.3641 |
| p2 | 7.72 cm, 2.54 deg | 1.93 cm, 0.171 deg | -0.2164 -> -0.3634 |
| p3 | 10.68 cm, 2.30 deg | 1.01 cm, 0.072 deg | -0.1520 -> -0.3647 |

Over the 6 solutions (CAD-seed 40, demo perturbed, full 93, p1-p3): mean t = [0.184, -0.008, -0.032] m, std 0.59 / 1.06 / 0.74 cm per axis; largest pairwise rotation difference 0.265 deg. Runtime of SLSQP on 40 scenes: 8.5-17 min on 3 shared cores (paper 134 s on its machine).

## How to reproduce

```bash
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/kev-in-ta__l2e.git
cd kev-in-ta__l2e
docker build -t osrr/kev-in-ta__l2e:demo .
# downloads the sample data (282 MB) inside the container, ~25 min on 3 cores
docker run --rm --cpus=3 -e NVIDIA_VISIBLE_DEVICES=void osrr/kev-in-ta__l2e:demo
# or with the data unzipped on the host (<data>/scenes/{event,lidar}) and results kept in <out>
docker run --rm --cpus=3 -e NVIDIA_VISIBLE_DEVICES=void -u "$(id -u):$(id -g)" \
  -v <data>:/data:ro -v <out>:/out -e L2E_OUTPUT=/out osrr/kev-in-ta__l2e:demo
# all 93 scenes, CAD seed only
docker run --rm --cpus=3 -e NVIDIA_VISIBLE_DEVICES=void -v <data>:/data:ro \
  -e L2E_MAX_SCENES=0 -e L2E_PERTURB=0 osrr/kev-in-ta__l2e:demo
# quick smoke test (~2-3 min)
docker run --rm --cpus=3 -e NVIDIA_VISIBLE_DEVICES=void -v <data>:/data:ro -e L2E_MAX_SCENES=5 osrr/kev-in-ta__l2e:demo
```

## Limitations / notes

- **Why partial:** the method ran in full on the authors' data and the convergence claim holds, but the translation repeatability (0.6-1.1 cm std per axis, final offsets up to 3.2 cm) is 2-3.5x worse than the paper's 3 mm, with only 6 runs instead of 40 and some runs on different scene sets. Rotation (max 0.27 deg spread) is closer to, but still above, the paper's 0.04 deg std. The paper's held-out MI evaluation (Table III) was not reproduced; there is no ground truth extrinsic.
- `extract.py` (rosbag -> image/scan) was not containerized or run; it needs ROS 1 and the separate sample rosbag. The bundled sample data are already in the extracted format.
- `optimize.py` with `--bounded False` would fail with `NameError` (`bounds` is only defined in the bounded branch); not used by the demo, upstream code untouched.
- `optimize.py` reads `config/` relative to the working directory; the image's WORKDIR is the repo, and the demo creates per-run work dirs with a config copy.
- CPU only; no GPU path exists or is needed.
