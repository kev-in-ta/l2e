"""Headless L2E demo: mutual-information lidar/event-camera calibration on the sample data.

Steps:
  1. Locate the sample scenes (L2E_DATA, default /data/scenes); if absent, download the
     authors' sample_data.zip from Google Drive with gdown into a temporary directory.
  2. Sub-sample L2E_MAX_SCENES scenes (paper default: 40 of 93) and run optimize.py
     (SLSQP, bounded, axis-angle) from the CAD seed in config/config.json.
  3. Optionally (L2E_PERTURB=1) perturb the seed (+4 cm / -3 cm / +3 cm, 2 degrees about
     a random axis) and run optimize.py again from the perturbed seed.
  4. Check that each run lowers the negative MI score and that the perturbed run lands near
     the result of the first run; print "[demo] RESULT: PASS|FAIL" and exit 0|1.

Environment: L2E_DATA, L2E_MAX_SCENES (40 random scenes as in the paper; 0 = all 93),
L2E_SAMPLE_SEED (0), L2E_OPTIMIZER (SLSQP), L2E_PERTURB (1),
L2E_OUTPUT (default: a new temporary directory), L2E_TRANS_TOL (0.05 m), L2E_ROT_TOL (1.0 deg).
"""
import json
import os
import re
import shutil
import subprocess  # nosec B404
import sys
import tempfile
import zipfile
from pathlib import Path

import cv2
import gdown
import numpy as np

REPO = Path(__file__).resolve().parent.parent
GDRIVE_ID = "1QuxNBCBNYBv8LCTTewQFRE_vFg0PBBeS"


def log(msg):
    print(f"[demo] {msg}", flush=True)


def find_scenes(root):
    """Return the folder containing event/ and lidar/ below root, or None."""
    root = Path(root)
    for cand in (root, root / "scenes"):
        if (cand / "event").is_dir() and (cand / "lidar").is_dir():
            return cand
    return None


def get_data(work):
    scenes = find_scenes(os.environ.get("L2E_DATA", "/data/scenes"))
    if scenes is not None:
        log(f"using sample data in {scenes}")
        return scenes
    log("sample data not mounted; downloading sample_data.zip (282 MB) from Google Drive")
    zip_path = work / "sample_data.zip"
    gdown.download(id=GDRIVE_ID, output=str(zip_path), quiet=True)
    with zipfile.ZipFile(zip_path) as archive:
        archive.extractall(work / "sample")
    zip_path.unlink()
    scenes = find_scenes(work / "sample")
    if scenes is None:
        raise RuntimeError("downloaded archive has no scenes/event + scenes/lidar folders")
    return scenes


def subset(scenes, work, max_scenes):
    if max_scenes <= 0:
        return scenes
    sub = work / "subset"
    stems = sorted(p.stem for p in (scenes / "event").glob("*.png"))
    if max_scenes < len(stems):
        # random sub-sample, as in the paper (40 of the 93 scenes by default)
        rng = np.random.default_rng(int(os.environ.get("L2E_SAMPLE_SEED", "0")))
        stems = sorted(rng.choice(stems, size=max_scenes, replace=False).tolist())
    for kind, ext in (("event", "png"), ("lidar", "txt")):
        (sub / kind).mkdir(parents=True, exist_ok=True)
        for stem in stems:
            (sub / kind / f"{stem}.{ext}").symlink_to(scenes / kind / f"{stem}.{ext}")
    log(f"using {len(stems)} scenes: {' '.join(stems)}")
    return sub


def run_optimize(name, seed_cfg, scenes, out_root, optimizer):
    """Run optimize.py in a work dir whose config/ holds seed_cfg; return parsed results."""
    run_dir = out_root / name
    (run_dir / "config").mkdir(parents=True)
    shutil.copy(REPO / "config" / "optimizer.json", run_dir / "config" / "optimizer.json")
    with open(run_dir / "config" / "config.json", "w", encoding="utf-8") as fio:
        json.dump(seed_cfg, fio, indent=2)
    cmd = [
        sys.executable, str(REPO / "optimize.py"),
        str(scenes / "event"), str(scenes / "lidar"), str(run_dir / "result"),
        "--optimizer", optimizer,
    ]
    log(f"[{name}] {' '.join(cmd)}")
    # fixed argv (the repository's own optimize.py), no shell
    proc = subprocess.run(  # nosec B603
        cmd, cwd=run_dir, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, check=False
    )
    (run_dir / "optimize.log").write_text(proc.stdout, encoding="utf-8")
    # keep the console short: drop tqdm and per-evaluation MI lines
    for line in proc.stdout.splitlines():
        if "it/s]" in line or "s/it]" in line or "MI Score" in line:
            continue
        print(f"  {line}", flush=True)
    if proc.returncode != 0:
        raise RuntimeError(f"optimize.py exited with {proc.returncode}")
    initial = float(re.search(r"Initial function value:\s*(\S+)", proc.stdout).group(1))
    results = sorted((run_dir / "result").glob("*.json"))
    with open(results[-1], "r", encoding="utf-8") as fio:
        res = json.load(fio)
    n_eval = proc.stdout.count("MI Score")
    return {"initial": initial, "final": float(res["fun"]), "x": np.array(res["x"]),
            "time": res["time"], "scenes": len(res["scenes"]), "evals": n_eval, "file": results[-1]}


def rot_angle_deg(rvec_a, rvec_b):
    r_a, _ = cv2.Rodrigues(np.asarray(rvec_a, dtype=float))
    r_b, _ = cv2.Rodrigues(np.asarray(rvec_b, dtype=float))
    cos = (np.trace(r_a.T @ r_b) - 1.0) / 2.0
    return float(np.rad2deg(np.arccos(np.clip(cos, -1.0, 1.0))))


def report(name, res, seed):
    x = res["x"]
    log(f"[{name}] scenes={res['scenes']} evals={res['evals']} time={res['time']:.1f}s "
        f"MI {res['initial']:.6f} -> {res['final']:.6f}")
    log(f"[{name}] t = [{x[0]:.4f}, {x[1]:.4f}, {x[2]:.4f}] m, rvec = [{x[3]:.4f}, {x[4]:.4f}, {x[5]:.4f}] rad; "
        f"change from seed: {np.linalg.norm(x[:3] - seed[:3]) * 100:.2f} cm, "
        f"{rot_angle_deg(x[3:], seed[3:]):.3f} deg")


def main():
    optimizer = os.environ.get("L2E_OPTIMIZER", "SLSQP")
    max_scenes = int(os.environ.get("L2E_MAX_SCENES", "40"))
    perturb = os.environ.get("L2E_PERTURB", "1") == "1"
    trans_tol = float(os.environ.get("L2E_TRANS_TOL", "0.05"))
    rot_tol = float(os.environ.get("L2E_ROT_TOL", "1.0"))

    work = Path(tempfile.mkdtemp(prefix="l2e_demo_"))
    out_root = Path(os.environ["L2E_OUTPUT"]) if os.environ.get("L2E_OUTPUT") else work / "runs"
    out_root.mkdir(parents=True, exist_ok=True)
    log(f"outputs in {out_root}")

    scenes = subset(get_data(work), work, max_scenes)

    with open(REPO / "config" / "config.json", "r", encoding="utf-8") as fio:
        cfg = json.load(fio)
    cam = cfg["cam"]
    cad_seed = np.array([cam["x"], cam["y"], cam["z"]] + cam["Rodrigues"], dtype=float)

    ok = True
    runs = {}
    res = run_optimize("cad_seed", cfg, scenes, out_root, optimizer)
    report("cad_seed", res, cad_seed)
    runs["cad_seed"] = res
    ok &= res["final"] < res["initial"]

    if perturb:
        rng = np.random.default_rng(0)
        axis = rng.normal(size=3)
        axis /= np.linalg.norm(axis)
        r_seed, _ = cv2.Rodrigues(cad_seed[3:])
        r_delta, _ = cv2.Rodrigues(axis * np.deg2rad(2.0))
        rvec, _ = cv2.Rodrigues(r_delta @ r_seed)
        pcfg = json.loads(json.dumps(cfg))
        pcfg["cam"]["x"] = cam["x"] + 0.04
        pcfg["cam"]["y"] = cam["y"] - 0.03
        pcfg["cam"]["z"] = cam["z"] + 0.03
        pcfg["cam"]["Rodrigues"] = rvec.ravel().tolist()
        p_seed = np.array([pcfg["cam"]["x"], pcfg["cam"]["y"], pcfg["cam"]["z"]] + pcfg["cam"]["Rodrigues"])
        log(f"perturbed seed: {np.linalg.norm(p_seed[:3] - cad_seed[:3]) * 100:.2f} cm, "
            f"{rot_angle_deg(p_seed[3:], cad_seed[3:]):.3f} deg away from the CAD seed")
        pres = run_optimize("perturbed_seed", pcfg, scenes, out_root, optimizer)
        report("perturbed_seed", pres, p_seed)
        runs["perturbed_seed"] = pres
        ref = res["x"]
        d_t = np.linalg.norm(pres["x"][:3] - ref[:3])
        d_r = rot_angle_deg(pres["x"][3:], ref[3:])
        d_t0 = np.linalg.norm(p_seed[:3] - ref[:3])
        d_r0 = rot_angle_deg(p_seed[3:], ref[3:])
        log(f"perturbed run vs CAD-seed result: {d_t0 * 100:.2f} cm / {d_r0:.3f} deg before, "
            f"{d_t * 100:.2f} cm / {d_r:.3f} deg after optimization (tol {trans_tol * 100:.1f} cm / {rot_tol:.2f} deg)")
        ok &= pres["final"] < pres["initial"]
        ok &= d_r <= rot_tol and d_t <= trans_tol

    summary = {k: {"initial_mi": v["initial"], "final_mi": v["final"], "x": v["x"].tolist(),
                   "scenes": v["scenes"], "time_s": v["time"], "result_file": str(v["file"])}
               for k, v in runs.items()}
    with open(out_root / "demo_summary.json", "w", encoding="utf-8") as fio:
        json.dump(summary, fio, indent=2)
    log(f"summary written to {out_root / 'demo_summary.json'}")
    log(f"RESULT: {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
