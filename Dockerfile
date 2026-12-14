# L2E: Lasers to Events for 6-DoF Extrinsic Calibration of Lidars and Event Cameras (ICRA 2023)
# Headless, CPU-only replication image for the mutual-information calibration (optimize.py).
#
# Build:
#   docker build -t osrr/kev-in-ta__l2e:demo .
# Run the demo (~25 min on 3 cores; downloads the authors' 282 MB sample_data.zip from Google Drive with gdown,
# runs optimize.py on the event/lidar scenes and prints "[demo] RESULT: PASS|FAIL"):
#   docker run --rm -e NVIDIA_VISIBLE_DEVICES=void osrr/kev-in-ta__l2e:demo
# With the sample data already unzipped on the host (folder containing scenes/event and scenes/lidar):
#   docker run --rm -e NVIDIA_VISIBLE_DEVICES=void -v <data>:/data:ro osrr/kev-in-ta__l2e:demo
# Options (environment variables, see docker/demo.py):
#   L2E_DATA [/data/scenes]  L2E_MAX_SCENES [40 random scenes, 0 = all 93]  L2E_SAMPLE_SEED [0]  L2E_OPTIMIZER [SLSQP]
#   L2E_PERTURB [1 = second run from a perturbed seed]  L2E_OUTPUT [temporary directory]
# Run optimize.py by hand:
#   docker run --rm -e NVIDIA_VISIBLE_DEVICES=void -u "$(id -u):$(id -g)" -v <data>:/data:ro -v <out>:/out \
#     osrr/kev-in-ta__l2e:demo \
#     python3 optimize.py /data/scenes/event /data/scenes/lidar /out
FROM python:3.8-slim-bullseye

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /opt/l2e
COPY requirements.txt /opt/l2e/requirements.txt
# requirements.txt pins the GUI wheel opencv-python==4.5.5.64, which needs libGL/glib from apt
# (Debian bullseye has left the main mirrors, so apt-get fails); install the identical headless
# build instead and keep every other pin.
RUN grep -v '^opencv-python==' requirements.txt > /tmp/requirements.docker.txt \
    && pip install -r /tmp/requirements.docker.txt opencv-python-headless==4.5.5.64 gdown==5.2.0 \
    && rm /tmp/requirements.docker.txt

COPY . /opt/l2e
RUN chmod +x /opt/l2e/docker/run_demo.sh \
    && useradd --create-home --uid 1000 l2e

USER l2e
CMD ["/opt/l2e/docker/run_demo.sh"]
