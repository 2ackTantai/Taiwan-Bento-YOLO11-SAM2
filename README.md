# Taiwan-Bento-YOLO11-SAM2
Taiwan Bento Food Detection and Segmentation using YOLO11n and SAM2.

## Python dependencies

Use Python 3.10 or newer for all scripts. From the repository root, create
a virtual environment and install the dependencies on macOS or Linux.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

For NCNN export or the generated NCNN example, install
`python -m pip install -r requirements-ncnn.txt`. This includes the base
dependencies, the PNNX converter and the NCNN runtime.

Model weights are separate from Python packages. Use `git lfs pull`
to fetch tracked weights. The default YOLO inference path in
`merged_bento_v2/src/yolo_detect.py` points to a local training run.
