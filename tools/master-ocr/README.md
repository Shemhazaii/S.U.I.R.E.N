# MASTER OCR sidecar (Western lettering)

OCR backend for the Rust engine used by the `ocr=master` job option
(dropdown "MASTER" in the upload form). Recognition runs here, in Python,
because the MASTER model (MMOCR 1.x) is not ONNX-exportable; the engine
crate `crates/modules/ocr/master` just POSTs textline crops to this HTTP
service.

## One-time env setup (version matrix is fussy — verified 2026-12-10)

```bash
python3.10 -m venv ~/Projects/mmocr1-env
source ~/Projects/mmocr1-env/bin/activate
pip install -U pip wheel
pip install torch==2.0.1+cpu torchvision==0.15.2+cpu -f https://download.pytorch.org/whl/torch_stable.html
pip install numpy==1.26.4
pip install mmengine
pip install mmcv==2.0.1 -f https://download.openmmlab.com/mmcv/dist/cpu/torch2.0.0/index.html
pip install mmdet==3.1.0        # mmocr 1.0.1 requires mmdet<3.2; mmdet 3.1 requires mmcv<2.1
pip install mmocr==1.0.1
pip install "opencv-python-headless==4.9.0.80" scikit-image==0.21.0 wordfreq fastapi uvicorn
```

Pitfalls learned the hard way:
- mmocr 1.0.1 ↔ mmdet [3.0,3.2) ↔ mmcv [2.0.0rc4,2.1.0) ↔ openmmlab wheels
  only exist for cpu/torch2.0.0 at that mmcv version — pin exactly this matrix.
- Do NOT use the 0.6-era stack (torch 1.12 wheels need `patchelf --clear-execstack`
  on modern kernels; uni-ocr/tesseract OSD SIGSEGVs on small crops).
- `numpy<2` (mmcv 2.0 wheels are numpy-1.x builds) and opencv-python-headless 4.9
  (opencv >=4.10 wheels assume numpy>=2).

## Weights

Base zoo model (public):

```bash
mkdir -p ~/Projects/mmocr-poc/weights
curl -L -o ~/Projects/mmocr-poc/weights/master_zoo.pth \
  https://download.openmmlab.com/mmocr/textrecog/master/master_resnet31_12e_st_mj_sa/master_resnet31_12e_st_mj_sa_20220915_152443-f4a5cabc.pth
git clone --depth 1 --branch v1.0.1 https://github.com/open-mmlab/mmocr ~/Projects/mmocr-repo
```

The comics fine-tuned MASTER from COMICS TEXT+ would be better, but its Drive
folders are currently sign-in gated (see gsoykan/comics_text_plus#2).

## Run

```bash
cd tools/master-ocr
source ~/Projects/mmocr1-env/bin/activate
./run.sh        # serves http://127.0.0.1:8899
```

Engine picks it up via `MASTER_OCR_URL` (default `http://127.0.0.1:8899/ocr`)
when a job sends `ocr=master`. Not bundled in the desktop AppImage — dev
stack / headless only.
