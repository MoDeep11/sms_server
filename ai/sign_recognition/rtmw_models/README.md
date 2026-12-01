# RTMW extraction assets

Run `python ai/scripts/download_rtmw_models.py --download` from the repository root.
The script pins the exact `person.onnx` (YOLOX-M) and `rtmw.onnx` (RTMW-x 384x288)
used by the 15fps dataset extraction. URLs and SHA256 values are recorded in
`ai/config/cv-deployment.json`. Both files are gitignored and prepared before
building the CV image. No automatic startup download is performed.
