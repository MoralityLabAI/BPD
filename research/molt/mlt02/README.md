# MLT-02 development pilot

Read [PROTOCOL.md](PROTOCOL.md) and [REGISTRATION.json](REGISTRATION.json). This branch extends the [MLT-01 bundle](https://github.com/MoralityLabAI/BPD/tree/39d23ce29a90908e0cb39e8036f34e7061e915bb/research/molt/mlt01), with its original numerical and scientific failure receipts intact.

Run from repository root:
```sh
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r research/molt/mlt01/requirements.txt
python research/molt/mlt01/verify_bundle.py
python research/molt/mlt01/prepare_sources.py /tmp/mlt02-upstream
export MOLT_SOURCE=/tmp/mlt02-upstream
python -m unittest discover -s research/molt/mlt02 -p 'test_*.py' -v
python research/molt/mlt02/run.py --arm umolt --output /tmp/mlt02-umolt --workers 2
```

Repeat for residual, molt_r and molt_kv. The registered gate can block an arm before development fits. The workflow archives per-arm results, including failures, with SHA-256 manifests. The training budget is chosen from calibration-only outcomes, independently for each architecture. The protocol intentionally remains a pilot with a 14-contrast family and no authorized confirmation data.
