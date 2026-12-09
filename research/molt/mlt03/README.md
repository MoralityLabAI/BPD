# MLT-03

[Protocol](PROTOCOL.md) and [registration](REGISTRATION.json) freeze the development-only experiment. See [MLT-02](https://github.com/MoralityLabAI/BPD/tree/c3f24cf6e21651361cb34f66a312c1f2baa1998b/research/molt/mlt02) for its predecessor.

Run from root after the MLT01 source preparation:

```sh
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r research/molt/mlt01/requirements.txt
python research/molt/mlt01/prepare_sources.py /tmp/mlt03-upstream
export MOLT_SOURCE=/tmp/mlt03-upstream
python -m unittest discover -s research/molt/mlt03 -p 'test_*.py' -v
python research/molt/mlt03/run.py --arm umolt --output /tmp/mlt03-umolt --workers 2
```
Repeat for residual, molt_r, molt_kv. The hosted matrix preserves weights, logits, geometry, planner receipts, roster, hashes and failed runs. No cross-host checkpoint replay is registered.
