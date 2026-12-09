# Local runtime availability audit

The Python environment used for the recorded CUDA and CPU engineering tests
has PyTorch but does not expose `transformers`, `diffusers`, `safetensors`,
`huggingface_hub` or `theta`. Its synthetic Theta adapter intentionally bypassed
those missing packages; that smoke did not establish the pretrained loader.

An existing Windows environment at `D:\venvs\jrpg-voice` contains PyTorch
2.7.1+cu126, Transformers 5.2.0, Diffusers 0.29.0, Safetensors 0.5.3 and
Hugging Face Hub 1.33.0. With offline settings and CUDA hidden, importing
`AutoModel`, `AutoTokenizer` and the `Qwen3Model` class passed. This was only
an import check: it did not load a tokenizer, checkpoint or model, exercise
the embedding pipeline, or test GPU compatibility. Its CPU supervisor
recorded a maximum sampled GPU temperature of 78 C and exit 0.

Importing the pinned Theta source in the same environment failed: Diffusers
0.29.0 imports `FLAX_WEIGHTS_NAME` from Transformers, where it is unavailable
in the installed 5.2.0. The pinned Theta package declares Diffusers >=0.30.
The failed offline import and supervisor telemetry are retained in
`receipts/local_runtime_audit/theta_import/`; the independent Qwen class
import is in `receipts/local_runtime_audit/qwen_import/`. The initial Theta
import also reported that its inherited Hugging Face cache was not writable;
the Qwen import used a task-local cache path.

Ubuntu's default Python reported PyTorch 2.5.1+cu121, Transformers 5.3.0,
Safetensors 0.7.0 and Hugging Face Hub 1.7.1, but no Diffusers or installed
Theta module. This was a package-presence/version check, not a model import or
CUDA test. Three other inspected Windows virtual-environment launchers failed
because their referenced base Python executables were missing.

The checkpoint and LAPE-store blockers remain. Before any real Theta run,
use an approved, compatible locally provisioned runtime and repeat the real
loader and parity checks. Do not infer compatibility from the successful
synthetic architecture test or the Qwen class import. No package was installed
and no model was downloaded during these checks.
