# Windows WeMM Q8 text smoke

This route uses a local shared checkpoint cache and the official native WeMM runner. It needs Python 3.11+, Git, curl, Visual Studio 2022 Build Tools with C++/CMake/Ninja, and a working NVIDIA Windows driver. The included build targets Blackwell SM 12.0. Keep the build, downloaded checkpoints, and raw FP32 outputs outside Git.

Clone the two source repositories and check out these exact revisions before running the build script.

| Source | Revision |
| --- | --- |
| [Tencent WeMM-Embedding](https://github.com/Tencent/WeMM-Embedding) | 000e56b4c4e534277acb84ea09aa691db6e85ff8 |
| [ggml-org llama.cpp](https://github.com/ggml-org/llama.cpp) | 88aaf325a7026ac1127d0897394b0a3d6413dc2a |
| [Tencent WeMM Omni GGUF](https://huggingface.co/tencent/WeMM-Embedding-Omni-35B-A3B-GGUF) | 948e58f630169ca60de8b986fdd19fe611dde106 |

The native runner requires the projector even for plain text. The downloader requests only the two required files by immutable revision and validates their SHA-256 hashes before renaming them. Run it again with the same arguments to resume a partial transfer. The CUDA stage script verifies the four NVIDIA 12.9.1 redistributions and extracts them into the chosen runtime directory.

Run PowerShell from this directory with paths adjusted to your local checkouts.

    $model = 'D:\models\WeMM-Embedding-Omni-35B-A3B-GGUF'
    $runtime = 'D:\models\wemm-theta01-runtime'
    $vendor = 'D:\src\WeMM-Embedding'
    $llama = Join-Path $runtime 'llama.cpp'
    $cuda = Join-Path $runtime 'cuda-12.9'
    $build = Join-Path $runtime 'build-cuda'
    python .\download_wemm.py $model --host-volume 'D:/' --reserve-gib 24
    python .\stage_cuda_windows.py $runtime
    .\build_wemm_windows.ps1 -WeMMSource $vendor -LlamaSource $llama -CudaToolkit $cuda -BuildDirectory $build
    python .\smoke_wemm_windows.py (Join-Path $build 'bin\wemm-native-embed.exe') $model (Join-Path $cuda 'bin') (Join-Path $runtime 'smoke-14layers-12gib') --gpu-layers 14 --working-set-gib 12 --deadline-seconds 360
    python -m unittest discover -s . -v

The successful smoke uses four sequential cases in one process and a 128-token context. The working-set limit applies only to the runner. Omitting it reproduces the uncapped setting, which stopped at the host RAM floor on this machine. The validation checks the dedicated terminal embedding token, the complete 2,048-element vector, normalization, and repeated-input consistency. The four output files are raw little-endian FP32 arrays. The receipt includes per-case token counts, run wall time including initialization, observed device-wide VRAM, and the runner's peak RAM working set queried during the run. The similarity comparison in this smoke is a basic sanity check. Theta conditioning, warm throughput and finer placement require separate experiments.
