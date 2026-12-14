param(
    [Parameter(Mandatory)][string]$WeMMSource,
    [Parameter(Mandatory)][string]$LlamaSource,
    [Parameter(Mandatory)][string]$CudaToolkit,
    [Parameter(Mandatory)][string]$BuildDirectory,
    [string]$VisualStudio = 'C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools',
    [ValidateRange(1, 32)][int]$ParallelJobs = 6
)

$ErrorActionPreference = 'Stop'
$weMMRevision = '000e56b4c4e534277acb84ea09aa691db6e85ff8'
$llamaRevision = '88aaf325a7026ac1127d0897394b0a3d6413dc2a'
if ((git -C $WeMMSource rev-parse HEAD) -ne $weMMRevision) {
    throw "WeMM source must be at $weMMRevision"
}
if ((git -C $LlamaSource rev-parse HEAD) -ne $llamaRevision) {
    throw "llama.cpp source must be at $llamaRevision"
}

$vsTools = Join-Path $VisualStudio 'Common7\Tools'
$vsCMake = Join-Path $VisualStudio 'Common7\IDE\CommonExtensions\Microsoft\CMake'
& (Join-Path $vsTools 'Launch-VsDevShell.ps1') -SkipAutomaticLocation -Arch amd64 -HostArch amd64
$cmake = Join-Path $vsCMake 'CMake\bin\cmake.exe'
$ninja = Join-Path $vsCMake 'Ninja\ninja.exe'
$nvcc = Join-Path $CudaToolkit 'bin\nvcc.exe'
$configure = @(
    '-S', (Join-Path $WeMMSource 'runtime\gguf'), '-B', $BuildDirectory, '-G', 'Ninja',
    "-DCMAKE_MAKE_PROGRAM=$ninja", '-DCMAKE_BUILD_TYPE=Release',
    "-DLLAMA_CPP_SOURCE=$LlamaSource", '-DGGML_CUDA=ON', "-DCUDAToolkit_ROOT=$CudaToolkit",
    "-DCMAKE_CUDA_COMPILER=$nvcc", '-DCMAKE_CUDA_ARCHITECTURES=120-real',
    '-DGGML_CUDA_NCCL=OFF', '-DWEMM_VIDEO_QUANT_AUDIO_DIR='
)

& $cmake @configure
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

& $cmake --build $BuildDirectory --target wemm-native-embed --parallel $ParallelJobs
exit $LASTEXITCODE
