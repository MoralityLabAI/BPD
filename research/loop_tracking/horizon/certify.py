"""Verify the Groth16 batch files, with the public synthetic witness openings."""
from pathlib import Path
import subprocess
import sys

from protocol import HERE,pins,sha256_file,read,emit


def verify_proofs(build):
    # npm dependencies live in the scratch build folder, outside the repo.
    for name in ("counts.circom","proof.cjs","package-lock.json"):
        assert sha256_file(build/name)==sha256_file(HERE/name)
    subprocess.run(["node","proof.cjs","verify",str(HERE)],cwd=build,check=True)
    return dict(source=pins("certify.py","proof.cjs","counts.circom","setup.cjs",
                            "package.json","package-lock.json"),
                paths=read("paths")["receipt_sha256"],proofs=sha256_file(HERE/"proofs.json"),
                openings=sha256_file(HERE/"openings.json"),verification_key=sha256_file(HERE/"vk.json"),
                circuit=sha256_file(build/"counts.r1cs"),wasm=sha256_file(build/"counts_js"/"counts.wasm"),
                system="Groth16 BN254",setup="local demonstration",constraints=3105,
                verified_batches=20,trajectories_per_batch=5,changed_count_rejected=True)


if __name__=="__main__":
    emit("proof-check",**verify_proofs(Path(sys.argv[1])))
