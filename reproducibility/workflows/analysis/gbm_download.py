"""Retrieve and checksum the cBioPortal files used for GBM recovery and validation."""
import argparse
import hashlib
from pathlib import Path
import shutil
import tempfile
from urllib.request import urlopen


REVISION = "1f0dbae0c4b335fabf6b836f4be1ecd560e21f8f"
SHA256 = {
    "gbm_tcga/data_mrna_affymetrix_microarray.txt": "c440443fae208a02d712ba875e952965aafde226c67f78e64950df2236e6add4",
    "gbm_tcga/data_methylation_hm27.txt": "cd97955e1561114bba94846a0d146ff63a77b5f845df06e4fc81ec3d03b3b99b",
    "gbm_tcga/data_methylation_hm450.txt": "72390e19c70d5def180b2c0ec186d7ed2ae79e6d6cd9b39079c4891a6957dde2",
    "gbm_tcga/data_clinical_sample.txt": "139e076506ed06c4ae2c81200c9d7c3445a40a94bab2617685bcf8f3d5e178be",
    "gbm_tcga/data_clinical_patient.txt": "24259117bb3522535e8c4761e3b29610050c6df127411ae5b4a6639574f73939",
    "gbm_tcga_pub2013/data_clinical_sample.txt": "bae781e3a27e54f2c1d2f458eee292c9a3b3d11d2fb3d42808150e18b008a196",
}


def verify(path, expected):
    with path.open("rb") as reader:
        hasher = hashlib.sha256()
        for chunk in iter(lambda: reader.read(2**20), b""):
            hasher.update(chunk)
    if hasher.hexdigest() != expected:
        raise ValueError(f"SHA-256 mismatch for {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="Patient-data directory outside the code repository")
    args = parser.parse_args()
    for name, expected in SHA256.items():
        destination = args.output / name
        if destination.exists():
            verify(destination, expected)
            continue
        destination.parent.mkdir(parents=True, exist_ok=True)
        url = f"https://media.githubusercontent.com/media/cBioPortal/datahub/{REVISION}/public/{name}"
        with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
            downloaded = Path(tmp) / destination.name
            with urlopen(url, timeout=120) as remote, downloaded.open("wb") as out:
                shutil.copyfileobj(remote, out)
            verify(downloaded, expected)
            downloaded.replace(destination)
        print(f"Verified {name}")


if __name__ == "__main__":
    main()
