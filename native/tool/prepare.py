"""Pin the native decoder SDK, including video I/O, for one build host/target."""

import hashlib
import shutil
import sys
import tarfile
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SDK = {
    "android": (
        "arm64-v8a",
        "748d715e4f0c6eb1613e64accc3e9eb34b8340f04245f06e78e07c1cdb592902",
        "sdk/native/jni",
    ),
    "windows": (
        "x64",
        "6c4b6ffe7d0cac2bc6d0478356353b04072df77739e9d7c047317047a7bd22e1",
        "x64/vc17/staticlib",
    ),
    "linux": (
        "x64",
        "d40568644fab59986a6af80ecb2c685d5020273eb5b79d527400fdc938ef0d9e",
        "lib/cmake/opencv4",
    ),
}


def main(system):
    arch, sha, config = SDK[system]
    home = ROOT / ".deps" / system
    home.mkdir(parents=True, exist_ok=True)
    archive = home / "opencv.tgz"
    if not archive.exists():
        url = f"https://github.com/rainyl/opencv.full/releases/download/4.12.0.0/libopencv-{system}-{arch}.tar.gz"
        print("Downloading", url, flush=True)
        urllib.request.urlretrieve(url, archive)
    with archive.open("rb") as src:
        if hashlib.file_digest(src, "sha256").hexdigest() != sha:
            archive.unlink()
            raise SystemExit("SDK digest mismatch. Nothing was installed.")
    sdk = home / "sdk"
    if not (sdk / "complete").exists():
        with tarfile.open(archive, "r:gz") as tf:
            tf.extractall(sdk, filter="data")
        (sdk / "complete").touch()
    # Use a CMake wrapper so even an isolated Dart native hook locates FFmpeg.
    (home / "OpenCVConfig.cmake").write_text(
        f'set(FFMPEG_DIR "{sdk.as_posix()}/ffmpeg/cmake" CACHE PATH "" FORCE)\n'
        f'include("{sdk.as_posix()}/{config}/OpenCVConfig.cmake")\n'
    )
    manifest = ROOT / "pubspec.yaml"
    mark = "      # Local native SDK (generated)"
    base = manifest.read_text().split(mark)[0].rstrip()
    import json

    manifest.write_text(
        base
        + f"\n{mark}\n      {system}:\n        use_opencl: true\n        opencv_dir: {json.dumps(home.as_posix())}\n"
    )
    notices = home / "notices"
    notices.mkdir(exist_ok=True)
    for p in (
        sdk / "LICENSE",
        sdk / "ffmpeg" / "LICENSE.txt",
        sdk / "ffmpeg" / "COPYING.LGPLv2.1",
    ):
        if p.exists():
            shutil.copyfile(
                p, notices / ("opencv.txt" if p.name == "LICENSE" else "ffmpeg.txt")
            )
    for directory in (
        sdk / "etc/licenses",
        sdk / "sdk/etc/licenses",
        sdk / "share/licenses/opencv4",
    ):
        if directory.exists():
            shutil.copytree(directory, notices / "components", dirs_exist_ok=True)
    shutil.copy(ROOT / "THIRD_PARTY.md", notices)
    print("Prepared", system, arch, home)


if __name__ == "__main__":
    main(sys.argv[1])
