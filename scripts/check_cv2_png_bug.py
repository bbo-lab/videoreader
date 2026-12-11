#!/usr/bin/env python3
"""
check_cv2_png_bug.py - self-contained probe for the cv2/libpng
"bad parameters to zlib" imdecode failure.

What it checks
--------------
In the py3.10 / ubuntu-24.04 (glibc 2.39) CI environment,
cv2.imdecode() of a perfectly valid PNG fails with

    libpng error: bad parameters to zlib

after a specific pre-activity pattern (decord video reads + ~20
1080p PNG imencodes, as in svidreader/testing/test_zip_image_archives.py).
Source-level analysis pinned the failure to inflateInit2() failing its
state check on a freshly allocated libpng zstream - i.e. heap
corruption inside the cv2/libpng/zlib stack, not a problem with the
image data. svidreader.ImageReader works around it with a Pillow
fallback; this script checks whether the underlying bug still exists
in a given environment (new cv2 release, new runner image, ...).

Self-contained: only stdlib + numpy + opencv-python are required.
Pillow and decord are used when available (Pillow to verify the
fallback path works; decord for a closer replica of the CI
pre-activity when --video is given).

Usage
-----
    python check_cv2_png_bug.py                    # minimal probe
    python check_cv2_png_bug.py --video test/cubes.mp4   # CI-like pre-activity
    python check_cv2_png_bug.py --video test/cubes.mp4 --ci-imports
    python check_cv2_png_bug.py --encodes 20 --decodes 10

Exit codes: 0 = bug NOT reproduced, 1 = bug reproduced, 2 = error.
"""

import argparse
import ctypes
import os
import platform
import re
import sys
import tempfile
import zlib


def glibc_version():
    try:
        lib = ctypes.CDLL("libc.so.6")
        lib.gnu_get_libc_version.restype = ctypes.c_char_p
        return lib.gnu_get_libc_version().decode()
    except Exception:
        return "n/a"


def cv2_libpng_version(cv2):
    try:
        for line in cv2.getBuildInformation().splitlines():
            if line.strip().upper().startswith("PNG:"):
                m = re.search(r"ver(?:sion)?\s*:?\s*([\d.]+)", line)
                if m:
                    return m.group(1)
    except Exception:
        pass
    return "n/a"


def with_captured_stderr(func):
    """Run func() with fd 2 redirected.

    libpng prints its error line ("libpng error: ...") to C-level
    stderr before longjmp'ing back into cv2, so Python-level logging
    capture does not see it. Returns (result, exception, stderr_text).
    """
    saved_fd = os.dup(2)
    tmp = tempfile.TemporaryFile()
    try:
        os.dup2(tmp.fileno(), 2)
        result, exc = None, None
        try:
            result = func()
        except BaseException as e:  # noqa: BLE001
            exc = e
        finally:
            os.dup2(saved_fd, 2)
    finally:
        os.close(saved_fd)
        tmp.seek(0)
        text = tmp.read().decode("utf-8", "replace")
        tmp.close()
    return result, exc, text


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__.splitlines()[1],
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--encodes", type=int, default=20,
                        help="number of 1080p PNG imencodes as pre-activity (default 20)")
    parser.add_argument("--decodes", type=int, default=5,
                        help="number of 1080p PNG imdecode probes (default 5)")
    parser.add_argument("--size", default="1920x1080",
                        help="probe frame size WxH (default 1920x1080)")
    parser.add_argument("--video", default=None,
                        help="optional video file: read all frames via decord as pre-activity")
    parser.add_argument("--ci-imports", action="store_true",
                        help="import the full CI library set (av, imageio, scipy, "
                             "pandas, ...) as pre-activity, mirroring the pytest process")
    args = parser.parse_args(argv)

    try:
        w, h = (int(x) for x in args.size.lower().split("x"))
    except ValueError:
        print(f"error: --size must be WxH, got {args.size!r}", file=sys.stderr)
        return 2

    try:
        import numpy as np
        import cv2
    except ImportError as e:
        print(f"error: this probe needs numpy and opencv-python: {e}", file=sys.stderr)
        return 2

    print("=== cv2 PNG decode probe ===")
    # --- environment -------------------------------------------------------
    print(f"python      : {platform.python_version()} ({platform.platform()})")
    print(f"glibc       : {glibc_version()}")
    print(f"cv2         : {cv2.__version__}")
    print(f"libpng      : {cv2_libpng_version(cv2)} (as built into the cv2 wheel)")
    print(f"zlib (sys)  : {getattr(zlib, 'ZLIB_RUNTIME_VERSION', zlib.ZLIB_VERSION)}")
    try:
        import PIL
        print(f"pillow      : {PIL.__version__}")
    except ImportError:
        print("pillow      : not installed (fallback check skipped)")
    print(f"numpy       : {np.__version__}")
    try:
        import decord
        print(f"decord      : {decord.__version__}")
    except ImportError:
        print("decord      : not installed (--video skipped if used)")

    # --- pre-activity (replica of the CI failure pattern) -------------------
    if args.ci_imports:
        import importlib
        libs = ["av", "imageio", "imageio_ffmpeg", "scipy", "pandas", "yaml",
                "decord", "tqdm", "PIL", "numpy", "cv2"]
        loaded, missing = [], []
        for name in libs:
            try:
                importlib.import_module(name)
                loaded.append(name)
            except ImportError:
                missing.append(name)
        print(f"pre-activity: ci imports loaded: {', '.join(loaded) or 'none'}"
              + (f" (missing: {', '.join(missing)})" if missing else ""))

    if args.video:
        try:
            import decord
            vr = decord.VideoReader(args.video)
            frames = [f.asnumpy() for f in vr]
            n_bytes = sum(f.nbytes for f in frames)
            del frames
            print(f"pre-activity: decord read of {args.video}: "
                  f"{len(vr)} frames, {n_bytes / 1e6:.1f} MB decoded")
        except ImportError:
            print(f"pre-activity: --video {args.video} requested but decord is not "
                  f"installed; skipped")
        except Exception as e:
            print(f"pre-activity: failed to read {args.video} via decord: {e}")

    enc_bytes = 0
    for _ in range(args.encodes):
        img = np.random.randint(0, 255, (h, w, 3), dtype=np.uint8)
        ok, enc = cv2.imencode(".png", img)
        if not ok:
            print(f"error: pre-activity imencode failed", file=sys.stderr)
            return 2
        enc_bytes += len(enc)
    print(f"pre-activity: {args.encodes} x imencode({w}x{h} png, "
          f"total {enc_bytes / 1e6:.1f} MB)")

    # --- probes -------------------------------------------------------------
    # probe 1: tiny 1x1 imdecode (the first imdecode of the process; in CI
    # even this one failed)
    ok_small, small = cv2.imencode(".png", np.full((1, 1, 3), 255, np.uint8))
    img = np.random.randint(0, 255, (h, w, 3), dtype=np.uint8)
    ok_probe, probe = cv2.imencode(".png", img)
    if not (ok_small and ok_probe):
        print("error: probe imencode failed", file=sys.stderr)
        return 2
    probe = probe.tobytes()

    def decode(data):
        return cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED)

    results = []  # (label, ok, signature, stderr)

    res, exc, err = with_captured_stderr(lambda: decode(small.tobytes()))
    ok = res is not None and exc is None
    sig = "bad parameters to zlib" in err
    results.append(("1x1", ok, sig, err.strip()))

    for i in range(args.decodes):
        res, exc, err = with_captured_stderr(lambda: decode(probe))
        ok = res is not None and exc is None
        sig = "bad parameters to zlib" in err
        results.append((f"{w}x{h}#{i + 1}", ok, sig, err.strip()))

    pattern = "".join("O" if ok else "F" for _, ok, _, _ in results)
    print(f"probes ({len(results)}, O=ok F=fail): {pattern}")
    for label, ok, sig, err in results:
        status = "ok  " if ok else "FAIL"
        detail = ""
        if not ok:
            line = err.splitlines()[-1] if err.strip() else "(no stderr captured)"
            detail = f"  {line}" + ("  [signature]" if sig else "")
        print(f"  {label:<12} {status}{detail}")

    reproduced = any(not ok for _, ok, _, _ in results)
    signature = any(sig and not ok for _, ok, sig, _ in results)

    # --- fallback check -----------------------------------------------------
    try:
        import io
        import PIL.Image
        with PIL.Image.open(io.BytesIO(probe)) as im:
            arr = np.asarray(im.convert("RGB"))
        fallback_ok = arr.shape == (h, w, 3)
        print(f"fallback    : Pillow decodes the same probe bytes: "
              f"{'ok' if fallback_ok else 'FAILED'}")
    except ImportError:
        print("fallback    : pillow not installed, skipped")
    except Exception as e:
        print(f"fallback    : Pillow FAILED: {e}")

    # --- verdict --------------------------------------------------------------
    print("-" * 60)
    if not reproduced:
        print("VERDICT: bug NOT reproduced - cv2 PNG decode works in this environment")
        return 0
    if signature:
        print("VERDICT: bug REPRODUCED - cv2 reports "
              "'bad parameters to zlib' on valid PNGs (the known cv2/libpng/zlib "
              "heap-corruption issue; svidreader.ImageReader falls back to Pillow)")
    else:
        print("VERDICT: cv2 PNG decode FAILED with an unexpected signature "
              "(see stderr above) - not the known issue, investigate separately")
    return 1


if __name__ == "__main__":
    sys.exit(main())
