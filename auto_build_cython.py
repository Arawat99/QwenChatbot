import sys
import os
import subprocess
import glob

def ensure_cython_built():
    module_path = os.path.join("Chatbot", "optimize", "fastllm.*.pyd")
    if glob.glob(module_path):
        return  # already built

    print("[AUTO] Building Cython module...")

    setup_path = os.path.join("Chatbot", "optimize", "setup.py")

    subprocess.check_call(
        [sys.executable, setup_path, "build_ext", "--inplace"]
    )

    print("[AUTO] Cython build complete!")
