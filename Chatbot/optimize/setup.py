from setuptools import setup, Extension
from Cython.Build import cythonize
import numpy
import os

this_dir = os.path.dirname(os.path.abspath(__file__))
pyx_file = os.path.join(this_dir, "fastllm.pyx")

extensions = [
    Extension(
        "Chatbot.optimize.fastllm",  # build as package submodule so import works
        [pyx_file],
        include_dirs=[numpy.get_include()],
    )
]

setup(
    ext_modules=cythonize(extensions, compiler_directives={"language_level": 3}),
)
