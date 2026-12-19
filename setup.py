import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from setuptools import setup


def extensions():
    mode = os.environ.get("SNNPY_OPENMP", "auto").strip().lower()
    if mode == "0":
        return []
    if mode not in {"auto", "1"}:
        raise ValueError("SNNPY_OPENMP must be auto, 0 or 1")

    import numpy
    from pybind11.setup_helpers import Pybind11Extension

    if sys.platform == "darwin":
        compile_args = ["-O3", "-Xpreprocessor", "-fopenmp"]
        link_args = ["-lomp"]
    elif os.name == "nt":
        compile_args = ["/O2", "/openmp"]
        link_args = []
    else:
        compile_args = ["-O3", "-fopenmp"]
        link_args = ["-fopenmp"]

    return [
        Pybind11Extension(
            "snnpy.snnomp",
            ["snnpy/snnpy.cpp"],
            cxx_std=17,
            include_dirs=[numpy.get_include()],
            libraries=["blas"],
            extra_compile_args=compile_args,
            extra_link_args=link_args,
            optional=(mode == "auto"),
        )
    ]


# Never let a stale .so in build/ turn a failed optional build into a
# seemingly successful native wheel. Keep normal build_ext --inplace behavior.
with TemporaryDirectory(prefix="snnpy-build-") as build_base:
    options = {}
    if "bdist_wheel" in sys.argv or "editable_wheel" in sys.argv:
        options["build"] = {"build_base": build_base}

    setup(
        name="snnpy",
        packages=["snnpy"],
        version="0.0.9",
        options=options,
        ext_modules=extensions(),
        install_requires=["numpy", "scipy"],
        author="Xinye Chen, Stefan Güttel",
        maintainer="Xinye Chen, Stefan Güttel",
        classifiers=[
            "Intended Audience :: Science/Research",
            "Intended Audience :: Developers",
            "Programming Language :: Python",
            "Topic :: Software Development",
            "Topic :: Scientific/Engineering",
            "Operating System :: Microsoft :: Windows",
            "Operating System :: Unix",
            "Programming Language :: Python :: 3",
            "Programming Language :: Python :: 3.6",
            "Programming Language :: Python :: 3.7",
            "Programming Language :: Python :: 3.8",
            "Programming Language :: Python :: 3.9",
            "Programming Language :: Python :: 3.10",
        ],
        author_email="xinye.chen@manchester.ac.uk, stefan.guettel@manchester.ac.uk",
        maintainer_email="xinye.chen@manchester.ac.uk, stefan.guettel@manchester.ac.uk",
        description="A lightweight fast exact radius query algorithm",
        long_description=Path("README.md").read_text(encoding="utf-8"),
        long_description_content_type="text/markdown",
        url="https://github.com/nla-group/snn.git",
        license="MIT",
    )
