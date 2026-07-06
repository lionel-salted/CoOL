from __future__ import annotations

from pathlib import Path

from pybind11.setup_helpers import Pybind11Extension, build_ext
from setuptools import setup


ext_modules = [
    Pybind11Extension(
        "cool._native",
        [str(Path("src") / "cool" / "_native.cpp")],
        cxx_std=17,
    )
]


setup(cmdclass={"build_ext": build_ext}, ext_modules=ext_modules)

