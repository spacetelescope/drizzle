#!/usr/bin/env python
# Licensed under a 3-clause BSD style license - see LICENSE.rst

import os
import sys
import sysconfig

import numpy
from setuptools import Extension, setup


BEFORE_PYTHON_315 = sys.version_info < (3, 15, 0, "final", 0)
WITH_LIMITED_API = sys.version_info >= (3, 12, 0, "final", 0) and not (
    BEFORE_PYTHON_315 and bool(sysconfig.get_config_var("Py_GIL_DISABLED"))
)


def get_extensions():
    srcdir = os.path.join(os.path.dirname(__file__), "src")
    cdriz_sources = [
        "cdrizzleapi.c",
        "cdrizzleblot.c",
        "cdrizzlebox.c",
        "cdrizzlemap.c",
        "cdrizzleutil.c",
        os.path.join("tests", "utest_cdrizzle.c"),
    ]
    sources = [os.path.join(srcdir, x) for x in cdriz_sources]

    cfg = {
        "include_dirs": [],
        "libraries": [],
        "define_macros": [],
    }
    cfg["include_dirs"].append(numpy.get_include())
    cfg["include_dirs"].append(srcdir)
    cfg["include_dirs"].append(os.path.join(srcdir, "tests"))

    if WITH_LIMITED_API:
        cfg["py_limited_api"] = True
        cfg["define_macros"].append(
            (
                "Py_LIMITED_API",
                0x030C0000  # PY_VERSION_HEX for 3.12
                if BEFORE_PYTHON_315
                else 0x030F0000,  # PY_VERSION_HEX for 3.15
            )
        )
    if sys.platform == "win32":
        cfg["define_macros"].extend(
            [
                ("WIN32", None),
                ("__STDC__", 1),
                ("_CRT_SECURE_NO_WARNINGS", None),
            ]
        )
    else:
        cfg["libraries"].append("m")
        cfg["extra_compile_args"] = [
            "-O3",
            "-ffp-contract=off",
            "-DNDEBUG",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-Wpedantic",
            "-Wno-unused-parameter",
            "-Wincompatible-pointer-types",
        ]

    # importing these extension modules is tested in `.github/workflows/build.yml`;
    # when adding new modules here, make sure to add them to the `test_command` entry there
    return [Extension(str("drizzle.cdrizzle"), sources, **cfg)]


SETUPTOOLS_OPTIONS = {}
if WITH_LIMITED_API:
    SETUPTOOLS_OPTIONS["bdist_wheel"] = {
        "py_limited_api": "cp312" if BEFORE_PYTHON_315 else "cp315"
    }

setup(
    ext_modules=get_extensions(),
    options=SETUPTOOLS_OPTIONS,
)
