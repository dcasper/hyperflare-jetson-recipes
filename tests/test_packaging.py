# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Native CUDA sources under hyperflare_jetson_recipes/csrc are packaged and hashed."""

from __future__ import annotations

import fnmatch
import shutil
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PACKAGE_ROOT = ROOT / "hyperflare_jetson_recipes"
CSRC_ROOT = PACKAGE_ROOT / "csrc"


def test_all_native_sources_live_inside_package_and_match_package_data():
    assert not (ROOT / "csrc").exists(), "csrc must live inside hyperflare_jetson_recipes/"
    native_files = sorted(
        p.relative_to(PACKAGE_ROOT).as_posix()
        for p in CSRC_ROOT.rglob("*")
        if p.is_file()
    )
    cuda_files = [p for p in native_files if p.endswith((".cu", ".cuh"))]
    assert len(cuda_files) == 24
    assert "csrc/fa2_sm87/NOTICE" in native_files

    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    patterns = pyproject["tool"]["setuptools"]["package-data"]["hyperflare_jetson_recipes"]
    uncovered = [
        rel for rel in native_files if not any(fnmatch.fnmatch(rel, pat) for pat in patterns)
    ]
    assert uncovered == [], f"unpackaged csrc files: {uncovered}"


def test_component_loaders_resolve_packaged_csrc_paths():
    expected = [
        CSRC_ROOT / "inkling2_sm87_ops.cu",
        CSRC_ROOT / "pq2_q8_ops.cu",
        CSRC_ROOT / "ptq1_0_moe_ops.cu",
        CSRC_ROOT / "ptq1_0_ops.cu",
        CSRC_ROOT / "vit_q2q4_ops.cu",
        CSRC_ROOT / "fa2_sm87" / "fa2_sm87_ops.cu",
        CSRC_ROOT / "fa2_sm87" / "fa2_sm87_paged_bf16.cu",
        CSRC_ROOT / "fa2_sm87" / "fa2_sm87_paged_fp8.cu",
        CSRC_ROOT / "fa2_sm87" / "fa2_sm87_paged_k4_int4.cu",
        CSRC_ROOT / "fa2_sm87" / "fa2_sm87_paged_k4_e2m1.cu",
        CSRC_ROOT / "fa2_sm87" / "fa2_sm87_ragged.cu",
    ]
    for path in expected:
        assert path.is_file(), f"missing native source {path}"


def test_wheel_build_includes_every_csrc_file(tmp_path, monkeypatch):
    import zipfile
    from setuptools import build_meta

    src_copy = tmp_path / "src"
    src_copy.mkdir()
    shutil.copy2(ROOT / "pyproject.toml", src_copy / "pyproject.toml")
    shutil.copy2(ROOT / "LICENSE", src_copy / "LICENSE")
    shutil.copytree(PACKAGE_ROOT, src_copy / "hyperflare_jetson_recipes")
    wheel_dir = tmp_path / "dist"
    wheel_dir.mkdir()
    monkeypatch.chdir(src_copy)
    wheel_name = build_meta.build_wheel(str(wheel_dir))
    with zipfile.ZipFile(wheel_dir / wheel_name) as wheel:
        names = set(wheel.namelist())
    expected = {
        f"hyperflare_jetson_recipes/{p.relative_to(PACKAGE_ROOT).as_posix()}"
        for p in CSRC_ROOT.rglob("*")
        if p.is_file()
    }
    assert expected <= names, f"missing from built wheel: {sorted(expected - names)}"


def test_source_identity_tracks_csrc_edits(tmp_path):
    import flare_heliopause

    copy_pkg = tmp_path / "hyperflare_jetson_recipes"
    shutil.copytree(PACKAGE_ROOT, copy_pkg)
    before = flare_heliopause.export_source_identity([copy_pkg])
    target_cu = copy_pkg / "csrc" / "pq2_q8_ops.cu"
    target_cu.write_bytes(target_cu.read_bytes() + b"\n// probe\n")
    after_cu = flare_heliopause.export_source_identity([copy_pkg])
    assert after_cu != before

    target_cuh = copy_pkg / "csrc" / "fa2_sm87" / "mma.cuh"
    target_cuh.write_bytes(target_cuh.read_bytes() + b"\n// probe\n")
    assert flare_heliopause.export_source_identity([copy_pkg]) != after_cu
