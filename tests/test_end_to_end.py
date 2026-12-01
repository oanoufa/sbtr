import os
import shutil
from pathlib import Path

import pandas as pd
import pytest

from sbtr import cli

EXAMPLE = Path(__file__).parent / "data" / "blind_example.fasta"
MODEL = os.environ.get("SBTR_MODEL_DIR")          # local model dir
BACKBONE = os.environ.get("SBTR_BACKBONE_DIR")    # local backbone dir

pytestmark = pytest.mark.skipif(
    not (EXAMPLE.exists() and MODEL and BACKBONE and shutil.which("mafft")),
    reason="needs tests/data/blind_example.fasta, SBTR_MODEL_DIR, SBTR_BACKBONE_DIR and mafft on PATH",
)

COLUMNS = ["sample_name", "composition", "active_positions", "dominant_subtype",
           "dominant_fraction", "ref_best_crf", "ref_best_score", "ref_top5",
           "active_site_equivalents", "final_decision"]


def test_end_to_end(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    argv = ["--seq", str(EXAMPLE), "--out_dir", str(tmp_path), "--tag", "t",
            "--model", MODEL, "--wto", "rpac"]
    if BACKBONE:
        argv += ["--backbone", BACKBONE]
    cli.main(argv)

    n = sum(1 for line in EXAMPLE.read_text().splitlines() if line.startswith(">"))
    res = pd.read_csv(tmp_path / "results_t.csv")
    assert list(res.columns) == COLUMNS
    assert len(res) == n
    for name in ["summary_t.json", "skipped_t.csv", "id_mapping_t.csv", "t_ali.fasta",
                 "t_mapout.txt", "predictions_t.npy", "regions_dealigned_t.csv"]:
        assert (tmp_path / name).exists(), name
    # assert res.loc[0, "dominant_subtype"] == "<expected subtype of the example>"