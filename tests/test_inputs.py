import pandas as pd
import pytest
from Bio.Seq import Seq
from Bio import SeqIO
from Bio.SeqRecord import SeqRecord
import gzip

from sbtr import config
from sbtr.preprocessing_aux import sanitize_ids, check_inputs


GOOD = "ACGT" * (config.MIN_INFORMATIVE_BP // 4 + 1)


def rec(id_, seq=GOOD):
    return SeqRecord(Seq(seq), id=id_, description="")


def test_sanitize_ids_renames_and_deduplicates(tmp_path):
    records = [rec("a b|c"), rec("dup"), rec("dup"), rec("REF1")]
    mapping = tmp_path / "map.csv"
    sanitize_ids(records, {"ref1"}, mapping)
    assert [r.id for r in records] == ["a.b.c", "dup", "dup_2", "REF1_2"]
    df = pd.read_csv(mapping)
    assert list(df.columns) == ["original_id", "new_id"]
    assert len(df) == 3


def test_sanitize_ids_writes_empty_mapping(tmp_path):
    mapping = tmp_path / "map.csv"
    sanitize_ids([rec("ok")], set(), mapping)
    df = pd.read_csv(mapping)
    assert list(df.columns) == ["original_id", "new_id"] and df.empty


def test_check_inputs_skips_invalid_and_converts_rna(tmp_path):
    records = [rec("ok"), rec("rna", GOOD.replace("T", "U")),
               rec("bad", GOOD + "XZ"), rec("short", "ACGT")]
    skipped = tmp_path / "skipped.csv"
    kept = check_inputs(records, set(), skipped_path=skipped)
    assert [r.id for r in kept] == ["ok", "rna"]
    assert "U" not in str(kept[1].seq)
    assert list(pd.read_csv(skipped)["sequence_name"]) == ["bad", "short"]


def test_check_inputs_exits_when_nothing_valid(tmp_path):
    with pytest.raises(SystemExit):
        check_inputs([rec("x", "ACGT")], set(), skipped_path=tmp_path / "s.csv")
    assert (tmp_path / "s.csv").exists()

def read(path):
    with gzip.open(path, "rt") as f:
        return {r.id: str(r.seq) for r in SeqIO.parse(f, "fasta")}

def test_small_reference_is_a_row_subset_of_full():
    full, small = read(config.REF_GZ_PATH), read(config.REF_SMALL_GZ_PATH)
    assert len(small) < len(full)
    assert all(full[k] == s for k, s in small.items())     # same ids, same columns
    assert next(iter(small)) == next(iter(full))