import gzip
import json
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from ensembl_genes.ensembl_genes import (
    DatasetExport,
    Ensembl_Gene_Catalog_Writer,
    Ensembl_Gene_Queries,
    ExportFormat,
)


def test_ensembl_gene_queries() -> None:
    Ensembl_Gene_Queries()


@pytest.mark.parametrize(
    ("raw_description", "expect_description", "expect_src", "expect_id"),
    [
        (
            "G protein subunit gamma 5 pseudogene 3 [Source:HGNC Symbol;Acc:HGNC:33552]",
            "G protein subunit gamma 5 pseudogene 3",
            "HGNC Symbol",
            "HGNC:33552",
        ),
        ("Y RNA [Source:RFAM;Acc:RF00019]", "Y RNA", "RFAM", "RF00019"),
        (
            "syndecan binding protein (syntenin) 2 [Source:MGI Symbol;Acc:MGI:2385156]",
            "syndecan binding protein (syntenin) 2",
            "MGI Symbol",
            "MGI:2385156",
        ),
        ("novel protein", "novel protein", None, None),
    ],
)
def test_ensembl_gene_description_regex(
    raw_description: str,
    expect_description: str | None,
    expect_src: str | None,
    expect_id: str | None,
) -> None:
    """
    See https://regex101.com/r/wbW1Qc/1/
    """
    match = Ensembl_Gene_Queries.description_pattern.match(raw_description)
    assert match
    assert match.group("gene_description") == expect_description
    assert match.group("gene_description_source_db") == expect_src
    assert match.group("gene_description_source_id") == expect_id


def test_write_dataset_types(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Other projects read the exported files,
    so a change to their types should be deliberate.
    """
    monkeypatch.chdir(tmp_path)
    writer = Ensembl_Gene_Catalog_Writer(species="human", release="116")
    writer.__dict__["gene_df"] = pd.DataFrame(
        {
            "gene_symbol": ["TYK2", None],
            "ensembl_created_date": pd.to_datetime(pd.Series(["2020-01-01", None])),
            "primary_assembly": [True, False],
        }
    )
    writer.write_dataset(
        DatasetExport(
            name="genes",
            query_fxn="gene_df",
            description="",
            export_formats=list(ExportFormat),
        )
    )
    schema = pq.read_schema(writer.output_directory / "genes.parquet")
    assert dict(zip(schema.names, schema.types, strict=True)) == {
        "gene_symbol": pa.large_string(),
        "ensembl_created_date": pa.timestamp("us"),
        "primary_assembly": pa.bool_(),
    }
    records = json.loads(
        gzip.decompress((writer.output_directory / "genes.json.gz").read_bytes())
    )
    assert records == [
        {
            "gene_symbol": "TYK2",
            "ensembl_created_date": 1577836800000,
            "primary_assembly": True,
        },
        {
            "gene_symbol": None,
            "ensembl_created_date": None,
            "primary_assembly": False,
        },
    ]
