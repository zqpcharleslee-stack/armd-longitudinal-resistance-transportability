"""
Unified Dataset Adapter & Privacy-Safe DuckDB Interface for ARMD Multi-Site Study.
Strictly enforces PhysioNet DUA compliance:
- Raw CSV files are accessed strictly read-only.
- Summary export helper blocks exporting individual-level identifier columns.
"""

from __future__ import annotations

import csv
import logging
import os
import random
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence

import duckdb
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config" / "datasets.yaml"

# Identifiers forbidden from appearing as raw columns in any exported summary CSV
FORBIDDEN_EXPORT_COLUMNS = {
    "anon_id",
    "pat_enc_csn_id_coded",
    "order_proc_id_coded",
    "patient_id",
    "encounter_id",
    "order_id",
}

CANONICAL_TABLES = [
    "cohort",
    "implied_susceptibility",
    "prior_resistance",
    "prior_org",
    "prior_abx",
    "abx_class",
    "demographics",
    "ward",
    "comorbidity",
    "procedures",
    "nursing_home",
    "adi",
    "labs",
    "vitals",
]


def setup_logger(name: str, log_filename: str) -> logging.Logger:
    """Configure a deterministic file + console logger under logs/."""
    log_dir = PROJECT_ROOT / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / log_filename

    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")

    fh = logging.FileHandler(log_path, mode="w", encoding="utf-8")
    fh.setFormatter(fmt)
    logger.addHandler(fh)

    ch = logging.StreamHandler()
    ch.setFormatter(fmt)
    logger.addHandler(ch)

    return logger


class DatasetAdapter:
    """Abstracts site-specific ARMD CSV paths and column names behind a unified DuckDB API."""

    def __init__(
        self,
        config_path: Path = DEFAULT_CONFIG_PATH,
        dataset_name: Optional[str] = None,
    ) -> None:
        self.config_path = Path(config_path)
        with open(self.config_path, "r", encoding="utf-8") as f:
            self.config: Dict[str, Any] = yaml.safe_load(f)

        self.dataset_name: str = dataset_name or self.config["active_dataset"]
        if self.dataset_name not in self.config["datasets"]:
            raise ValueError(f"Unknown dataset '{self.dataset_name}' in {self.config_path}")

        self.ds_cfg: Dict[str, Any] = self.config["datasets"][self.dataset_name]
        env_map = {
            "armd_mgb_v2": "ARMD_MGB_DIR",
            "armd_utsw": "ARMD_UTSW_DIR",
            "armd_ecuh": "ARMD_ECUH_DIR",
            "armd_stanford": "ARMD_STANFORD_DIR",
        }
        env_var = env_map.get(self.dataset_name, "")
        env_override = os.environ.get(env_var, "").strip() if env_var else ""
        raw_val = env_override or os.path.expandvars(str(self.ds_cfg["raw_dir"]))
        raw_path = Path(raw_val)
        self.raw_dir = raw_path if raw_path.is_absolute() else (PROJECT_ROOT / raw_path)
        self.random_seed: int = int(self.config.get("random_seed", 42))
        self.duckdb_cfg: Dict[str, Any] = self.config.get("duckdb", {})

        random.seed(self.random_seed)

    def get_table_keys(self) -> List[str]:
        return [k for k in CANONICAL_TABLES if k in self.ds_cfg["tables"]]

    def get_table_filename(self, table_key: str) -> str:
        return self.ds_cfg["tables"][table_key]["filename"]

    def get_table_path(self, table_key: str) -> Path:
        path = self.raw_dir / self.get_table_filename(table_key)
        if not path.exists():
            raise FileNotFoundError(f"Missing CSV for '{table_key}': {path}")
        return path

    def get_column_map(self, table_key: str) -> Dict[str, str]:
        """Return {canonical_col: raw_col} mapping for a table."""
        return dict(self.ds_cfg["tables"][table_key].get("columns", {}))

    def raw_col(self, table_key: str, canonical_col: str) -> str:
        cmap = self.get_column_map(table_key)
        if canonical_col not in cmap:
            raise KeyError(f"Canonical column '{canonical_col}' not mapped for '{table_key}'")
        return cmap[canonical_col]

    def connect(self) -> duckdb.DuckDBPyConnection:
        """Create a configured in-memory DuckDB connection for streaming CSV analytics."""
        con = duckdb.connect(database=":memory:")
        con.execute("SET TimeZone='UTC';")
        threads = int(self.duckdb_cfg.get("threads", 8))
        mem_limit = str(self.duckdb_cfg.get("memory_limit", "8GB"))
        con.execute(f"PRAGMA threads={threads};")
        con.execute(f"PRAGMA memory_limit='{mem_limit}';")
        con.execute(f"SELECT setseed({(self.random_seed % 1000) / 1000.0});")
        return con

    def _read_csv_sql(self, path: Path, sample_size: int = 100000) -> str:
        p_str = path.as_posix().replace("'", "''")
        nulls = self.duckdb_cfg.get("null_strings", ["", "NA", "NaN", "NULL", "null", "None"])
        null_list_sql = "[" + ", ".join(f"'{n}'" for n in nulls) + "]"
        return (
            f"read_csv('{p_str}', auto_detect=true, header=true, quote='\"', escape='\"', "
            f"sample_size={sample_size}, nullstr={null_list_sql}, parallel=true)"
        )

    def register_raw_view(
        self,
        con: duckdb.DuckDBPyConnection,
        table_key: str,
        view_name: Optional[str] = None,
        sample_size: int = 100000,
    ) -> str:
        """Register a read-only DuckDB view with exact raw column names."""
        vname = view_name or f"raw_{table_key}"
        path = self.get_table_path(table_key)
        sql = f"CREATE OR REPLACE VIEW {vname} AS SELECT * FROM {self._read_csv_sql(path, sample_size)};"
        con.execute(sql)
        return vname

    def register_std_view(
        self,
        con: duckdb.DuckDBPyConnection,
        table_key: str,
        view_name: Optional[str] = None,
        sample_size: int = 100000,
    ) -> str:
        """Register a standardized DuckDB view with canonical column names (keeping unmapped columns too)."""
        raw_v = self.register_raw_view(con, table_key, sample_size=sample_size)
        vname = view_name or f"std_{table_key}"
        cmap = self.get_column_map(table_key)
        raw_to_canon = {raw: canon for canon, raw in cmap.items()}

        desc_rows = con.execute(f"DESCRIBE {raw_v};").fetchall()
        select_exprs: List[str] = []
        for row in desc_rows:
            raw_name = row[0]
            q_raw = f'"{raw_name}"'
            if raw_name in raw_to_canon:
                canon_name = raw_to_canon[raw_name]
                select_exprs.append(f'{q_raw} AS "{canon_name}"')
            else:
                select_exprs.append(q_raw)

        sql = f"CREATE OR REPLACE VIEW {vname} AS SELECT {', '.join(select_exprs)} FROM {raw_v};"
        con.execute(sql)
        return vname

    def register_all(
        self,
        con: duckdb.DuckDBPyConnection,
        tables: Optional[Iterable[str]] = None,
        standardized: bool = True,
    ) -> None:
        keys = list(tables) if tables is not None else self.get_table_keys()
        for k in keys:
            if standardized:
                self.register_std_view(con, k)
            else:
                self.register_raw_view(con, k)


def write_summary_csv(
    path: Path,
    headers: Sequence[str],
    rows: Sequence[Sequence[Any]],
) -> None:
    """
    Privacy-guarded CSV writer for aggregate summary tables.
    Refuses to write any table containing raw patient/encounter/order identifier columns.
    """
    lower_headers = {h.strip().lower() for h in headers}
    forbidden_found = lower_headers.intersection(FORBIDDEN_EXPORT_COLUMNS)
    if forbidden_found:
        raise ValueError(
            f"PRIVACY VIOLATION BLOCKED: Attempted to export forbidden ID column(s) "
            f"{sorted(forbidden_found)} to {path}"
        )

    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(headers)
        writer.writerows(rows)


def query_to_summary_csv(
    con: duckdb.DuckDBPyConnection,
    sql: str,
    path: Path,
) -> List[tuple]:
    """Execute an aggregate DuckDB query and write results via the privacy-guarded CSV writer."""
    rel = con.execute(sql)
    headers = [d[0] for d in rel.description]
    rows = rel.fetchall()
    write_summary_csv(path, headers, rows)
    return rows
