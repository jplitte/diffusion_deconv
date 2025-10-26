from __future__ import annotations
import duckdb


def run_query(db_path: str, sql: str):
    con = duckdb.connect(db_path)
    try:
        return con.execute(sql).df()
    finally:
        con.close()
