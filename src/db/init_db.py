#!/usr/bin/env python3
"""Create db/catalog.sqlite from schema.sql if it does not exist."""
import sqlite3
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DB_PATH = ROOT / "db" / "catalog.sqlite"
SCHEMA = ROOT / "src" / "db" / "schema.sql"

def main():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.execute("PRAGMA foreign_keys = ON;")
    sql = SCHEMA.read_text(encoding="utf-8")
    conn.executescript(sql)
    conn.commit()
    conn.close()
    print(f"Initialized {DB_PATH}")

if __name__ == "__main__":
    main()
