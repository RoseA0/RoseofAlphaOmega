#!/usr/bin/env python3
"""
CVE Scanner - CLI (Windows-friendly)
------------------------------------
Interactive loop that queries the SQLite database built by build_db.py.
Every match shows: CVE ID, severity, description, references.

No external dependencies. Works on any stock Python 3.

Usage:
    python cve_scanner.py
    python cve_scanner.py --db cves.db

Commands inside the loop:
    <any text>            Search the database
    show CVE-YYYY-NNNN    Show full details for one CVE
    ids <text>            Search, but only list CVE IDs
    stats                 How many CVEs are in the database
    q | quit | exit       Leave
"""

import os
import re
import sqlite3
import sys
import textwrap
import traceback

DEFAULT_DB = "cves.db"
QUIT_WORDS = {"q", "quit", "exit"}
CVE_ID_RE = re.compile(r"^CVE-\d{4}-\d{4,7}$", re.IGNORECASE)


# ---------- Database ----------

def resolve_db_path(db_arg):
    """If a relative path was given, resolve it next to this script."""
    if os.path.isabs(db_arg):
        return db_arg
    # Try next to the script first
    script_dir = os.path.dirname(os.path.abspath(__file__))
    candidate = os.path.join(script_dir, db_arg)
    if os.path.exists(candidate):
        return candidate
    # Fall back to cwd
    return os.path.abspath(db_arg)


def open_db(db_path):
    if not os.path.exists(db_path):
        print(f"Error: database '{db_path}' not found.")
        print("Run build_db.py first, for example:")
        print('    python build_db.py "C:\\path\\to\\cve-json-folder"')
        return None
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    return conn


def fetch_one(conn, cve_id):
    cur = conn.cursor()
    cur.execute(
        "SELECT cve_id, description, severity, refs FROM cves WHERE cve_id = ?",
        (cve_id.upper(),),
    )
    return cur.fetchone()


def search(conn, query, limit=500):
    """Simple LIKE-based search across id, description, refs, and raw JSON."""
    cur = conn.cursor()
    q = (query or "").strip()
    if not q:
        return []

    # Direct CVE ID lookup
    if CVE_ID_RE.match(q):
        row = fetch_one(conn, q)
        return [row] if row else []

    like = f"%{q}%"
    cur.execute("""
        SELECT cve_id, description, severity, refs
        FROM cves
        WHERE cve_id      LIKE ? COLLATE NOCASE
           OR description LIKE ? COLLATE NOCASE
           OR refs        LIKE ? COLLATE NOCASE
           OR raw         LIKE ? COLLATE NOCASE
        LIMIT ?
    """, (like, like, like, like, limit))
    return cur.fetchall()


def stats(conn):
    cur = conn.cursor()
    cur.execute("SELECT COUNT(*) FROM cves")
    return cur.fetchone()[0]


# ---------- Output ----------

def cve_sort_key(cve_id):
    m = re.match(r"CVE-(\d{4})-(\d+)", cve_id or "", re.IGNORECASE)
    return (int(m.group(1)), int(m.group(2))) if m else (0, 0)


def print_record(row, width=100):
    cve_id = row["cve_id"]
    desc = (row["description"] or "").strip() or "(no description)"
    sev = (row["severity"] or "").strip() or "(none)"
    refs = (row["refs"] or "").strip()

    print(cve_id)
    print(f"  Severity: {sev}")
    wrapped = textwrap.fill(
        desc, width=width,
        initial_indent="  Description: ",
        subsequent_indent="               ",
    )
    print(wrapped)
    if refs:
        print("  References:")
        for url in refs.split("\n"):
            print(f"    - {url}")
    else:
        print("  References: (none)")
    print()


# ---------- CLI loop ----------

def parse_args(argv):
    db_path = DEFAULT_DB
    i = 0
    while i < len(argv):
        a = argv[i]
        if a == "--db" and i + 1 < len(argv):
            db_path = argv[i + 1]
            i += 2
        elif a.startswith("--db="):
            db_path = a.split("=", 1)[1]
            i += 1
        elif a in ("-h", "--help"):
            print(__doc__)
            sys.exit(0)
        else:
            i += 1
    return db_path


def run(db_path):
    db_path = resolve_db_path(db_path)
    conn = open_db(db_path)
    if conn is None:
        return

    total = stats(conn)
    print(f"CVE database: {db_path}  ({total} records)")
    print("Type a search string to see full CVE details.")
    print("Commands: 'ids <text>' for ID-only output, 'show CVE-...' for one record,")
    print("          'stats' for a count, 'q' to quit.\n")

    while True:
        try:
            line = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye.")
            return

        if not line:
            continue
        low = line.lower()

        if low in QUIT_WORDS:
            print("Goodbye.")
            return

        if low == "stats":
            print(f"{stats(conn)} CVEs in database.\n")
            continue

        if low.startswith("show "):
            cve_id = line.split(None, 1)[1].strip()
            row = fetch_one(conn, cve_id)
            print()
            if row:
                print_record(row)
            else:
                print(f"=== NOT FOUND === {cve_id} is not in the database.\n")
            continue

        if low.startswith("ids "):
            q = line.split(None, 1)[1].strip()
            rows = search(conn, q)
            if not rows:
                print(f"=== NOT FOUND === no CVEs matched '{q}'.\n")
                continue
            rows = sorted(rows, key=lambda r: cve_sort_key(r["cve_id"]))
            print(f"Found {len(rows)} matching CVE(s):\n")
            for r in rows:
                print(r["cve_id"])
            print()
            continue

        rows = search(conn, line)
        if not rows:
            print(f"=== NOT FOUND === no CVEs matched '{line}'.\n")
            continue
        rows = sorted(rows, key=lambda r: cve_sort_key(r["cve_id"]))
        print(f"\nFound {len(rows)} matching CVE(s):\n")
        for r in rows:
            print_record(r)


def main():
    db_path = parse_args(sys.argv[1:])
    run(db_path)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        print("\n--- An error occurred ---")
        traceback.print_exc()
        try:
            input("\nPress Enter to close...")
        except (EOFError, KeyboardInterrupt):
            pass
