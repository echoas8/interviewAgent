import sqlite3


conn = sqlite3.connect("src/data/knowledge.db")
conn.row_factory = sqlite3.Row
cur = conn.cursor()

cur.execute("""
SELECT name
FROM sqlite_master
WHERE type='table'
ORDER BY name;
""")

tables = [row["name"] for row in cur.fetchall()]

for table in tables:
    print(f"\n===== Table: {table} =====")

    cur.execute(f'SELECT * FROM "{table}" LIMIT 1;')
    row = cur.fetchone()

    if row is None:
        print("No rows.")
        continue

    for key in row.keys():
        value = row[key]

        # 避免直接打印很长的 BLOB，例如 embedding
        if isinstance(value, bytes):
            print(f"{key}: <BLOB, {len(value)} bytes>")
        else:
            print(f"{key}: {value}")

conn.close()