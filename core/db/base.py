from datetime import datetime
import re
import sqlite3
import threading

STOPWORDS = {
    "a","an","and","are","as","at","be","but","by","for","if","in","into","is",
    "it","no","not","of","on","or","such","that","the","their","then","there",
    "these","they","this","to","was","will","with","you","your","yours","i",
    "i'm","it's","its"
}

WORD_RE = re.compile(r"[A-Za-z0-9]+", re.UNICODE)

def tokenize(text):
    """
    Very simple tokenizer: lowercase, split on non-words, remove stopwords.
    Returns a list of terms.
    """
    if not text:
        return []
    text = text.lower()
    terms = WORD_RE.findall(text)
    return [t for t in terms if t not in STOPWORDS]

class DB:
    def __init__(self, path):
        self.path = path
        self.conn = sqlite3.connect(self.path, check_same_thread=False)
        self.conn.execute("PRAGMA journal_mode=WAL;")
        self.conn.execute("PRAGMA synchronous=NORMAL;")
        self._init_schema()
        self.lock = threading.Lock()

    def _init_schema(self):
        with self.conn:
            self.conn.execute("""
            CREATE TABLE IF NOT EXISTS docs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                url TEXT UNIQUE,
                domain TEXT,
                title TEXT,
                text TEXT,
                html BLOB,
                created_at TIMESTAMP,
                length INTEGER
            );
            """)
            self.conn.execute("""
            CREATE TABLE IF NOT EXISTS inv_index (
                term TEXT,
                doc_id INTEGER,
                freq INTEGER,
                FOREIGN KEY(doc_id) REFERENCES docs(id)
            );
            """)
            self.conn.execute("CREATE INDEX IF NOT EXISTS idx_inv_term ON inv_index(term);")
            self.conn.execute("CREATE INDEX IF NOT EXISTS idx_docs_url ON docs(url);")
            self.conn.execute("""
            CREATE TABLE IF NOT EXISTS robots_cache (
                domain TEXT PRIMARY KEY,
                can_fetch INTEGER,
                checked_at TIMESTAMP
            );
            """)
            self.conn.execute("""
            CREATE TABLE IF NOT EXISTS domain_rate_limit (
                domain TEXT PRIMARY KEY,
                last_access REAL
            );
            """)

    def add_document(self, url, domain, title, text, html_bytes, length):
        created_at = datetime.utcnow().isoformat(timespec="seconds")
        with self.lock:
            cur = self.conn.execute(
                "INSERT OR IGNORE INTO docs (url, domain, title, text, html, created_at, length) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                (url, domain, title, text, html_bytes, created_at, length),
            )
            self.conn.commit()
            doc_id = cur.lastrowid
            if doc_id == 0:
                doc_id_row = self.conn.execute("SELECT id FROM docs WHERE url = ?", (url,)).fetchone()
                doc_id = doc_id_row[0]
            return doc_id

    def add_inverted_index(self, doc_id, term, freq):
        with self.lock:
            self.conn.execute(
                "INSERT INTO inv_index (term, doc_id, freq) VALUES (?, ?, ?)",
                (term, doc_id, freq),
            )
            self.conn.commit()

    def get_total_docs(self):
        with self.lock:
            row = self.conn.execute("SELECT COUNT(*) FROM docs").fetchone()
            return row[0] if row else 0

    def get_avg_doc_length(self):
        with self.lock:
            row = self.conn.execute("SELECT AVG(length) FROM docs").fetchone()
            val = row[0]
            return val if val is not None else 0.0

    def get_df(self, term):
        with self.lock:
            row = self.conn.execute("SELECT COUNT(DISTINCT doc_id) FROM inv_index WHERE term = ?", (term,)).fetchone()
            return row[0] if row else 0

    def get_score_rows_for_term(self, term):
        """
        Returns rows: (doc_id, freq, length, url, title)
        Joined to docs table for length, url, title
        """
        with self.lock:
            return self.conn.execute("""
                SELECT inv_index.doc_id, inv_index.freq, docs.length, docs.url, docs.title
                FROM inv_index
                JOIN docs ON inv_index.doc_id = docs.id
                WHERE inv_index.term = ?
            """, (term,)).fetchall()

    def get_doc_length(self, doc_id):
        with self.lock:
            row = self.conn.execute("SELECT length FROM docs WHERE id = ?", (doc_id,)).fetchone()
            return row[0] if row else 0

    def get_doc(self, doc_id):
        with self.lock:
            return self.conn.execute("SELECT id, url, domain, title, text, html FROM docs WHERE id = ?", (doc_id,)).fetchone()

    def get_all_urls_from_db(self):
        with self.lock:
            return [r[0] for r in self.conn.execute("SELECT url FROM docs").fetchall()]

    def get_doc_by_url(self, url):
        with self.lock:
            return self.conn.execute("SELECT id, url, domain, title, text, html FROM docs WHERE url = ?", (url,)).fetchone()

    def add_robots_decision(self, domain, can_fetch):
        with self.lock:
            self.conn.execute(
                "INSERT OR REPLACE INTO robots_cache (domain, can_fetch, checked_at) VALUES (?, ?, ?)",
                (domain, int(bool(can_fetch)), datetime.utcnow().isoformat(timespec="seconds"))
            )
            self.conn.commit()

    def get_robot_decision(self, domain):
        with self.lock:
            row = self.conn.execute("SELECT can_fetch FROM robots_cache WHERE domain = ?", (domain,)).fetchone()
            return bool(row[0]) if row else None

    def close(self):
        try:
            self.conn.commit()
            self.conn.close()
        except Exception:
            pass
