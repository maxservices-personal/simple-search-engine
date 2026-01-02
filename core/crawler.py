#!/usr/bin/env python3
"""
Complete crawler + inverted index for a simple search engine.

Features:
- Crawl with depth limit, max pages, per-domain politeness
- robots.txt respect (cached)
- Link extraction within domain (configurable)
- HTML parsing: extract title and visible text
- Store pages in SQLite
- Build inverted index (term -> (doc_id, freq))
- Simple BM25-based search over indexed docs
- Resume from DB
- CLI: crawl or search

Logging: timestamped stdout logs via log()
"""

import argparse
import threading
import queue
import time
import sqlite3
import requests
import hashlib
import re
import sys
from fake_useragent import UserAgent
import math
from urllib.parse import urlparse, urljoin, urldefrag
from html import unescape
from collections import Counter, defaultdict
from datetime import datetime

from bs4 import BeautifulSoup
import urllib.robotparser as robotparser


USER_AGENT = "MaxSearchCrawler/1.0"
HEADERS = {"User-Agent": USER_AGENT}
REQUEST_TIMEOUT = 12

def log(msg):
    ts = datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ")
    print(f"[{ts}] {msg}", file=sys.stdout, flush=True)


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

def extract_text_and_title(html_bytes):
    """
    Given HTML bytes, extract visible text and title using BeautifulSoup.
    Returns (text, title)
    """
    try:
        soup = BeautifulSoup(html_bytes, "html.parser")
        title_tag = soup.find("title")
        title = title_tag.get_text(strip=True) if title_tag else ""
        for tag in soup(["script", "style", "noscript"]):
            tag.decompose()
        text = soup.get_text(separator="\n", strip=True)
        text = unescape(text)
        text = re.sub(r"\s+", " ", text).strip()
        return text, title
    except Exception as e:
        log(f"[error] extract_text_and_title failed: {e}")
        return "", ""

def extract_links(html_text, base_url):
    """
    Extract absolute links from HTML content.
    """
    try:
        soup = BeautifulSoup(html_text, "html.parser")
        links = set()
        for a in soup.find_all("a", href=True):
            href = a["href"]
            href = urljoin(base_url, href)
            href, _frag = urldefrag(href)
            if href.startswith("http://") or href.startswith("https://"):
                links.add(href)
        return links
    except Exception as e:
        log(f"[error] extract_links failed for {base_url}: {e}")
        return set()

def normalize_url(url):
    """
    Basic normalization: remove fragments, normalize scheme/host, strip whitespace.
    """
    if not url:
        return url
    url, _frag = urldefrag(url)
    url = url.strip()
    return url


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


def can_fetch_url(db, url):
    """
    Check robots.txt cache in DB; if absent, fetch robots.txt once and cache decision.
    This function returns True if allowed, False if disallowed.
    """
    domain = urlparse(url).netloc
    decision = db.get_robot_decision(domain)
    if decision is not None:
        log(f"[robots] cached decision for {domain}: {decision}")
        return decision

    robots_url = urljoin(f"{urlparse(url).scheme}://{domain}", "/robots.txt")
    rp = robotparser.RobotFileParser()
    try:
        log(f"[robots] fetching robots.txt: {robots_url}")
        resp = requests.get(robots_url, timeout=8, headers={"User-Agent": USER_AGENT})
        if resp.status_code == 200 and resp.text:
            rp.parse(resp.text.splitlines())
            can_fetch = rp.can_fetch(USER_AGENT, url)
            log(f"[robots] parsed robots.txt for {domain}, can_fetch={can_fetch}")
        else:
            log(f"[robots] robots.txt not found or inaccessible for {domain} (status={resp.status_code}), assuming allowed")
            can_fetch = True
    except Exception as e:
        log(f"[robots] error fetching robots.txt for {domain}: {e} (assuming allowed)")
        can_fetch = True

    db.add_robots_decision(domain, can_fetch)
    return can_fetch


class Crawler:
    def __init__(self, start_url, db_path, max_depth=2, max_pages=500, delay=1.0, concurrency=8, same_domain=True, user_agent=USER_AGENT):
        self.start_url = normalize_url(start_url)
        self.max_depth = max_depth
        self.max_pages = max_pages
        self.delay = delay
        self.concurrency = max(1, concurrency)
        self.same_domain = same_domain
        self.user_agent = UserAgent().random

        self.db = DB(db_path)

        self.visited = set(self._load_visited_from_db())
        self.visited_lock = threading.Lock()

        self.frontier = queue.Queue()
        self.domain_last_access = {}  
        self.domain_lock = threading.Lock()

        self.stop_event = threading.Event()
        self.pages_crawled = 0
        self.pages_crawled_lock = threading.Lock()

        self.domain = urlparse(self.start_url).netloc

        if self.start_url not in self.visited:
            self.frontier.put((self.start_url, 0))

        self.robots_cache = {}

    def _load_visited_from_db(self):
        urls = []
        try:
            urls = self.db.get_all_urls_from_db()
            log(f"[db] Loaded {len(urls)} previously saved URLs from DB (resume).")
        except Exception as e:
            log(f"[db] Error loading visited URLs: {e}")
            urls = []
        return urls

    def _wait_for_domain(self, domain):
        """
        Enforce per-domain politeness by ensuring at least self.delay between requests to the same domain.
        """
        if self.delay <= 0:
            return
        with self.domain_lock:
            last = self.domain_last_access.get(domain, 0)
            now = time.time()
            wait = self.delay - (now - last)
            if wait > 0:
                log(f"[politeness] waiting {wait:.2f}s for domain={domain}")
                time.sleep(wait)
            self.domain_last_access[domain] = time.time()

    def _fetch_html(self, url):
        """
        Fetch a URL and return (content_bytes, content_type, text_body)
        """
        try:
            headers = {"User-Agent": self.user_agent}
            resp = requests.get(url, timeout=REQUEST_TIMEOUT, headers=headers)
            if resp.status_code != 200:
                log(f"[fetch] non-200 status={resp.status_code} url={url}")
                return None, None, None
            content_type = resp.headers.get("Content-Type", "")
            return resp.content, content_type, resp.text
        except requests.exceptions.RequestException as e:
            log(f"[fetch] RequestException for {url}: {e}")
            return None, None, None
        except Exception as e:
            log(f"[fetch] Unexpected error for {url}: {e}")
            return None, None, None

    def _extract_and_index(self, url, depth, html_bytes, content_type):
        """
        Extract text/title and write to DB; then index tokens into inv_index.
        """
        text, title = ("", "")
        length = 0
        if html_bytes and content_type and "text/html" in content_type:
            text, title = extract_text_and_title(html_bytes)
            length = len(text.split()) if text else 0
        else:
            text = ""
            title = ""
            length = 0

        domain = urlparse(url).netloc
        try:
            doc_id = self.db.add_document(url, domain, title, text, html_bytes, length)
            log(f"[db] Added doc_id={doc_id} url={url} length={length}")
        except Exception as e:
            log(f"[db] Failed to add document {url}: {e}")
            return

        if not text:
            return

        tokens = tokenize(text)
        freqs = Counter(tokens)
        for term, freq in freqs.items():
            try:
                self.db.add_inverted_index(doc_id, term, freq)
            except Exception as e:
                log(f"[db] Failed to add index ({term}, doc={doc_id}): {e}")

    def _process_html(self, url, depth):
        log(f"[crawl] Processing depth={depth} url={url}")

        try:
            if not can_fetch_url(self.db, url):
                log(f"[robots] Skipping disallowed by robots.txt: {url}")
                with self.visited_lock:
                    self.visited.add(url)
                return
        except Exception as e:
            log(f"[robots] Error checking robots for {url}: {e} (proceeding)")

        domain = urlparse(url).netloc
        self._wait_for_domain(domain)

        content, ctype, html_text = self._fetch_html(url)
        if not content:
            log(f"[error] Failed to fetch or empty content: {url}")
            with self.visited_lock:
                self.visited.add(url)
            return

        with self.visited_lock:
            self.visited.add(url)

        log(f"[fetch] ok content-type={ctype} bytes={len(content) if content else 0} url={url}")

        try:
            self._extract_and_index(url, depth, content, ctype or "")
            log(f"[index] Indexed page url={url}")
        except Exception as e:
            log(f"[error] Indexing failed for {url}: {e}")

        if html_text and ctype and "text/html" in ctype:
            links = extract_links(html_text, url)
            log(f"[links] Found {len(links)} links on {url}")

            enqueued = 0
            for link in links:
                if depth + 1 > self.max_depth:
                    continue
                if self.same_domain and urlparse(link).netloc != self.domain:
                    continue
                l = normalize_url(link)
                with self.visited_lock:
                    already_visited = (l in self.visited)
                if not already_visited:
                    try:
                        self.frontier.put((l, depth + 1))
                        enqueued += 1
                    except Exception as e:
                        log(f"[error] Failed to enqueue {l}: {e}")

            log(f"[links] Enqueued {enqueued} new URLs from {url}")

    def crawl(self):
        """
        Start worker threads and drive crawling until frontier drained or limits hit.
        """
        log("[crawl] Starting crawler")
        log(f"[crawl] start_url={self.start_url}, max_depth={self.max_depth}, max_pages={self.max_pages}, concurrency={self.concurrency}, delay={self.delay}, same_domain={self.same_domain}")

        workers = []
        for i in range(self.concurrency):
            t = threading.Thread(target=self._worker_loop, name=f"worker-{i}", daemon=True)
            t.start()
            workers.append(t)

        try:
            while not self.stop_event.is_set():
                with self.pages_crawled_lock:
                    if self.pages_crawled >= self.max_pages:
                        log("[crawl] Reached max-pages limit")
                        self.stop_event.set()
                        break

                try:
                    item = self.frontier.get(timeout=1.0)
                except queue.Empty:
                    continue
                else:
                    self.frontier.put(item)
                    time.sleep(0.01)
                    continue

            log("[crawl] Waiting for queue to drain and workers to finish...")
            self.frontier.join()
        except KeyboardInterrupt:
            log("[crawl] KeyboardInterrupt received, shutting down gracefully...")
            self.stop_event.set()
        finally:
            self.stop_event.set()
            for w in workers:
                w.join(timeout=1.0)
            self.db.close()

        log(f"[done] Crawling finished. Pages crawled (approx): {self.pages_crawled}")

    def _worker_loop(self):
        tid = threading.current_thread().name
        log(f"[worker {tid}] started")
        while not self.stop_event.is_set():
            try:
                url, depth = self.frontier.get(timeout=0.5)
            except queue.Empty:
                continue

            log(f"[worker {tid}] dequeued depth={depth} url={url}")

            with self.visited_lock:
                if url in self.visited:
                    log(f"[worker {tid}] skip visited {url}")
                    self.frontier.task_done()
                    continue

            if depth > self.max_depth:
                log(f"[worker {tid}] skip depth>max {url}")
                self.frontier.task_done()
                continue

            if self.same_domain and urlparse(url).netloc != self.domain:
                log(f"[worker {tid}] skip cross-domain {url}")
                self.frontier.task_done()
                continue

            try:
                self._process_html(url, depth)
            except Exception as e:
                log(f"[worker {tid}] ERROR processing {url}: {e}")

            with self.pages_crawled_lock:
                self.pages_crawled += 1
                crawled = self.pages_crawled

            log(f"[worker {tid}] pages_crawled={crawled}")

            if crawled >= self.max_pages:
                log(f"[worker {tid}] reached max-pages, signaling stop")
                self.stop_event.set()

            self.frontier.task_done()

        log(f"[worker {tid}] stopped")

