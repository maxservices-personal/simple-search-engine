from collections import defaultdict
import math
import os
import re
from typing import Optional
from core.db.base import DB, tokenize
from bs4 import BeautifulSoup
from urllib.parse import urljoin, urlparse

from helper.interfaces import WebResult

class SearchEngine:
    def __init__(self, db_path):
        self.db = DB(db_path)
        self._df_cache = {}
        self._rows_cache = {}

    def _reset_caches(self):
        self._df_cache.clear()
        self._rows_cache.clear()

    def _bm25_score(self, term, N, df, freq, dl, avgdl, k1=1.5, b=0.75):
        if df == 0:
            return 0.0
        idf = math.log((N - df + 0.5) / (df + 0.5) + 1e-9)
        denom = freq + k1 * (1 - b + b * (dl / (avgdl + 1e-9)))
        return idf * ((freq * (k1 + 1)) / (denom + 1e-9))

    def _get_df(self, term):
        if term in self._df_cache:
            return self._df_cache[term]
        df = self.db.get_df(term)
        self._df_cache[term] = df
        return df

    def _get_rows(self, term):
        if term in self._rows_cache:
            return self._rows_cache[term]
        rows = self.db.get_score_rows_for_term(term)
        self._rows_cache[term] = rows
        return rows

    def _generate_snippet(self, text, terms, snippet_words=30):
        """
        Create a short snippet centered on the first occurrence of any term.
        If no occurrence found, return the first snippet_words words of text.
        """
        if not text:
            return ""
        text_words = text.split()
        lowered = text.lower()
        first_pos = None
        first_idx_word = None
        for t in terms:
            idx = lowered.find(t)
            if idx >= 0 and (first_pos is None or idx < first_pos):
                first_pos = idx
        if first_pos is not None:
            term_found = None
            for i, w in enumerate(text_words):
                if any(t == re.sub(r'\W+', '', w.lower()) for t in terms):
                    first_idx_word = i
                    break
            if first_idx_word is None:
                snippet = " ".join(text_words[:snippet_words])
            else:
                start = max(0, first_idx_word - snippet_words // 3)
                end = min(len(text_words), start + snippet_words)
                snippet = " ".join(text_words[start:end])
        else:
            snippet = " ".join(text_words[:snippet_words])
        def highlight(m):
            core = re.sub(r'\W+', '', m.group(0))
            if core.lower() in terms:
                return m.group(0).upper()
            return m.group(0)
        try:
            pattern = re.compile(r"\w+", flags=re.UNICODE)
            snippet = pattern.sub(lambda m: highlight(m), snippet)
        except Exception:
            pass
        return snippet.strip()

    def search(
        self,
        query,
        top_k=10,
        title_boost=1.5,
        phrase_bonus=3.0,
        with_image=True
    ):
        self._reset_caches()

        terms = tokenize(query)
        if not terms:
            return []

        N = self.db.get_total_docs()
        if N == 0:
            return []

        avgdl = self.db.get_avg_doc_length() or 1.0
        term_set = set(terms)


        scores = defaultdict(float)
        term_hits = defaultdict(set)
        doc_meta = {}

        MAX_DOCS_PER_TERM = 500  

        for term in terms:
            df = self._get_df(term)
            if df == 0:
                continue

            rows = self._get_rows(term)[:MAX_DOCS_PER_TERM]

            for doc_id, freq, dl, url, title in rows:
                dl = dl or 0
                score = self._bm25_score(term, N, df, freq, dl, avgdl)

                if title:
                    title_tokens = set(tokenize(title))
                    if term in title_tokens:
                        score *= title_boost

                scores[doc_id] += score
                term_hits[doc_id].add(term)

                if doc_id not in doc_meta:
                    doc_meta[doc_id] = (url, title or "")

        if not scores:
            return []


        CANDIDATE_LIMIT = max(top_k * 20, 200)
        candidates = sorted(
            scores.items(),
            key=lambda x: x[1],
            reverse=True
        )[:CANDIDATE_LIMIT]


        results: list[WebResult] = []

        for doc_id, base_score in candidates:
            doc_row = self.db.get_doc(doc_id)
            if not doc_row:
                continue

            _, url, domain, title, text, html = doc_row
            text = text or ""
            title = title or ""

            score = base_score

            coverage = len(term_hits[doc_id]) / len(term_set)
            score *= (1.0 + coverage)

            lowered = text.lower()
            positions = [
                lowered.find(t) for t in term_set if t in lowered
            ]
            positions = [p for p in positions if p >= 0]

            if len(positions) >= 2:
                spread = max(positions) - min(positions)
                score += phrase_bonus / (1.0 + spread / 50.0)

            title_tokens = set(tokenize(title))
            title_hits = len(term_set & title_tokens)
            if title_hits:
                score += title_hits * title_boost

            if len(text) > 5000:
                score *= 0.85

            snippet = self._generate_snippet(text or title, terms)

            image_url = None
            if with_image:
                image_url = self._find_best_image(html, url, terms)

            results.append(
                WebResult(
                    score=score,
                    url=url,
                    title=title,
                    snippet=snippet,
                    domain=domain or "",
                    image_url=image_url or ""
                )
            )

        results.sort(key=lambda r: r.score, reverse=True)
        return results[:top_k]

    

    def _find_best_image(self, html, base_url=None, terms=None):
        """
        Return the single best image URL for a document.
        """
        if not html:
            return None

        terms = terms or []
        soup = BeautifulSoup(html, 'html.parser')

        og = soup.find('meta', property='og:image')
        if og and og.get('content'):
            return urljoin(base_url, og['content'])

        best_score = 0.0
        best_src = None

        for img in soup.find_all('img'):
            src = _normalize_src(img)
            if not src:
                continue

            src = urljoin(base_url, src)

            if not IMAGE_EXT_RE.search(src):
                continue

            if any(bad in src.lower() for bad in BAD_KEYWORDS):
                continue

            width = _safe_int(img.get('width'))
            height = _safe_int(img.get('height'))
            area = width * height

            if area and area < 10_000:
                continue

            score = 0.0

            if area:
                score += math.log1p(area)

            score *= _aspect_ratio_penalty(width, height)

            score += _text_relevance_score(img.get('alt'), terms)
            score += _text_relevance_score(img.get('title'), terms)
            score += _filename_score(src, terms)

            if score > best_score:
                best_score = score
                best_src = src

        return best_src

    def search_images(self, query, top_k=10, title_boost=2.0, phrase_bonus=3.0):
        """
        Image search with relevance-aware image selection.
        Returns:
            (image_url, page_url, title, score, snippet)
        """
        terms = tokenize(query)
        if not terms:
            return []

        page_results = self.search(
            query,
            top_k=top_k * 2,  
            title_boost=title_boost,
            phrase_bonus=phrase_bonus,
            with_image=False
        )

        image_results = []
        seen_images = set()

        for result_p in page_results:
            url, title, score, snippet = result_p.url, result_p.title, result_p.score, result_p.snippet
            doc = self.db.get_doc_by_url(url)
            if not doc:
                continue

            _, _, _, _, _, html = doc

            img = self._find_best_image(
                html,
                base_url=url,
                terms=terms
            )

            if not img or img in seen_images:
                continue

            seen_images.add(img)

            image_score = score * 1.1

            image_results.append(
                {
                    "image": 
                        {
                            "image_url": img,
                            "url": url,
                            "title": title,
                            "_score": image_score,
                            "snippet": snippet 
                        }
                    
                },
            )

            if len(image_results) >= top_k:
                break

        return image_results

    

IMAGE_EXT_RE = re.compile(r'\.(jpg|jpeg|png|webp)$', re.I)
BAD_KEYWORDS = ('icon', 'logo', 'sprite', 'avatar', 'emoji')


def _safe_int(v):
    try:
        return int(v)
    except Exception:
        return 0


def _normalize_src(img):
    """
    Handle lazy-loaded images gracefully.
    """
    return (
        img.get('src') or
        img.get('data-src') or
        img.get('data-original') or
        img.get('data-lazy-src')
    )


def _aspect_ratio_penalty(w, h):
    """
    Penalize extreme aspect ratios.
    """
    if w == 0 or h == 0:
        return 1.0
    ratio = w / h
    return 1.0 if 0.5 <= ratio <= 2.0 else 0.6


def _filename_score(src, terms):
    name = os.path.basename(urlparse(src).path).lower()
    return sum(1.0 for t in terms if t in name)


def _text_relevance_score(text, terms):
    if not text:
        return 0.0
    text = text.lower()
    return sum(1.5 for t in terms if t in text)
