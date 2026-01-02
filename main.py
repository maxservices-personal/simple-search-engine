from core.crawler import Crawler

crawler = Crawler("http://example.com",
                db_path="core/db/search_engine.db",
                max_pages=6000,
                delay=0.5,
                concurrency=2,
)

crawler.crawl() 