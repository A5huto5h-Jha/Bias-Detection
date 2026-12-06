import time
import httpx

API_BASE = "http://127.0.0.1:8000"

REAL_URLS = [
    ("BBC", "https://www.bbc.co.uk/news/articles/cmkgk17zkgqeo?at_medium=RSS&at_campaign=rss"),
    ("BBC", "https://www.bbc.co.uk/news/articles/cv8e0507432jo?at_medium=RSS&at_campaign=rss"),
    ("The Guardian", "https://www.theguardian.com/environment/2026/dec/04/justin-heath-ol-pejeta-conservancy-kenya-arrested-rhino-deaths-aoe"),
    ("The Guardian", "https://www.theguardian.com/world/2026/dec/03/detention-nigerian-journalists-cyberstalking-law-daniel-ojukwu-fisayo-soyombo"),
    ("NPR", "https://www.npr.org/2026/12/05/nx-s1-6066541/trump-renames-2-california-landmarks-in-honor-of-john-wayne-after-airport-name-change"),
    ("NPR", "https://www.npr.org/2026/12/05/nx-s1-6035811/young-nigerians-going-off-campus-and-getting-online-as-social-media-industry-booms"),
    ("Al Jazeera", "https://www.aljazeera.com/opinions/2026/12/6/netanyahus-embrace-of-the-far-right-may-bring-his-demise?traffic_source=rss"),
    ("TechCrunch", "https://techcrunch.com/2026/12/05/openai-and-anthropic-say-newfound-cryptography-vulnerabilities-arent-an-immediate-threat/"),
    ("TechCrunch", "https://techcrunch.com/2026/12/05/youtube-says-its-cutting-off-fully-ai-tracks-from-subscription-payouts/"),
    ("Ars Technica", "https://arstechnica.com/space/2026/12/chinas-military-conducted-the-first-ever-test-of-a-new-kind-of-space-weapon/"),
    ("Ars Technica", "https://arstechnica.com/tech-policy/2026/12/tiktok-pushed-looksmaxxing-self-harm-videos-to-fake-teen-accounts/"),
    ("DW", "https://www.dw.com/en/less-sex-fewer-children-how-technology-is-changing-our-sexuality/a-80123709?maca=en-rss-en-all-1573-rdf"),
    ("France 24", "https://www.france24.com/en/europe/20261206-france-s-le-pen-to-meet-meloni-in-rome-with-eye-on-new-european-alliances"),
    ("CBS News", "https://www.cbsnews.com/news/mj-auman-heather-auman-seagrove-north-carolina-firefighter-shot-dead-48-hours/"),
    ("NASA", "https://science.nasa.gov/image-article/apod-2026-december-6-parker-sounds-of-the-solar-wind/"),
]

CONSENT_MARKERS = (
    "we use cookies",
    "accept all cookies",
    "manage consent",
    "your privacy choices",
    "cookie preferences",
)


def poll_until_complete(client: httpx.Client, inv_id: str, timeout_s: float = 45.0) -> dict:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        resp = client.get(f"{API_BASE}/investigations/{inv_id}")
        resp.raise_for_status()
        data = resp.json()
        if data["status"] in {"done", "failed"}:
            return data
        time.sleep(0.5)
    raise TimeoutError(f"Timed out waiting for investigation {inv_id}")


def main() -> None:
    rows: list[dict] = []
    with httpx.Client(timeout=20.0) as client:
        for idx, (pub_label, url) in enumerate(REAL_URLS, start=1):
            t0 = time.monotonic()
            create_resp = client.post(
                f"{API_BASE}/investigations",
                json={"input_type": "url", "submitted_url": url},
            )
            create_resp.raise_for_status()
            inv_id = create_resp.json()["id"]
            res = poll_until_complete(client, inv_id)
            elapsed = time.monotonic() - t0

            if res["status"] == "done" and res["evidence"]:
                ev = res["evidence"][0]
                loc = ev["location_within_source"]
                text = ev["text"]
                polluted = any(m in text.lower() for m in CONSENT_MARKERS)
                rows.append(
                    {
                        "idx": idx,
                        "publisher": pub_label,
                        "url": url,
                        "job_status": "done",
                        "path": loc.get("extraction_path", "?"),
                        "ext_status": loc.get("extraction_status", "?"),
                        "title_ok": bool(loc.get("title")),
                        "date_ok": bool(ev.get("published_at")),
                        "author_ok": bool(loc.get("author")),
                        "chars": len(text),
                        "polluted": polluted,
                        "elapsed_s": elapsed,
                        "note": (loc.get("title") or "")[:45],
                    }
                )
            else:
                rows.append(
                    {
                        "idx": idx,
                        "publisher": pub_label,
                        "url": url,
                        "job_status": "failed",
                        "path": "none",
                        "ext_status": "failed",
                        "title_ok": False,
                        "date_ok": False,
                        "author_ok": False,
                        "chars": 0,
                        "polluted": False,
                        "elapsed_s": elapsed,
                        "note": (res.get("error_message") or "Unknown error")[:60],
                    }
                )

    print("\n### Live Extraction API Benchmark (15 Real URLs Across 10 Publishers)\n")
    print("| # | Publisher | Status | Path | Chars | Title | Date | Author | Cookie Polluted? | Time (s) | Title / Note |")
    print("| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |")
    for r in rows:
        print(
            f"| {r['idx']} | {r['publisher']} | {r['ext_status']} | {r['path']} | {r['chars']} | "
            f"{'YES' if r['title_ok'] else 'NO'} | {'YES' if r['date_ok'] else 'NO'} | {'YES' if r['author_ok'] else 'NO'} | "
            f"{'YES' if r['polluted'] else 'NO'} | {r['elapsed_s']:.2f} | {r['note'].replace('|', '/')} |"
        )

    succeeded = sum(1 for r in rows if r["job_status"] == "done")
    publishers_ok = len({r["publisher"] for r in rows if r["job_status"] == "done"})
    print(f"\nSummary: {succeeded}/{len(rows)} URLs extracted across {publishers_ok} succeeded publishers ({len({r['publisher'] for r in rows})} tested).")


if __name__ == "__main__":
    main()
