"""Read current local JobWeb vacancies without sending publisher credentials."""
from datetime import datetime
from html.parser import HTMLParser
import logging
import re
import time
from urllib.parse import urljoin, urlsplit

BOARDS = {"Ghana": "https://jobwebghana.com/", "Kenya": "https://jobwebkenya.com/",
          "Uganda": "https://jobwebuganda.com/"}
LOG = logging.getLogger(__name__)


class ListingPage(HTMLParser):
    def __init__(self, html):
        super().__init__()
        self.links = []
        self.parts = []
        self.hidden = False
        self.feed(html)
        self.close()
        self.lines = [" ".join(line.split()) for line in "".join(self.parts).splitlines()
                      if line.strip()]

    def handle_starttag(self, tag, attrs):
        if tag in ("script", "style", "noscript"):
            self.hidden = True
        if self.hidden:
            return
        if tag == "a":
            href = dict(attrs).get("href") or ""
            self.links.append(href)
        if tag in ("p", "div", "li", "br", "h1", "h2", "h3", "h4", "time"):
            self.parts.append("\n")

    def handle_endtag(self, tag):
        if tag in ("script", "style", "noscript"):
            self.hidden = False
        if tag in ("p", "div", "li", "h1", "h2", "h3", "h4", "time"):
            self.parts.append("\n")

    def handle_data(self, data):
        if not self.hidden:
            self.parts.append(data)


def parse_date(value):
    value = re.sub(r"^(?:Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday),? +", "", value, flags=re.I)
    value = re.sub(r"(?<=\d)(st|nd|rd|th)\b", "", value, flags=re.I)
    value = " ".join(value.replace(",", " ").replace("/", " ").split())
    for fmt in ("%d %b %Y", "%d %B %Y", "%b %d %Y", "%B %d %Y", "%Y-%m-%d"):
        try:
            return datetime.strptime(value, fmt).date()
        except ValueError:
            pass
    return None


def read_post(html, url, country, today):
    page = ListingPage(html)
    lines = page.lines
    # JobWeb puts the publication date immediately above the vacancy title.
    dated = next(((i, parse_date(s)) for i, s in enumerate(lines)
                  if re.fullmatch(r"\d{1,2} [A-Za-z]+ \d{4}", s)), None)
    if not dated:
        return
    i, posted = dated
    if not posted or not 0 <= (today - posted).days <= 30 or i+1 >= len(lines):
        return
    title, sep, byline = lines[i+1].rpartition(" at ")
    if not sep:
        title, byline = lines[i+1], ""
    detail = "\n".join(lines[i+2:])

    def field(name):
        match = re.search(r"^" + name + r"[ \t]*:[ \t]*(.*)$", detail, re.I | re.M)
        return match[1].strip() if match else ""

    company = field("Company") or byline
    if field("Location").casefold() != country.casefold() or not company or not title:
        return
    if any(v.startswith(("=", "+", "-", "@")) for v in (company, title)):
        return
    sections = re.split(r"(?im)^(?:Job Description|Method of Application|How to Apply)\s*$",
                        detail, maxsplit=2)
    if len(sections) != 3:
        return
    description = sections[1].strip(" \n*-")
    apply = re.split(r"(?i)Apply for this Job|Related Jobs", sections[2])[0]
    if len(description) < 120 or not re.search(r"(?i)apply|submit|send|click here|@", apply):
        return
    if re.search(r"(?i)applications? (?:are )?closed|job (?:has )?expired", detail):
        return
    end = re.search(r"(?im)^(?:application deadline|closing date|deadline)\s*[:\-]?\s*([^\n]+)", detail)
    deadline = parse_date(end[1].strip(" .")) if end else None
    if end and (not deadline or deadline < today):
        return
    # Link to the original role's instructions, never the site's generic CV portal.
    return {"Job Title": title.strip(), "Company Name": company.strip(),
            "Job Location": country, "Date Posted": posted.isoformat(),
            "Deadline": deadline.isoformat() if deadline else "",
            "Job Description": description[:12000], "Job Type": field("Job type"),
            "Job URL": url, "Application": url}


def recent_posts(path, today):
    """Match recently published titles across boards, allowing later re-advertisements."""
    import csv
    with open(path, newline="", encoding="utf-8-sig") as fh:
        for row in csv.DictReader(fh):
            if (row.get("Status") or "").split("|")[0] != "posted":
                continue
            stamp = parse_date((row.get("Timestamp") or "")[:10])
            if stamp and 0 <= (today-stamp).days <= 30:
                yield row


def jobweb_jobs(country, today, get, processed_urls, existing, pause=time.sleep):
    home = BOARDS[country]
    index = urljoin(home, "jobs/") if country == "Uganda" else home
    seen = set(processed_urls)

    def signature(row):
        return tuple(re.sub(r"\W+", "", str(row.get(k, "")).casefold())
                     for k in ("Job Title", "Company Name"))

    existing = list(existing)
    keys = {signature(row) for row in existing}
    seen.update(row.get("Job URL") for row in existing)

    def fetch(url):
        response = get(url, timeout=(4, 12), allow_redirects=False,
                       headers={"User-Agent": "MimusJobs/1.0 (+https://mimusjobs.com/)"})
        if response.status_code != 200:
            raise ValueError(f"HTTP {response.status_code}")
        return response.text

    try:
        links = ListingPage(fetch(index)).links
    except (ValueError, OSError) as exc:
        LOG.warning("JobWeb %s index unavailable: %s", country, exc)
        return []
    rows, attempts = [], 0
    for href in links:
        if attempts >= 12 or len(rows) >= 8:
            break
        try:
            link = urlsplit(urljoin(index, href))
            if (link.scheme != "https" or link.netloc != urlsplit(home).netloc
                    or not re.fullmatch(r"/jobs/[\w-]+/?", link.path)):
                continue
            url = home.rstrip("/") + link.path.rstrip("/") + "/"
            if url in seen or url.rstrip("/") in seen:
                continue
            seen.add(url)
            attempts += 1
            pause(1.5)
            row = read_post(fetch(url), url, country, today)
            if row and signature(row) not in keys:
                rows.append(row)
                keys.add(signature(row))
        except (OSError, ValueError, TypeError) as exc:
            LOG.warning("Skipping JobWeb detail: %s", type(exc).__name__)
    LOG.info("JobWeb %s: %d details checked, %d new local candidates", country, attempts, len(rows))
    return rows
