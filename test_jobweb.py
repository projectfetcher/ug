"""No external services or WordPress calls."""
from datetime import date
import unittest
from types import SimpleNamespace
from jobweb import BOARDS, jobweb_jobs, read_post

TODAY = date(2026, 12, 27)


def page(market="Ghana", title="Assistant Manager"):
    return f"""<div><span>23 Dec 2026</span><h1>{title} at Local Industries</h1></div>
    <ul><li>Company: </li><li>Location: <a href="/">{market}</a></li>
    <li>Job type: Full-Time</li></ul>
    <h2>Job Description</h2><p>{'Manage the service team and ensure customer records are kept up to date. ' * 3}</p>
    <script>ignore me</script><h3>Method of Application</h3>
    <p><a href="https://example.org/careers">Click here to apply</a></p>
    <p>Closing Date : 31st Jan, 2027</p>"""


class JobWebTests(unittest.TestCase):
    def test_country_dates_and_instructions(self):
        for market, home in BOARDS.items():
            url = home + "jobs/role/"
            raw = page(market)
            row = read_post(raw, url, market, TODAY)
            self.assertEqual(row["Company Name"], "Local Industries")
            self.assertEqual(row["Application"], url)
            self.assertEqual(row["Deadline"], "2027-01-31")
            self.assertNotIn("ignore me", row["Job Description"])
            for old, new in (("31st Jan, 2027", "Yesterday"), ("31st Jan, 2027", "December 26, 2026"),
                             ("23 Dec 2026", "28 Dec 2026"), ("23 Dec 2026", "12 Nov 2026"),
                             ("Click here to apply", "Unavailable"), (market, "Australia"),
                             ("Assistant Manager", "=FORMULA"), ("Job Description", "Expired")):
                self.assertIsNone(read_post(raw.replace(old, new), url, market, TODAY))

    def test_origin_limits_tracking_and_duplicates(self):
        home = BOARDS["Kenya"]
        index = '<a href="https://fake.invalid/jobs/test/">Bad</a><a href="/jobs/1/?ref=x">Role</a>'
        index += "".join(f'<a href="/jobs/{i}/">Role</a>' for i in range(30))
        calls = []
        def get(url, **options):
            self.assertFalse(options["allow_redirects"])
            self.assertTrue(url.startswith(home))
            calls.append(url)
            if url.endswith("/2/"):
                raise TimeoutError
            return SimpleNamespace(text=index if url == home else page("Kenya"), status_code=200)
        def collect(existing):
            return jobweb_jobs("Kenya", TODAY, get, {home+"jobs/0/"}, existing, pause=lambda _: None)
        first = collect([])
        self.assertEqual(len(first), 1)
        self.assertEqual(first[0]["Job URL"], home+"jobs/1/")
        self.assertEqual(len(calls), 13)
        self.assertNotIn(home+"jobs/0/", calls)
        self.assertEqual(collect(first), [])

    def test_uganda_archive_and_recent_tracker(self):
        import tempfile
        from jobweb import recent_posts
        home = BOARDS["Uganda"]
        def get(url, **options):
            if url == home + "jobs/":
                return SimpleNamespace(status_code=200, text='<a href="/jobs/local-role/">Post</a>')
            self.assertEqual(url, home + "jobs/local-role/")
            text = page("Uganda").replace("Method of Application", "How to Apply")
            return SimpleNamespace(status_code=200, text=text)
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8") as fh:
            fh.write("Job Title,Company Name,Timestamp,Status\n"
                     "Assistant Manager,Local Industries,2026-12-25T10:00:00,posted|wp_id=1\n"
                     "Another,Local Industries,2026-12-24,failed\n"
                     "Old,Local Industries,2026-01-02,posted\n")
            fh.flush()
            history = list(recent_posts(fh.name, TODAY))
            self.assertEqual(len(history), 1)
            self.assertFalse(jobweb_jobs("Uganda", TODAY, get, set(), history, pause=lambda _: None))
            self.assertEqual(len(jobweb_jobs("Uganda", TODAY, get, set(), [], pause=lambda _: None)), 1)

    def test_network_failure(self):
        def get(url, **kwargs):
            raise TimeoutError()
        self.assertEqual(jobweb_jobs("Ghana", TODAY, get, set(), []), [])


if __name__ == "__main__":
    unittest.main()
