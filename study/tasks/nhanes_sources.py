"""Retrieve fixed public NHANES releases from the CDC using only public endpoints.

Use is restricted to statistical analysis and reporting under the NCHS Data User
Agreement at https://www.cdc.gov/nchs/policy/data-user-agreement.html.
"""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from time import sleep
from urllib.request import urlopen


YEARS = (1999, 2001, 2003, 2011, 2013)
CONFIG = {
    1999: ("", "LAB10", "LAB18", "LAB25"),
    2001: ("_B", "L10", "L40", "L25"),
    2003: ("_C", "L10", "L40", "L25"),
    2011: ("_G", "GHB", "BIOPRO", "CBC"),
    2013: ("_H", "GHB", "BIOPRO", "CBC"),
}
COMMON = ("DEMO", "BMX", "BPX", "BPQ", "MCQ", "DIQ", "SMQ", "HUQ")
MANIFEST = Path(__file__).with_name("nhanes_sources.sha256")


def urls():
    for year in YEARS:
        ext, gh, bio, cbc = CONFIG[year]
        for key, name in [(k, k) for k in COMMON]+[("GHB", gh), ("BIO", bio), ("CBC", cbc)]:
            url = f"https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/{year}/DataFiles/{name}{ext}.xpt"
            yield year, key, url
        yield year, "LMF", ("https://ftp.cdc.gov/pub/Health_Statistics/NCHS/datalinkage/"
                           f"linked_mortality/NHANES_{year}_{year+1}_MORT_2019_PUBLIC.dat")


def download(cache, url, expected):
    local = cache / url.rsplit("/", 1)[-1]
    if local.exists():
        raw = local.read_bytes()
    else:
        for attempt in range(3):
            try:
                with urlopen(url, timeout=75) as r:
                    raw = r.read()
                break
            except OSError:
                if attempt == 2:
                    raise
                sleep(2**attempt)
    digest = sha256(raw).hexdigest()
    if expected is not None and digest != expected:
        raise RuntimeError(f"SHA256 mismatch for {local.name}. Check release version.")
    if local.suffix == ".xpt" and not raw.startswith(b"HEADER RECORD"):
        raise RuntimeError(f"Unexpected transport header for {local.name}")
    if not local.exists():
        with local.open("xb") as handle:
            handle.write(raw)
    return local, digest


def fetch(cache):
    cache.mkdir(mode=0o700, parents=True, exist_ok=True)
    hashes = {line.split()[1]: line.split()[0] for line in MANIFEST.read_text().splitlines()}
    entries = list(urls())
    if set(hashes) != {url for _, _, url in entries}:
        raise ValueError("The expected input list and manifest differ")
    with ThreadPoolExecutor(3) as workers:
        jobs = {(year, key): workers.submit(download, cache, url, hashes[url]) for year, key, url in entries}
        return {entry: job.result()[0] for entry, job in jobs.items()}
