"""The NHANES cycles 2005 to 2010 of the evaluation sample, with their recorded checksums.

Read the public use terms first: https://www.cdc.gov/nchs/policy/data-user-agreement.html
"""
import csv
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from study.tasks import nhanes_sources as sources

EXTRA = (2005, 2007, 2009)
MANIFEST = Path(__file__).with_name('nhanes_extra.csv')


def entries():
    for year, suffix in zip(EXTRA, 'DEF'):
        for key in (*sources.COMMON, 'GHB', 'BIO', 'CBC'):
            stem = 'BIOPRO' if key == 'BIO' else key
            yield year, key, f'https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/{year}/DataFiles/{stem}_{suffix}.xpt'
        yield year, 'LMF', ('https://ftp.cdc.gov/pub/Health_Statistics/NCHS/datalinkage/'
                            f'linked_mortality/NHANES_{year}_{year + 1}_MORT_2019_PUBLIC.dat')


def fetch_extra(cache):
    cache.mkdir(mode=0o700, parents=True, exist_ok=True)
    with MANIFEST.open() as stream:
        digest = {row['url']: row['sha256'] for row in csv.DictReader(stream)}
    rows = list(entries())
    if set(digest) != {url for _, _, url in rows}:
        raise ValueError('The expected input list and manifest differ')
    with ThreadPoolExecutor(3) as pool:
        jobs = {(year, key): pool.submit(sources.download, cache, url, digest[url]) for year, key, url in rows}
        return {entry: job.result()[0] for entry, job in jobs.items()}
