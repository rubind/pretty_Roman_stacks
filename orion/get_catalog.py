from pathlib import Path
import csv
from io import TextIOWrapper
from urllib.request import urlopen
from urllib.parse import urlencode

endpoint = "https://gea.esac.esa.int/tap-server/tap/sync"
query = """SELECT source_id, ra, dec, pmra, pmdec, ref_epoch, phot_g_mean_mag, ruwe
FROM gaiadr3.gaia_source
WHERE 1=CONTAINS(POINT('ICRS',ra,dec),CIRCLE('ICRS',83.82,-5.3875,1.7))
AND pmra IS NOT NULL AND pmdec IS NOT NULL"""
request = urlencode(dict(REQUEST="doQuery", LANG="ADQL", FORMAT="csv", QUERY=query,
                         MAXREC=1000000)).encode()
out = Path("gaia_pm_nog.csv")
temp = out.with_suffix(".tmp")
with urlopen(endpoint, request, timeout=180) as response, temp.open("w") as stream:
    rows = csv.reader(TextIOWrapper(response, encoding="utf-8"))
    columns = next(rows)
    assert columns == ["source_id", "ra", "dec", "pmra", "pmdec", "ref_epoch",
                       "phot_g_mean_mag", "ruwe"], columns
    writer = csv.writer(stream)
    writer.writerow(columns)
    count = 0
    for row in rows:
        if len(row) != len(columns):
            raise ValueError("TAP returned a malformed or truncated row")
        writer.writerow(row)
        count += 1
assert 48697 < count < 81882, count
temp.replace(out)
print("Gaia DR3 no-magnitude-limit sources with proper motions:", count)
