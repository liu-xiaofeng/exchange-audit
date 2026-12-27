"""Source Data workbook of the paper, from results/ only. Written to output/Source_Data.xlsx.

    python -m study.report.source_data

sheets.csv lists the sheets: the table in results/, which of its rows are shown, the unit of the values and what their limits are.
"""
import pandas as pd

from study.paths import RESULTS, ROOT

OUT = ROOT / 'output' / 'Source_Data.xlsx'
SHEETS = pd.read_csv(ROOT / 'study' / 'report' / 'sheets.csv', keep_default_na=False)
README = (
    'Aggregate values behind every figure and table. No individual records. The sheet "Units and limits" explains the values of each sheet '
    'and what its limits are.',
    'Names of columns: alpha is the capacity. rule is primary (the strata named in the sheet Tasks) or single (one list). model_ref (or reference) '
    'is the current model and model_new (or model) the new one; set_ref and set_new are their predictor sets.',
    'Methods: logistic is logistic regression, logistic_rcs the same with splines and an age-by-sex interaction, boost gradient boosting, '
    'boost_cv tuned boosting, resnet the residual network, transformer the Transformer, tabicl the foundation model TabICLv2, mean4 the mean of '
    'the four new methods within each resample.',
    'gain and loss are the expected numbers of cases among people who gain and who lose a place, and net is their difference. capture is the share '
    'of all cases who receive a place, and share the share of places moved. Columns ending in _per_1000 or _per1000 are per 1,000 places.',
    'same and opposite: moves that recur and moves that reverse on the other half.',
    'MEPS sheets: any is trained on any stay, other on stays other than for birth. birth are people with only stays to give birth, target people '
    'with another stay. year is the whole outcome year, after the time after the month of the third interview, late July to December.')
LIMITS = ('_lo', '_hi', '_low', '_high', '_min', '_max', '_p05', '_p95')


def frames():
    """The values of every sheet."""
    out = {}
    for q in SHEETS.itertuples():
        d = pd.read_csv(RESULTS / f'{q.table}.csv')
        out[q.sheet] = d = d.query(q.rows) if q.rows else d
        assert len(d) and any(c.endswith(LIMITS) or c in ('lo', 'hi', 'low', 'high') for c in d) == bool(q.limits), q.sheet      # limits are described where there are some
    assert len(out) == len(SHEETS) and max(map(len, out)) <= 31
    return out


def main():
    notes = SHEETS[['sheet', 'values', 'limits']].rename(columns=str.capitalize)
    sheets = {'README': pd.DataFrame({'Note': README}), 'Units and limits': notes, **frames()}
    OUT.parent.mkdir(exist_ok=True)
    with pd.ExcelWriter(OUT, engine='openpyxl') as w:
        for name, d in sheets.items():
            d.to_excel(w, sheet_name=name, index=False)
    print('Source_Data.xlsx:', len(sheets), 'sheets')


if __name__ == '__main__':
    main()
