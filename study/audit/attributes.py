"""Race and ethnicity of the NACC participants, who have them in the file of everyone eligible and not in the task files.

They describe the participants and the transfers of places between groups, and are never predictors.
"""
import numpy as np


def nacc_race(task, frame, everyone):
    """Race or ethnicity of the people of a NACC task, in the order of its file. The rows of `everyone` with a recorded outcome are the
    same people in the same order, which the ages and the outcomes confirm."""
    d = everyone[everyone.dx0.isin([0, 1])]
    if task == 'nacc_dem':
        y = d.dem60
    else:                                                # functional impairment: 6 points or more at 5 years, 5 or less at baseline
        y = d.faq60.ge(6).astype(float).where(d.faq60.between(0, 30) & d.faq0.between(0, 5))
    d, y = d[y.notna()], y.dropna()
    assert np.array_equal(d.age.to_numpy(float), frame.attr_age.to_numpy(float)) and np.array_equal(y.to_numpy(float), frame.y.to_numpy(float)), 'other rows'
    return d.race.set_axis(frame.index)
