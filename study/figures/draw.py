"""The figures that are made of panels, one per topic.

    python -m study.figures.draw [name ...]

Written to output/figures/. The figures of the paper combine these panels.
"""
import sys

from study.figures import drawings, panels
from study.figures.canvas import RULE, Canvas


def exchange_audit():
    """The exchange of places when a model is replaced, both models developed twice, two outcomes behind the same pairs of lists, and the seven counts."""
    c = Canvas(150)
    with c.at(0, 0):
        drawings.exchange(c, 'A')
    c.line(95.0, 1, 95.0, 81, RULE, 0.6)
    with c.at(98, 0):
        drawings.twice(c, 'B')
    c.line(0, 83.7, 180, 83.7, RULE, 0.6)
    with c.at(0, 85.8):
        drawings.eight(c, 'C')
    c.line(105.0, 86.8, 105.0, 149, RULE, 0.6)
    with c.at(108.4, 85.8):
        panels.ledger(c, 'D', w=71.6, step=4.3)
    return c


def five_models():
    """Logistic regression and the four new models."""
    c = Canvas(44)
    drawings.models(c, None)
    return c


def places_and_cases():
    """Places moved and net cases of the 40 replacements."""
    c = Canvas(68)
    with c.at(0, 0):
        panels.thousand(c, 'A')
    c.line(81.0, 1, 81.0, 66, RULE, 0.6)
    with c.at(84, 0):
        panels.scatter(c, 'B')
    return c


def forty_replacements():
    """Places moved, cases gained and lost, and net cases with intervals, one row per task and new model."""
    c = Canvas(176.5)
    panels.forest(c)
    return c


def tasks_by_model():
    """The same results and the recurrence as a heat map."""
    c = Canvas(76)
    panels.heat(c, None)
    return c


def recurrence():
    """Moves that recur or reverse, with the same and with less similar development samples."""
    c = Canvas(78)
    with c.at(0, 0):
        panels.recurrence(c, 'A', w=84)
    c.line(87.5, 1, 87.5, 77, RULE, 0.6)
    with c.at(91, 0):
        panels.harder(c, 'B', w=89)
    return c


def second_sample():
    """Another method against another development sample, and which moves the final models make again."""
    c = Canvas(72, width=112)
    panels.repeats(c, None, w=112)
    return c


def recurring_cases():
    """Cases gained and lost by the recurring moves in two tasks, and what pairs of lists leave open."""
    c = Canvas(77)
    with c.at(0, 0):
        panels.exchanges(c, 'A', w=71.5)
    c.line(74.4, 1, 74.4, 76, RULE, 0.6)
    with c.at(78, 0):
        panels.limits(c, 'B', w=99.5)
    return c


def unrecorded_outcomes():
    """All patients eligible in the memory clinics, with and without a recorded outcome."""
    c = Canvas(107)
    with c.at(0, 0):
        panels.eligible(c, 'A')
    c.line(0, 38.0, 180, 38.0, RULE, 0.6)
    with c.at(0, 40.4):
        panels.rules(c, 'B', w=86)
    c.line(89.0, 41, 89.0, 106, RULE, 0.6)
    with c.at(92, 40.4):
        panels.unknown(c, 'C', w=88)
    return c


def hospital_stays():
    """Recurring changes with models trained on the whole year or on the months counted, a new training outcome against a new method, and places gained and lost."""
    c = Canvas(149.4)
    with c.at(0, 0):
        panels.reasons(c, 'A')
    c.line(90.0, 1, 90.0, 96.4, RULE, 0.6)
    with c.at(93, 0):
        panels.changes(c, 'B')
    c.line(0, 99.2, 180, 99.2, RULE, 0.6)
    with c.at(0, 101.2):
        panels.who(c, 'C')
    return c


FIGURES = (exchange_audit, five_models, places_and_cases, forty_replacements, tasks_by_model, recurrence, second_sample, recurring_cases, unrecorded_outcomes, hospital_stays)

if __name__ == '__main__':
    for f in FIGURES:
        if not sys.argv[1:] or f.__name__ in sys.argv[1:]:
            f().save(f.__name__)
