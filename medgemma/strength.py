"""
Strength: a score from 0 to 100 for how close a stay is to its patient's diagnosis.
    dx stay                        100
    pre stay                       100 * 0.5 ** (days before dx / 365), so it halves every year (capped at 99)
    more than 5 years before dx    0, treated as unrelated to heart disease
Every patient uses the same curve, in real days. Used by the funnel training (step 4) and by 5_embed.py.
"""
import duckdb

db_path = "C:/mimic/my_db/db.duckdb"
half_life_days = 365
zero_after_days = 5 * 365


def strength(days):
    if days > zero_after_days:
        return 0
    return round(100 * 0.5 ** (days / half_life_days))


def add_strength(patients):
    """adds "days" (days before the dx stay) and "strength" to every pre and dx stay"""
    con = duckdb.connect(db_path, read_only=True)
    admit_of = dict(con.execute("SELECT hadm_id, admittime FROM admissions").fetchall())
    con.close()

    for patient in patients:
        dx_time = None
        for stay in patient:
            if stay["phase"] == "dx":
                dx_time = admit_of[stay["hadm_id"]]
        for stay in patient:
            if stay["phase"] in ["pre", "dx"]:
                stay["days"] = (dx_time - admit_of[stay["hadm_id"]]).total_seconds() / 86400
                stay["strength"] = strength(stay["days"])
                if stay["phase"] == "pre":
                    stay["strength"] = min(stay["strength"], 99) # only dx stays are 100

