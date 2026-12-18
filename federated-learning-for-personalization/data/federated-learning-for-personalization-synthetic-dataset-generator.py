#!/usr/bin/env python3
"""
Federated Learning for Personalization - synthetic dataset generator.

Simulates three independent institutions (federated clients) over 22 academic
terms and exports ONE modelling table:
    data/federated-learning-for-personalization-dataset.csv

One row = one student x course x term, snapshotted at the END OF WEEK 6 of a
16-week instruction term (the early-warning prediction point).

Design principles
-----------------
1. Latent traits (aptitude, conscientiousness, external load, mastery, effort)
   drive the simulation but are NEVER exported. Only quantities that a real
   SIS / attendance / LMS / gradebook system records are written.
2. Every exported feature is a count, a timestamp difference, or a formula over
   counts (e.g. attendance_pct = attended / held * 100) and the raw counts are
   exported alongside so the formula can be re-verified.
3. Outcomes are produced by the assessment scheme (internal 40 + end-semester
   60), attendance rules (75 % minimum, 65-75 % condonable) and pass rules
   (aggregate >= 40 and end-semester >= 35). They are NOT drawn directly from
   a latent score and are NOT copied into any pre-cutoff feature.
4. Behaviour after week 6 can change (illness/family shocks, "wake-up" effort
   after weak early quizzes), so the early snapshot cannot perfectly determine
   the outcome - exactly the uncertainty a real early-warning model faces.
5. Prior-history features (CGPA, backlogs, course pass rate) are computed from
   the simulated history strictly before the term starts.

Only the CSV is written; every validation result is printed to the terminal.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parent
DEFAULT_OUTPUT = DATA_DIR / "federated-learning-for-personalization-dataset.csv"

WEEKS = 16                 # instruction weeks per term
CUTOFF_WEEK = 6            # prediction snapshot = end of week 6
MIN_ATTENDANCE = 75.0      # % required to sit the end-semester exam
CONDONATION_FLOOR = 65.0   # 65-75 % may be condoned (medical) by the institution
PASS_AGGREGATE = 40.0      # final percentage needed to pass
PASS_END_SEM = 35.0        # minimum end-semester exam percentage

# --------------------------------------------------------------------------
# Curriculum (program -> semester -> 5 courses: name, credits, latent difficulty)
# Difficulty is latent: it is only ever visible through historical pass rates.
# --------------------------------------------------------------------------
CURRICULUM = {
    "B.Tech Computer Science": ("CS", [
        [("Engineering Mathematics I", 4, .45), ("Engineering Physics", 3, .15), ("Programming in C", 4, .25), ("Engineering Graphics", 3, .05), ("Communicative English", 3, -.45)],
        [("Engineering Mathematics II", 4, .50), ("Engineering Chemistry", 3, .10), ("Data Structures", 4, .35), ("Basic Electrical and Electronics Engineering", 3, .20), ("Environmental Science", 3, -.50)],
        [("Discrete Mathematics", 4, .45), ("Digital Logic Design", 3, .15), ("Object Oriented Programming", 4, .15), ("Computer Organization", 3, .20), ("Probability and Statistics", 4, .40)],
        [("Design and Analysis of Algorithms", 4, .45), ("Operating Systems", 4, .25), ("Database Management Systems", 4, .05), ("Theory of Computation", 3, .60), ("Microprocessors", 3, .20)],
        [("Computer Networks", 4, .20), ("Software Engineering", 3, -.25), ("Compiler Design", 4, .55), ("Web Technologies", 3, -.20), ("Artificial Intelligence", 3, .15)],
        [("Machine Learning", 4, .30), ("Cryptography and Network Security", 3, .35), ("Distributed Systems", 3, .25), ("Mobile Application Development", 3, -.20), ("Cloud Computing", 3, -.10)],
        [("Deep Learning", 3, .30), ("Big Data Analytics", 3, .05), ("Internet of Things", 3, -.10), ("Natural Language Processing", 3, .25), ("Professional Ethics", 3, -.60)],
        [("Project Management", 3, -.30), ("Human Computer Interaction", 3, -.25), ("Blockchain Technology", 3, .05), ("Cyber Forensics", 3, 0.0), ("Information Retrieval", 3, .05)],
    ]),
    "B.Sc Mathematics": ("MA", [
        [("Algebra", 4, .35), ("Differential Calculus", 4, .35), ("Programming in Python", 3, .05), ("General English I", 3, -.50), ("Environmental Studies", 2, -.55)],
        [("Analytical Geometry", 4, .30), ("Integral Calculus", 4, .40), ("Statistics I", 3, .15), ("General English II", 3, -.50), ("Value Education", 2, -.60)],
        [("Real Analysis I", 4, .65), ("Group Theory", 4, .55), ("Ordinary Differential Equations", 4, .35), ("Statistics II", 3, .25), ("Numerical Methods", 3, .15)],
        [("Real Analysis II", 4, .65), ("Ring Theory", 4, .55), ("Vector Calculus", 4, .35), ("Mechanics", 3, .30), ("Linear Programming", 3, .05)],
        [("Complex Analysis", 4, .55), ("Linear Algebra", 4, .35), ("Discrete Mathematics", 3, .20), ("Graph Theory", 3, .15), ("Number Theory", 3, .30)],
        [("Topology", 4, .65), ("Functional Analysis", 4, .60), ("Operations Research", 3, .05), ("Mathematical Modelling", 3, -.05), ("Fuzzy Mathematics", 3, 0.0)],
    ]),
    "MBA": ("MB", [
        [("Principles of Management", 3, -.40), ("Managerial Economics", 3, .10), ("Financial Accounting", 4, .35), ("Organizational Behaviour", 3, -.35), ("Business Statistics", 4, .40)],
        [("Financial Management", 4, .30), ("Marketing Management", 3, -.25), ("Human Resource Management", 3, -.35), ("Operations Management", 3, .10), ("Research Methodology", 3, -.05)],
        [("Strategic Management", 3, -.05), ("Business Analytics", 4, .30), ("Investment Analysis", 3, .25), ("Consumer Behaviour", 3, -.30), ("Supply Chain Management", 3, 0.0)],
        [("International Business", 3, -.15), ("Entrepreneurship Development", 3, -.35), ("Corporate Governance", 3, -.20), ("Digital Marketing", 3, -.30), ("Business Law", 3, .10)],
    ]),
}
SUBJECT_FAMILY_KEYWORDS = {
    "quantitative": ["Mathematics", "Calculus", "Algebra", "Statistics", "Analysis", "Theory", "Geometry", "Equations",
                     "Probability", "Numerical", "Topology", "Ring", "Group", "Mechanics", "Programming", "Accounting",
                     "Financial", "Investment", "Operations", "Economics"],
    "systems": ["Systems", "Networks", "Organization", "Microprocessors", "Compiler", "Digital", "Electrical", "Cloud",
                "Internet", "Security", "Cryptography", "Physics", "Chemistry", "Graphics"],
    "applied": ["Learning", "Intelligence", "Data", "Analytics", "Web", "Mobile", "Blockchain", "Retrieval",
                "Language", "Forensics", "Software", "Interaction", "Supply", "Marketing"],
}
PROGRAM_INTAKE = {"B.Tech Computer Science": 60, "B.Sc Mathematics": 40, "MBA": 50}

# Institution-level differences -> genuinely non-IID federated clients.
INSTITUTIONS = {
    "INST_A": dict(name="Synthetic Institute of Technology", intake_scale=1.00, entry_mean=82, entry_sd=7,
                   attendance_base=3.10, lms_logins=4.0, practice_rate=22.0, grading_shift=0.10,
                   program_mix={"B.Tech Computer Science": 1.4, "B.Sc Mathematics": 0.6, "MBA": 0.8}),
    "INST_B": dict(name="Synthetic State University", intake_scale=0.85, entry_mean=74, entry_sd=9,
                   attendance_base=2.80, lms_logins=2.4, practice_rate=12.0, grading_shift=0.00,
                   program_mix={"B.Tech Computer Science": 0.9, "B.Sc Mathematics": 1.3, "MBA": 1.0}),
    "INST_C": dict(name="Synthetic College of Arts and Science", intake_scale=0.70, entry_mean=68, entry_sd=10,
                   attendance_base=2.55, lms_logins=1.1, practice_rate=4.5, grading_shift=-0.08,
                   program_mix={"B.Tech Computer Science": 0.6, "B.Sc Mathematics": 1.1, "MBA": 1.4}),
}

FIRST_YEAR, LAST_YEAR = 2015, 2025   # academic years 2015-16 ... 2025-26
EXPORT_FROM_TERM = 12                # terms 0-11 are burn-in (history only)


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def grade_from_pct(pct: float) -> tuple[str, int]:
    """10-point grading scale used by most Indian universities."""
    for cut, g, gp in [(90, "O", 10), (80, "A+", 9), (70, "A", 8), (60, "B+", 7), (50, "B", 6), (45, "C", 5), (40, "P", 4)]:
        if pct >= cut:
            return g, gp
    return "RA", 0


def build_terms():
    terms = []
    for y in range(FIRST_YEAR, LAST_YEAR + 1):
        terms.append(dict(name=f"{y}-{str(y + 1)[2:]} Odd", parity=1, start=date(y, 7, 15)))
        terms.append(dict(name=f"{y}-{str(y + 1)[2:]} Even", parity=0, start=date(y + 1, 1, 6)))
    return terms


def build_courses():
    courses = {}
    for program, (prefix, sems) in CURRICULUM.items():
        for s_idx, sem in enumerate(sems, start=1):
            for c_idx, (name, credits, diff) in enumerate(sem, start=1):
                code = f"{prefix}{s_idx}{c_idx:02d}"
                family = "general"
                for fam, kws in SUBJECT_FAMILY_KEYWORDS.items():
                    if any(k in name for k in kws):
                        family = fam
                        break
                courses[code] = dict(code=code, name=name, credits=credits, difficulty=diff, program=program,
                                     semester=s_idx, level=100 * ((s_idx + 1) // 2), family=family)
    return courses


@dataclass
class Student:
    sid: str
    program: str
    intake_term: int
    aptitude: float
    conscientiousness: float
    external_load: float          # part-time work / long commute / caregiving (latent)
    fee_strain: float             # financial pressure (latent)
    entry_pct: float              # 12th / qualifying-exam % - recorded at admission
    affinity: dict
    effort_prev: float = 0.0
    active: bool = True
    history: list = field(default_factory=list)   # (term_idx, code, credits, grade_point, passed)
    backlogs: dict = field(default_factory=dict)  # code -> term failed


def simulate_institution(inst_id: str, cfg: dict, terms, courses, rng: np.random.Generator) -> list[dict]:
    students: list[Student] = []
    rows: list[dict] = []
    course_stats: dict[str, list[int]] = {}        # code -> [passes, attempts] from completed terms
    inst_stats = [0, 0]
    offering_effect: dict = {}
    n_sem = {p: len(v[1]) for p, v in CURRICULUM.items()}
    serial = 0

    for t_idx, term in enumerate(terms):
        # ---------------- admissions (July intake) ----------------
        if term["parity"] == 1:
            for program, base in PROGRAM_INTAKE.items():
                n = int(round(base * cfg["intake_scale"] * cfg["program_mix"][program] * rng.uniform(0.9, 1.1)))
                for _ in range(n):
                    serial += 1
                    apt = rng.normal()
                    consc = 0.25 * apt + np.sqrt(1 - 0.25 ** 2) * rng.normal()
                    ext = float(rng.random() < 0.18) * rng.uniform(0.5, 1.5)
                    fee = 0.45 * ext + rng.normal(0, 0.8)
                    entry = float(np.clip(cfg["entry_mean"] + cfg["entry_sd"] * (0.75 * apt + 0.66 * rng.normal()), 45, 99.5))
                    students.append(Student(
                        sid=f"{inst_id}-S{serial:05d}", program=program, intake_term=t_idx,
                        aptitude=apt, conscientiousness=consc, external_load=ext, fee_strain=fee,
                        entry_pct=round(entry, 1),
                        affinity={f: rng.normal(0, 0.35) for f in ["quantitative", "systems", "applied", "general"]},
                        effort_prev=0.6 * consc))

        # ---------------- registrations ----------------
        regs = []   # (student, course_code, is_repeat, semester_number)
        for st in students:
            if not st.active:
                continue
            sem = t_idx - st.intake_term + 1
            if sem > n_sem[st.program]:
                if not st.backlogs or sem > n_sem[st.program] + 4:
                    st.active = False      # graduated (or left with arrears after 2 extra years)
                    continue
            if sem <= n_sem[st.program]:
                prefix = CURRICULUM[st.program][0]
                for c_idx in range(1, 6):
                    regs.append((st, f"{prefix}{sem}{c_idx:02d}", 0, sem))
            # arrear (backlog) re-registration: same-parity courses only, max 2 per term
            same_parity = [c for c, ft in sorted(st.backlogs.items(), key=lambda kv: kv[1])
                           if courses[c]["semester"] % 2 == term["parity"] % 2 and ft < t_idx]
            for c in same_parity[:2]:
                regs.append((st, c, 1, min(sem, n_sem[st.program] + 4)))
        if not regs:
            continue

        # per-student term-level state (computed once per student)
        term_state = {}
        for st, _, _, sem in regs:
            if st.sid in term_state:
                continue
            effort = 0.55 * st.effort_prev + 0.45 * (0.8 * st.conscientiousness) - 0.45 * st.external_load + rng.normal(0, 0.40)
            hist = st.history
            if hist:
                credits = np.array([h[2] for h in hist], float)
                gps = np.array([h[3] for h in hist], float)
                cgpa = float((credits * gps).sum() / credits.sum())
                last_t = max(h[0] for h in hist)
                lt = [h for h in hist if h[0] == last_t]
                sgpa = float(sum(h[2] * h[3] for h in lt) / sum(h[2] for h in lt))
                earned = float(sum(h[2] for h in hist if h[4]))
                fails = int(sum(1 for h in hist if not h[4]))
            else:
                cgpa = sgpa = np.nan
                earned, fails = 0.0, 0
            term_state[st.sid] = dict(
                effort=effort, cgpa=cgpa, sgpa=sgpa, earned=earned, fails=fails,
                backlogs=len(st.backlogs),
                fee_overdue=int(rng.random() < sigmoid(-2.4 + 1.3 * st.fee_strain)),
            )
        credits_registered = {}
        for st, code, _, _ in regs:
            credits_registered[st.sid] = credits_registered.get(st.sid, 0) + courses[code]["credits"]

        term_start = term["start"]
        snapshot = term_start + timedelta(days=7 * CUTOFF_WEEK - 1)
        term_results = {}   # sid -> list of (code, credits, gp, passed)
        new_course_counts: dict[str, list[int]] = {}

        for st, code, is_repeat, sem in regs:
            c = courses[code]
            ts = term_state[st.sid]
            e = ts["effort"]
            key = (code, t_idx)
            if key not in offering_effect:   # instructor / question-paper effect of this offering
                offering_effect[key] = (rng.normal(0, 0.22), rng.normal(0, 0.20))
            u_teach, u_paper = offering_effect[key]
            ext = st.external_load

            mastery = (0.85 * st.aptitude + st.affinity[c["family"]] + 0.35 * e - c["difficulty"]
                       + u_teach + cfg["grading_shift"] + 0.25 * is_repeat + rng.normal(0, 0.35))

            # ---------- weeks 1..16 attendance (lectures/week = credits, some cancelled) ----------
            att_logit = cfg["attendance_base"] + 1.25 * e + 0.25 * st.aptitude - 0.75 * ext + rng.normal(0, 0.30)
            held = np.full(WEEKS, c["credits"]) - (rng.random(WEEKS) < 0.08).astype(int)
            weekly_noise = rng.normal(0, 0.45, WEEKS)

            # post-cutoff behaviour change
            shock = rng.random() < (0.06 + 0.05 * (ext > 0))
            effort_late = e + rng.normal(0, 0.40) - (rng.uniform(0.8, 1.6) if shock else 0.0)

            p_early = sigmoid(att_logit + weekly_noise[:CUTOFF_WEEK])
            attended_early = rng.binomial(held[:CUTOFF_WEEK], p_early)

            # ---------- quizzes (weeks 3 & 5), 10 one-mark items, IRT-style ----------
            p_item = sigmoid(0.85 * mastery + 0.75)
            quiz = []
            quiz_missed = 0
            for wk in (2, 4):
                if rng.random() < p_early[wk]:
                    quiz.append(10.0 * rng.binomial(10, p_item))
                else:
                    quiz.append(0.0)
                    quiz_missed += 1
            # "wake-up" effect: weak early quiz results push some students to work harder
            if np.mean(quiz) < 50 and rng.random() < 0.30:
                effort_late += rng.uniform(0.3, 0.8)
            mastery_late = mastery + 0.30 * (effort_late - e) + rng.normal(0, 0.30)

            # ---------- assignment 1 (due end of week 4), 20-point rubric ----------
            a1_sub = rng.random() < sigmoid(1.9 + 1.5 * e - 0.5 * ext)
            a1_late = bool(a1_sub and rng.random() < sigmoid(-1.5 - 1.0 * e + 0.6 * ext))
            if a1_sub:
                pts = rng.binomial(20, sigmoid(0.6 * mastery + 0.5 * e + 1.1))
                a1_pct = 5.0 * pts * (0.9 if a1_late else 1.0)      # 10 % late penalty
            else:
                a1_pct = 0.0

            # ---------- LMS usage, weeks 1..6 ----------
            lam = cfg["lms_logins"] * np.exp(0.45 * e + rng.normal(0, 0.30))
            logins_w = rng.poisson(lam, CUTOFF_WEEK)
            days_w = np.minimum(logins_w, rng.binomial(7, 1 - (6 / 7) ** logins_w))
            minutes = float(sum(min(rng.lognormal(np.log(14), 0.6, n).sum(), 600) for n in logins_w if n > 0))
            active_weeks = np.nonzero(logins_w)[0]
            if len(active_weeks):
                last_day = 7 * active_weeks[-1] + int(rng.integers(0, 7))
                days_since_login = float(7 * CUTOFF_WEEK - 1 - last_day)
            else:
                days_since_login = float(7 * CUTOFF_WEEK)       # never logged in during term

            # ---------- auto-graded practice question bank (units 1 & 2) ----------
            attempts = rng.poisson(cfg["practice_rate"] * np.exp(0.55 * e))
            u1 = rng.binomial(attempts, 0.55)
            u2 = attempts - u1
            m1, m2 = mastery + rng.normal(0, 0.35), mastery + rng.normal(0, 0.35)
            c1, c2 = rng.binomial(u1, sigmoid(0.9 * m1 + 0.5)), rng.binomial(u2, sigmoid(0.9 * m2 + 0.5))
            correct = int(c1 + c2)
            acc1 = (c1 + 1) / (u1 + 2) * 100 if u1 else np.nan
            acc2 = (c2 + 1) / (u2 + 2) * 100 if u2 else np.nan
            if np.isnan(acc1) and np.isnan(acc2):
                weakest_unit, weakest_acc = "Unknown", np.nan
            elif np.isnan(acc2) or (not np.isnan(acc1) and acc1 <= acc2):
                weakest_unit, weakest_acc = "Unit 1", acc1
            else:
                weakest_unit, weakest_acc = "Unit 2", acc2

            # ================= after the snapshot (labels only) =================
            p_late = sigmoid(att_logit + 1.25 * (effort_late - e) + weekly_noise[CUTOFF_WEEK:])
            attended_late = rng.binomial(held[CUTOFF_WEEK:], p_late)
            final_att = 100.0 * (attended_early.sum() + attended_late.sum()) / held.sum()
            p_item_late = sigmoid(0.85 * mastery_late + 0.75)
            midterm_pct = 2.0 * rng.binomial(50, sigmoid(0.8 * mastery_late + 0.45))
            q_late = [10.0 * rng.binomial(10, p_item_late) if rng.random() < p_late[k] else 0.0 for k in (3, 6)]
            a2_sub = rng.random() < sigmoid(1.9 + 1.5 * effort_late - 0.5 * ext)
            a2_pct = 5.0 * rng.binomial(20, sigmoid(0.6 * mastery_late + 0.5 * effort_late + 1.1)) if a2_sub else 0.0
            internal = 10 * np.mean(quiz + q_late) / 100 + 10 * np.mean([a1_pct, a2_pct]) / 100 + 20 * midterm_pct / 100

            status = None
            p_withdraw = sigmoid(-5.2 + 0.05 * (50 - midterm_pct) - 0.6 * effort_late + 0.7 * ext)
            if not is_repeat and rng.random() < p_withdraw:
                status = "Withdrawn"
            elif final_att < MIN_ATTENDANCE and not (final_att >= CONDONATION_FLOOR and rng.random() < 0.5):
                status = "Detained"            # barred from the end-semester exam
            elif rng.random() < 0.008 + 0.01 * ext:
                status = "Absent"              # absent for the end-semester exam
            if status is None:
                end_sem = float(rng.binomial(100, sigmoid(0.75 * mastery_late + 0.55 + u_paper)))
                final_pct = internal + 0.6 * end_sem
                grace = 0.0
                if 38.0 <= final_pct < PASS_AGGREGATE and end_sem >= PASS_END_SEM and rng.random() < 0.6:
                    grace = PASS_AGGREGATE - final_pct    # moderation / grace marks
                final_pct += grace
                passed = final_pct >= PASS_AGGREGATE and end_sem >= PASS_END_SEM
                status = "Passed" if passed else "Failed"
            else:
                end_sem, final_pct, grace, passed = np.nan, np.nan, 0.0, False
            grade, gp = grade_from_pct(final_pct) if passed else (("W" if status == "Withdrawn" else "RA"), 0)

            # prior course pass rate, Bayesian-smoothed towards institution rate (earlier terms only)
            inst_rate = inst_stats[0] / inst_stats[1] if inst_stats[1] else 0.8
            cp, cn = course_stats.get(code, [0, 0])
            course_prior_pass = (cp + 10 * inst_rate) / (cn + 10)

            if t_idx >= EXPORT_FROM_TERM:
                rows.append({
                    "record_id": f"{inst_id}-{t_idx:02d}-{st.sid[-6:]}-{code}",
                    "institution_id": inst_id,
                    "institution_name": cfg["name"],
                    "student_id": st.sid,
                    "program": st.program,
                    "term": term["name"],
                    "term_index": t_idx,
                    "term_start_date": term_start.isoformat(),
                    "snapshot_date": snapshot.isoformat(),
                    "course_code": code,
                    "course_name": c["name"],
                    "course_credits": c["credits"],
                    "course_level": c["level"],
                    # --- SIS / registrar (known at registration) ---
                    "semester_number": sem,
                    "entry_qualification_pct": st.entry_pct,
                    "is_first_semester": int(sem == 1 and not st.history),
                    "prior_cgpa": round(ts["cgpa"], 3) if not np.isnan(ts["cgpa"]) else np.nan,
                    "prev_term_sgpa": round(ts["sgpa"], 3) if not np.isnan(ts["sgpa"]) else np.nan,
                    "prior_credits_earned": ts["earned"],
                    "prior_failed_courses": ts["fails"],
                    "backlogs_pending": ts["backlogs"],
                    "is_repeat_attempt": is_repeat,
                    "credits_registered_term": credits_registered[st.sid],
                    "fee_overdue_flag": ts["fee_overdue"],
                    "course_prior_pass_rate": round(course_prior_pass, 4),
                    # --- attendance system (weeks 1-6) ---
                    "classes_held_to_date": int(held[:CUTOFF_WEEK].sum()),
                    "classes_attended_to_date": int(attended_early.sum()),
                    "classes_held_last_2_weeks": int(held[CUTOFF_WEEK - 2:CUTOFF_WEEK].sum()),
                    "classes_attended_last_2_weeks": int(attended_early[-2:].sum()),
                    # --- gradebook (weeks 1-6) ---
                    "quiz1_pct": quiz[0],
                    "quiz2_pct": quiz[1],
                    "quizzes_missed_to_date": quiz_missed,
                    "assignment1_submitted": int(a1_sub),
                    "assignment1_late": int(a1_late),
                    "assignment1_pct": round(a1_pct, 1),
                    # --- LMS logs (weeks 1-6) ---
                    "lms_logins_to_date": int(logins_w.sum()),
                    "lms_active_days_to_date": int(days_w.sum()),
                    "lms_active_minutes_to_date": round(minutes, 1),
                    "days_since_last_lms_login": days_since_login,
                    "practice_attempts_to_date": int(attempts),
                    "practice_correct_to_date": correct,
                    "weakest_unit": weakest_unit,
                    "weakest_unit_accuracy_pct": round(weakest_acc, 1) if not np.isnan(weakest_acc) else np.nan,
                    # --- OUTCOME / LABEL columns (observed after week 6; never features) ---
                    "final_attendance_pct": round(final_att, 2),
                    "midterm_pct": midterm_pct,
                    "internal_marks_40": round(internal, 2),
                    "end_sem_exam_pct": end_sem,
                    "grace_marks": round(grace, 2),
                    "final_percentage": round(final_pct, 2) if not np.isnan(final_pct) else np.nan,
                    "grade": grade,
                    "grade_point": gp,
                    "outcome_status": status,
                    "passed_course": int(passed),
                })

            term_results.setdefault(st.sid, []).append((code, c["credits"], gp, passed))
            nc = new_course_counts.setdefault(code, [0, 0])
            nc[0] += int(passed)
            nc[1] += 1

        # ---------------- end of term: update history, backlogs, dropout ----------------
        by_sid = {st.sid: st for st, _, _, _ in regs}
        for sid, res in term_results.items():
            st = by_sid[sid]
            for code, cr, gp, passed in res:
                st.history.append((t_idx, code, cr, gp, passed))
                if passed:
                    st.backlogs.pop(code, None)
                else:
                    st.backlogs.setdefault(code, t_idx)
            st.effort_prev = term_state[sid]["effort"]
            sgpa = sum(r[1] * r[2] for r in res) / sum(r[1] for r in res)
            p_drop = 0.006 + (0.25 if (sgpa < 5 and len(st.backlogs) >= 4) else 0.0) + (1.0 if len(st.backlogs) >= 12 else 0.0)
            if rng.random() < p_drop:
                st.active = False
        for code, (p, n) in new_course_counts.items():
            cs = course_stats.setdefault(code, [0, 0])
            cs[0] += p
            cs[1] += n
            inst_stats[0] += p
            inst_stats[1] += n
    return rows


# --------------------------------------------------------------------------
# Validation - printed only
# --------------------------------------------------------------------------
def validate(df: pd.DataFrame) -> None:
    print("\n================ DATASET VALIDATION ================")
    checks = {}
    checks["unique record_id"] = df["record_id"].is_unique
    checks["attended <= held (to date)"] = (df.classes_attended_to_date <= df.classes_held_to_date).all()
    checks["attended <= held (last 2 weeks)"] = (df.classes_attended_last_2_weeks <= df.classes_held_last_2_weeks).all()
    checks["practice correct <= attempts"] = (df.practice_correct_to_date <= df.practice_attempts_to_date).all()
    checks["LMS active days <= min(logins, 42)"] = ((df.lms_active_days_to_date <= df.lms_logins_to_date)
                                                   & (df.lms_active_days_to_date <= 7 * CUTOFF_WEEK)).all()
    checks["days_since_last_login in [0, 42]"] = df.days_since_last_lms_login.between(0, 7 * CUTOFF_WEEK).all()
    checks["percentages in [0, 100]"] = all(df[c].dropna().between(0, 100).all() for c in
                                            ["quiz1_pct", "quiz2_pct", "assignment1_pct", "entry_qualification_pct",
                                             "final_attendance_pct", "midterm_pct", "end_sem_exam_pct"])
    checks["late => submitted"] = (df.assignment1_late <= df.assignment1_submitted).all()
    checks["snapshot = term_start + 41 days"] = (
        (pd.to_datetime(df.snapshot_date) - pd.to_datetime(df.term_start_date)).dt.days == 7 * CUTOFF_WEEK - 1).all()
    exam = df[df.outcome_status.isin(["Passed", "Failed"])]
    recomputed = exam.internal_marks_40 + 0.6 * exam.end_sem_exam_pct + exam.grace_marks
    checks["final_pct = internal + 0.6*end_sem + grace"] = np.allclose(recomputed, exam.final_percentage, atol=0.02)
    rule = (exam.final_percentage >= PASS_AGGREGATE) & (exam.end_sem_exam_pct >= PASS_END_SEM)
    checks["pass rule (agg>=40 & end-sem>=35)"] = (rule.astype(int) == exam.passed_course).all()
    det = df[df.outcome_status == "Detained"]
    checks["detained => final attendance < 75"] = (det.final_attendance_pct < MIN_ATTENDANCE).all()
    checks["first semester => no prior CGPA"] = df.loc[df.is_first_semester == 1, "prior_cgpa"].isna().all()
    checks["CGPA within [0, 10]"] = df.prior_cgpa.dropna().between(0, 10).all()
    for name, ok in checks.items():
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}")

    print("\nRows per institution / pass rate / outcome mix:")
    summary = df.groupby("institution_id").agg(rows=("record_id", "size"), students=("student_id", "nunique"),
                                               pass_rate=("passed_course", "mean"))
    print(summary.round(3).to_string())
    print(pd.crosstab(df.institution_id, df.outcome_status, normalize="index").round(3).to_string())

    print("\nEarly-signal vs outcome sanity (pass rate by week-6 attendance band):")
    att = 100 * df.classes_attended_to_date / df.classes_held_to_date
    band = pd.cut(att, [0, 60, 75, 85, 101], right=False, labels=["<60", "60-75", "75-85", ">=85"])
    print(df.groupby(band, observed=True).passed_course.agg(["mean", "size"]).round(3).to_string())
    print("\nOverall pass rate: %.3f | rows: %d | students: %d | terms: %d"
          % (df.passed_course.mean(), len(df), df.student_id.nunique(), df.term.nunique()))
    if not all(checks.values()):
        raise SystemExit("Validation failed.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", default=str(DEFAULT_OUTPUT))
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    terms, courses = build_terms(), build_courses()
    all_rows = []
    for i, (inst_id, cfg) in enumerate(INSTITUTIONS.items()):
        rng = np.random.default_rng(args.seed + 1009 * (i + 1))   # independent stream per institution
        rows = simulate_institution(inst_id, cfg, terms, courses, rng)
        print(f"{inst_id}: simulated {len(rows):,} exported rows")
        all_rows.extend(rows)
    df = pd.DataFrame(all_rows).sort_values(["term_index", "institution_id", "student_id", "course_code"])
    validate(df)
    df.to_csv(args.output, index=False)
    print(f"\nSaved dataset -> {args.output}")


if __name__ == "__main__":
    main()
