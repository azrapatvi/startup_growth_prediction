"""
Startup Rubric Score - simple app
Uses the same rubric logic as 006_rubric_scoring.ipynb (points -> weights -> score).

Run:
    pip install streamlit pandas numpy
    streamlit run rubric_app.py
"""
from datetime import date

import numpy as np
import pandas as pd
import streamlit as st


# =====================================================================
# Rubric point functions (copied from 006_rubric_scoring.ipynb)
# =====================================================================
def isnull(x):
    return x is None or (isinstance(x, float) and np.isnan(x)) or (isinstance(x, str) and x.strip() == "")


def pts_revenue(x):                      # annual revenue in rupees
    if x <= 0: return 0
    if x < 1_00_000: return 2
    if x < 5_00_000: return 4
    if x < 10_00_000: return 6
    if x <= 25_00_000: return 8
    return 10


def pts_growth(g):                       # percent per month
    if g <= 0: return 0
    if g <= 5: return 3
    if g <= 10: return 5
    if g <= 20: return 8
    return 10


def pts_paying(n):
    if n <= 0: return 0
    if n < 10: return 3
    if n < 50: return 7
    if n < 200: return 9
    return 10


def pts_repeat(p):                       # percent
    if p < 10: return 2
    if p < 25: return 4
    if p < 41: return 6
    if p < 61: return 8
    return 10


def pts_margin(p):                       # percent
    if p < 0: return 0
    if p < 20: return 3
    if p < 40: return 5
    if p < 60: return 7
    if p < 80: return 8
    return 10


def pts_runway(m):                       # months
    if m < 3: return 1
    if m < 6: return 3
    if m < 9: return 6
    if m < 12: return 8
    return 10


def pts_funding(x):                      # rupees
    if x <= 0: return 2
    if x < 5_00_000: return 4
    if x <= 25_00_000: return 5
    if x <= 1_00_00_000: return 7
    return 10


def pts_founder(years, startup_exp):
    if years <= 0: a = 0
    elif years <= 3: a = 3
    elif years <= 7: a = 5
    else: a = 6
    b = {"none": 0, "worked at a startup": 2, "built a startup before": 4}.get(str(startup_exp).strip().lower(), 0)
    return min(a + b, 10)


def pts_hours(h):
    if h < 10: return 1
    if h < 25: return 3
    if h < 40: return 6
    if h < 50: return 9
    return 10


def pts_team(n):
    if n <= 1: return 3
    if n <= 3: return 5
    if n <= 6: return 7
    return 9


def pts_business_model(bm, rm, paying):
    has_bm, has_rm = not isnull(bm), not isnull(rm)
    if not has_bm and not has_rm: return 0
    if has_bm != has_rm: return 4                  # only one field filled
    return 10 if paying >= 10 else 8               # both filled = clear model; proven with 10+ paying customers


def pts_stage(s):
    return {"idea": 1, "mvp": 4, "pre-revenue": 5, "revenue": 7, "growth": 9, "scale": 10}[str(s).strip().lower()]


def pts_rev_per_month_of_age(x):         # rupees
    if x <= 0: return 0
    if x < 20_000: return 3
    if x < 50_000: return 6
    if x <= 1_50_000: return 8
    return 10


def pts_registration_gst(reg_type, gst):
    r = str(reg_type).strip().lower()
    if r in ("not registered", "none", ""): a = 0
    elif "progress" in r: a = 3
    else: a = 6                                    # Private Limited, LLP, Partnership, Proprietorship ...
    return a + (4 if not isnull(gst) else 0)       # empty GST number = no GST = +0 points


# =====================================================================
# Weights (total 100) - same as notebook
# =====================================================================
WEIGHTS = {"annual_revenue": 12, "growth": 14, "paying_customers": 10, "repeat_customer_pct": 8,
           "gross_margin_pct": 8, "runway": 8, "funding_raised": 4, "founder_experience": 7,
           "hours_per_week": 5, "team_size": 4, "business_model": 8, "stage": 5,
           "rev_per_month": 3, "registration_gst": 4}

LABELS = {"annual_revenue": "Annual revenue", "growth": "Monthly growth (3-month avg)",
          "paying_customers": "Paying customers", "repeat_customer_pct": "Repeat customers",
          "gross_margin_pct": "Gross margin", "runway": "Cash runway",
          "funding_raised": "Funding raised", "founder_experience": "Founder experience",
          "hours_per_week": "Hours per week", "team_size": "Team size",
          "business_model": "Business & revenue model", "stage": "Stage",
          "rev_per_month": "Revenue per month of age", "registration_gst": "Registration & GST"}

STAGES = ["Idea", "MVP", "Pre-revenue", "Revenue", "Growth", "Scale"]
STARTUP_EXP = ["none", "worked at a startup", "built a startup before"]
REG_TYPES = ["Not registered", "Registration in progress", "Private Limited", "LLP",
             "Partnership", "Proprietorship"]


# =====================================================================
# Derived values + scoring (same rules as notebook cells 48-54)
# =====================================================================
def compute_derived(inp, today):
    mr, mr3 = inp["monthly_revenue"], inp["monthly_revenue_3_months_ago"]
    growth = ((mr / mr3) ** (1 / 3) - 1) * 100 if (mr > 0 and mr3 > 0) else None
    runway = inp["cash_in_bank"] / inp["monthly_burn"] if inp["monthly_burn"] > 0 else None
    if inp.get("months_old") is not None:
        months_old = max(inp["months_old"], 1)
    else:
        months_old = max((today - inp["founded_date"]).days / 30.44, 1)
    rev_per_month = inp["annual_revenue"] / months_old
    return {"growth": growth, "runway": runway, "months_old": months_old, "rev_per_month": rev_per_month}


def score_startup(inp, today=None):
    today = today or date.today()
    d = compute_derived(inp, today)
    mr, mr3 = inp["monthly_revenue"], inp["monthly_revenue_3_months_ago"]

    # growth: revenue now but none 3 months ago -> 5 points; no revenue -> not applicable
    if d["growth"] is not None:
        growth_pts = pts_growth(d["growth"])
    elif mr > 0 and mr3 <= 0:
        growth_pts = 5
    else:
        growth_pts = None

    points = {
        "annual_revenue":      pts_revenue(inp["annual_revenue"]),
        "growth":              growth_pts,
        "paying_customers":    pts_paying(inp["paying_customers"]),
        "repeat_customer_pct": None if inp["repeat_customer_pct"] is None else pts_repeat(inp["repeat_customer_pct"]),
        "gross_margin_pct":    None if inp["gross_margin_pct"] is None else pts_margin(inp["gross_margin_pct"]),
        "runway":              pts_runway(d["runway"]) if d["runway"] is not None else 10,  # no burn -> 10
        "funding_raised":      pts_funding(inp["funding_raised"]),
        "founder_experience":  pts_founder(inp["years_experience_in_sector"], inp["startup_experience"]),
        "hours_per_week":      pts_hours(inp["hours_per_week"]),
        "team_size":           pts_team(inp["team_size"]),
        "business_model":      pts_business_model(inp["business_model"], inp["revenue_model"], inp["paying_customers"]),
        "stage":               pts_stage(inp["stage"]),
        "rev_per_month":       pts_rev_per_month_of_age(d["rev_per_month"]),
        "registration_gst":    pts_registration_gst(inp["registration_type"], inp["gst_number"]),
    }

    marks = {k: (None if p is None else p / 10 * WEIGHTS[k]) for k, p in points.items()}
    applicable = sum(WEIGHTS[k] for k, p in points.items() if p is not None)
    earned = sum(m for m in marks.values() if m is not None)
    score = round(earned / applicable * 100, 1)

    # confidence (notebook cell 54)
    items_with_data = sum(p is not None for p in points.values())
    items_applicable = 14 - (3 if mr <= 0 else 0)
    share = items_with_data / items_applicable
    confidence = "High" if share >= 0.9 else "Medium" if share >= 0.7 else "Low"

    return {"points": points, "marks": marks, "score": score, "earned": earned,
            "applicable": applicable, "confidence": confidence, "derived": d}


# =====================================================================
# UI helpers
# =====================================================================
def inr(x):
    """Format a number in Indian style: 12,34,567"""
    x = int(round(x))
    neg, s = x < 0, str(abs(x))
    if len(s) > 3:
        head, tail = s[:-3], s[-3:]
        head = ",".join([head[max(i - 2, 0):i] for i in range(len(head), 0, -2)][::-1])
        s = head + "," + tail
    return ("-₹" if neg else "₹") + s


def score_band(score):
    if score >= 75: return "#1a7f4b"
    if score >= 50: return "#b7791f"
    return "#c53030"


# =====================================================================
# App
# =====================================================================
def main():
    st.set_page_config(page_title="Startup Rubric Score", page_icon="📊", layout="wide")
    st.title("📊 Startup Rubric Score")
    st.caption("Fill in the startup's details. Growth, runway, age and revenue-per-month are worked out for you.")

    left, right = st.columns([3, 2], gap="large")

    with left:
        # ---------- Revenue & traction ----------
        st.subheader("Revenue & traction")
        c1, c2 = st.columns(2)
        monthly_revenue = c1.number_input("Monthly revenue now (₹)", min_value=0, value=75_000, step=1_000)
        monthly_revenue_3m = c2.number_input("Monthly revenue 3 months ago (₹)", min_value=0, value=49_000, step=1_000)

        manual_annual = st.checkbox("Enter annual revenue myself (otherwise monthly × 12)")
        if manual_annual:
            annual_revenue = st.number_input("Annual revenue (₹)", min_value=0, value=monthly_revenue * 12, step=10_000)
        else:
            annual_revenue = monthly_revenue * 12
            st.text_input("Annual revenue (₹) — auto", value=inr(annual_revenue), disabled=True)

        c1, c2, c3 = st.columns(3)
        paying_customers = c1.number_input("Paying customers", min_value=0, value=30, step=1)
        no_revenue = monthly_revenue <= 0
        has_repeat = c2.checkbox("Have repeat % data", value=not no_revenue, disabled=no_revenue)
        repeat_pct = c2.number_input("Repeat customers (%)", 0.0, 100.0, 45.0, 1.0,
                                     disabled=no_revenue or not has_repeat)
        has_margin = c3.checkbox("Have margin data", value=not no_revenue, disabled=no_revenue)
        margin_pct = c3.number_input("Gross margin (%)", -100.0, 100.0, 65.0, 1.0,
                                     disabled=no_revenue or not has_margin)
        if no_revenue:
            st.info("No revenue yet, so growth, repeat % and gross margin are left out of the score (as in the notebook).")

        # ---------- Money ----------
        st.subheader("Money")
        c1, c2, c3 = st.columns(3)
        cash_in_bank = c1.number_input("Cash in bank (₹)", min_value=0, value=1_75_000, step=10_000)
        monthly_burn = c2.number_input("Monthly burn (₹)", value=25_000, step=1_000,
                                       help="0 or negative = profitable / not burning cash → full runway points")
        funding_raised = c3.number_input("Total funding raised (₹)", min_value=0, value=10_00_000, step=50_000)

        # ---------- Founder & team ----------
        st.subheader("Founder & team")
        c1, c2 = st.columns(2)
        years_exp = c1.number_input("Founder's years in this sector", min_value=0, value=5, step=1)
        startup_exp = c2.selectbox("Founder's startup experience", STARTUP_EXP, index=2)
        c1, c2 = st.columns(2)
        hours = c1.number_input("Hours per week on the startup", min_value=0, max_value=168, value=45, step=1)
        team_size = c2.number_input("Team size", min_value=1, value=5, step=1)

        # ---------- Business & compliance ----------
        st.subheader("Business & compliance")
        c1, c2 = st.columns(2)
        business_model = c1.text_input("Business model", value="B2B SaaS")
        revenue_model = c2.text_input("Revenue model", value="Monthly subscription")
        stage = st.selectbox("Stage", STAGES, index=3)
        c1, c2 = st.columns(2)
        age_mode = c1.radio("Company age from", ["Founded date", "Age in months"], horizontal=True)
        if age_mode == "Founded date":
            founded = c2.date_input("Founded date", value=date(2024, 12, 11), max_value=date.today())
            months_old_input = None
        else:
            founded = None
            months_old_input = c2.number_input("Age (months)", min_value=1.0, value=24.0, step=1.0)
        c1, c2 = st.columns(2)
        registration_type = c1.selectbox("Registration type", REG_TYPES, index=2)
        gst_number = c2.text_input("GST number (leave empty if none)", value="27ABCDE1234F1Z5")

    inp = {
        "monthly_revenue": monthly_revenue,
        "monthly_revenue_3_months_ago": monthly_revenue_3m,
        "annual_revenue": annual_revenue,
        "paying_customers": paying_customers,
        "repeat_customer_pct": None if (no_revenue or not has_repeat) else repeat_pct,
        "gross_margin_pct": None if (no_revenue or not has_margin) else margin_pct,
        "cash_in_bank": cash_in_bank,
        "monthly_burn": monthly_burn,
        "funding_raised": funding_raised,
        "years_experience_in_sector": years_exp,
        "startup_experience": startup_exp,
        "hours_per_week": hours,
        "team_size": team_size,
        "business_model": business_model,
        "revenue_model": revenue_model,
        "stage": stage,
        "founded_date": founded,
        "months_old": months_old_input,
        "registration_type": registration_type,
        "gst_number": gst_number,
    }
    res = score_startup(inp)
    d = res["derived"]

    with right:
        color = score_band(res["score"])
        st.markdown(
            f"""
            <div style="border:1px solid #ddd;border-radius:14px;padding:22px;text-align:center">
              <div style="font-size:15px;opacity:.7">Rubric score</div>
              <div style="font-size:64px;font-weight:700;color:{color};line-height:1.1">{res['score']}</div>
              <div style="font-size:14px;opacity:.7">out of 100 · confidence <b>{res['confidence']}</b></div>
              <div style="font-size:13px;opacity:.6;margin-top:6px">
                {res['earned']:.1f} marks earned out of {res['applicable']} applicable
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.progress(min(res["score"] / 100, 1.0))

        st.subheader("Calculated for you")
        c1, c2 = st.columns(2)
        c1.metric("Growth / month", "—" if d["growth"] is None else f"{d['growth']:.1f}%")
        c2.metric("Runway", "No burn" if d["runway"] is None else f"{d['runway']:.1f} months")
        c1.metric("Age", f"{d['months_old']:.1f} months")
        c2.metric("Revenue per month of age", inr(d["rev_per_month"]))

        st.subheader("Breakdown")
        rows = []
        for k in WEIGHTS:
            p, m = res["points"][k], res["marks"][k]
            rows.append({
                "Criterion": LABELS[k],
                "Points (/10)": "N/A" if p is None else p,
                "Weight": WEIGHTS[k],
                "Marks": "excluded" if m is None else round(m, 1),
            })
        st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)


if __name__ == "__main__":
    main()