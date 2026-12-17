# =====================================================================
# Poultry Mortality Risk App
# Run:  python -m streamlit run poultrymod.py
# Needs in this folder: model_poultry.joblib and Smart Poultry Farm Daily Records - CSV.csv
# =====================================================================

# ---------------------------------------------------------------------
# 1. LIBRARIES
# ---------------------------------------------------------------------
from datetime import date
from pathlib import Path

import altair as alt
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score
from sklearn.tree import plot_tree
from streamlit_option_menu import option_menu

# ---------------------------------------------------------------------
# 2. SETTINGS
# ---------------------------------------------------------------------
FOLDER = Path(__file__).parent
MODEL_PATH = FOLDER / "model_poultry.joblib"
DATA_PATH = FOLDER / "Smart Poultry Farm Daily Records - CSV.csv"

# Colour theme (same as the notebook)
BURNT, ORANGE, AMBER = "#C2410C", "#F97316", "#F59E0B"
NUDE, SAND, CREAM, COCOA = "#D9B99B", "#F3E3D3", "#FFF7ED", "#5C3A21"

REQUIRED_COLUMNS = ["Date", "House", "Flock ID", "Breed", "Stage", "Season", "Age (weeks)", "Opening Birds",
                    "Mortality", "Temperature (°C)", "Humidity (%)", "Rainfall (mm)", "Heat Index",
                    "Forecast Max Temperature Next 3 Days (°C)", "Feed per Bird (g)", "Water per Bird (ml)",
                    "Hen-Day Production (%)", "Vaccination Status", "Days Since Last Vaccination", "Health Observation"]
HEALTH_OPTIONS = ["Normal", "Panting and heat stress", "Reduced appetite", "Sneezing and respiratory signs",
                  "Bloody droppings", "Greenish diarrhoea", "Ruffled feathers and watery droppings",
                  "Nervous signs and sharp egg drop"]
SEASONS = {12: "Harmattan Dry Season", 1: "Harmattan Dry Season", 2: "Harmattan Dry Season", 3: "Hot Dry Season",
           4: "Major Rainy Season", 5: "Major Rainy Season", 6: "Major Rainy Season", 7: "Major Rainy Season",
           8: "Short Dry Spell", 9: "Minor Rainy Season", 10: "Minor Rainy Season", 11: "Minor Rainy Season"}

# ---------------------------------------------------------------------
# 3. PAGE SET-UP AND STYLE
# ---------------------------------------------------------------------
st.set_page_config(page_title="Poultry Mortality Risk", page_icon="🐔", layout="wide")
st.markdown(f"""
<style>
.block-container {{padding-top: 1.6rem;}}
h1, h2, h3 {{color: {COCOA};}}
div[data-testid="stMetric"] {{background: {CREAM}; border: 1px solid #EBD8C6; border-left: 6px solid {BURNT};
    border-radius: 10px; padding: 10px 14px;}}
[data-testid="stMetricLabel"], [data-testid="stMetricLabel"] * {{color: #000000 !important; font-weight: 700 !important;}}
div[data-testid="stMetricValue"] {{color: {BURNT};}}
.card {{border-radius: 12px; padding: 14px 18px; margin-bottom: 10px; border: 1px solid #EBD8C6;}}
.card h4 {{margin: 0 0 6px 0;}}
.plain {{background: {CREAM}; border-radius: 8px; padding: 10px 14px; color: {COCOA}; font-size: 0.95rem; margin: 4px 0 22px 0;}}
</style>
""", unsafe_allow_html=True)


def plain(text):
    """A cream 'in plain words' box under a chart."""
    st.markdown(f"<div class='plain'><b>In plain words:</b> {text}</div>", unsafe_allow_html=True)


def show_chart(chart):
    """Show an Altair chart at full width (works with old and new Streamlit versions)."""
    chart = chart.configure_axis(labelColor=COCOA, titleColor=COCOA, gridColor="#F1E6DC", domainColor="#D7C4B5", labelLimit=260) \
                 .configure_view(strokeWidth=0).configure_title(color=COCOA, fontSize=15, anchor="start") \
                 .configure_legend(labelColor=COCOA, titleColor=COCOA)
    try:
        st.altair_chart(chart, width="stretch")
    except TypeError:
        st.altair_chart(chart, use_container_width=True)


# ---------------------------------------------------------------------
# 4. DATA AND MODEL
# ---------------------------------------------------------------------
@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH) if MODEL_PATH.exists() else None


@st.cache_data
def read_file(file):
    if file is None:
        return pd.read_csv(DATA_PATH) if DATA_PATH.exists() else None
    if file.name.lower().endswith((".xlsx", ".xls")):
        return pd.read_excel(file)
    return pd.read_csv(file)


def prepare(data):
    """The same cleaning and feature engineering as the notebook."""
    poultry = data.copy()
    poultry.columns = [str(c).strip() for c in poultry.columns]
    missing = [c for c in REQUIRED_COLUMNS if c not in poultry.columns]
    if missing:
        raise ValueError("Missing columns: " + ", ".join(missing))

    if "Deaths Next 7 Days" in poultry:
        poultry["Deaths Next 7 Days"] = poultry["Deaths Next 7 Days"].fillna(0)
    if "Mortality Risk Next 7 Days" in poultry:
        poultry["Mortality Risk Next 7 Days"] = poultry["Mortality Risk Next 7 Days"].fillna("Low")
        poultry["High Mortality"] = (poultry["Mortality Risk Next 7 Days"] == "High").astype(int)

    poultry["Date"] = pd.to_datetime(poultry["Date"])
    poultry = poultry.sort_values("Date").reset_index(drop=True)

    flock = poultry.groupby("Flock ID")
    poultry["Deaths Last 7 Days per 1,000 Birds"] = flock["Mortality"].transform(lambda x: x.rolling(7, min_periods=1).sum()) / poultry["Opening Birds"] * 1000
    poultry["Average Feed Last 7 Days (g)"] = flock["Feed per Bird (g)"].transform(lambda x: x.shift().rolling(7, min_periods=1).mean())
    poultry["Average Water Last 7 Days (ml)"] = flock["Water per Bird (ml)"].transform(lambda x: x.shift().rolling(7, min_periods=1).mean())
    poultry["Feed Ratio"] = poultry["Feed per Bird (g)"] / poultry["Average Feed Last 7 Days (g)"]
    poultry["Water Ratio"] = poultry["Water per Bird (ml)"] / poultry["Average Water Last 7 Days (ml)"]
    poultry["Max Temperature Last 7 Days"] = flock["Temperature (°C)"].transform(lambda x: x.shift().rolling(7, min_periods=1).max())
    poultry["Is New Max Temperature"] = (poultry["Temperature (°C)"] > poultry["Max Temperature Last 7 Days"]).astype(int)
    poultry["Is Vaccination Overdue"] = (poultry["Vaccination Status"] == "Overdue").astype(int)
    poultry["Disease Signs Seen"] = (~poultry["Health Observation"].isin(["Normal", "Panting and heat stress"])).astype(int)
    poultry["Is Young Chick"] = (poultry["Age (weeks)"] < 4).astype(int)
    return poultry


def predict(poultry, model, threshold):
    """Add the model's chance of high mortality and its alert to every row."""
    features = list(model.feature_names_in_)
    X = poultry[features].fillna(0)
    out = poultry.copy()
    out["Chance of High Mortality"] = model.predict_proba(X)[:, 1]
    out["Model Alert"] = np.where(out["Chance of High Mortality"] >= threshold, "HIGH RISK", "Not high")
    return out


def reasons(row):
    why = []
    if row["Disease Signs Seen"]:
        why.append(f"disease signs reported ({row['Health Observation'].lower()})")
    if row["Is Young Chick"]:
        why.append(f"young chicks ({int(row['Age (weeks)'])} weeks old)")
    if row["Feed Ratio"] and row["Feed Ratio"] < 0.95:
        why.append(f"eating {1 - row['Feed Ratio']:.0%} less than last week")
    if row["Water Ratio"] and row["Water Ratio"] < 0.95:
        why.append(f"drinking {1 - row['Water Ratio']:.0%} less than last week")
    if row["Is Vaccination Overdue"]:
        why.append("vaccination overdue")
    elif row["Days Since Last Vaccination"] > 53:
        why.append(f"{int(row['Days Since Last Vaccination'])} days since the last vaccine")
    if row["Deaths Last 7 Days per 1,000 Birds"] >= 5:
        why.append(f"{row['Deaths Last 7 Days per 1,000 Birds']:.1f} deaths per 1,000 birds this week")
    if row["Heat Index"] >= 88:
        why.append(f"heat (heat index {row['Heat Index']:.0f})")
    return why or ["records look normal"]


def actions(row):
    act = []
    if row["Disease Signs Seen"]:
        act += ["Isolate sick birds and call the vet", "Tighten biosecurity (footbaths, limit visitors)"]
    if row["Is Vaccination Overdue"] or row["Days Since Last Vaccination"] > 53:
        act.append("Check the vaccination calendar")
    if row["Is Young Chick"]:
        act.append("Check brooder heat, litter and water for the chicks")
    if row["Heat Index"] >= 88:
        act.append("Open curtains, run fans and give cool water with electrolytes")
    if (row["Feed Ratio"] and row["Feed Ratio"] < 0.95) or (row["Water Ratio"] and row["Water Ratio"] < 0.95):
        act.append("Check feeders and drinkers; watch the flock twice a day")
    return act or ["Keep the normal routine"]


def risk_card(title, row):
    high = row["Model Alert"] == "HIGH RISK"
    bg, fg = (BURNT, "white") if high else (SAND, COCOA)
    st.markdown(
        f"<div class='card' style='background:{bg}; color:{fg}'>"
        f"<h4 style='color:{fg}'>{'🔴' if high else '🟢'} {title} - {row['Model Alert']} "
        f"<span style='font-weight:400'>({row['Chance of High Mortality']:.0%} chance)</span></h4>"
        f"<div><b>Why:</b> {'; '.join(reasons(row))}.</div>"
        f"<div><b>What to do:</b> {'; '.join(actions(row))}.</div></div>", unsafe_allow_html=True)


model = load_model()

# ---------------------------------------------------------------------
# 5. SIDEBAR: MENU, DATA AND SLICERS
# ---------------------------------------------------------------------
with st.sidebar:
    st.markdown(f"<h2 style='color:{BURNT}; margin-bottom:0'>🐔 Poultry Risk</h2>"
                f"<p style='color:{COCOA}; margin-top:2px'>High mortality early warning</p>", unsafe_allow_html=True)
    page = option_menu(None, ["Overview", "Risk Alerts", "House Monitor", "Check a House", "Model Performance"],
                       icons=["bar-chart-line", "bell", "house", "clipboard2-pulse", "award"], default_index=0,
                       styles={"container": {"background-color": CREAM, "padding": "4px"},
                               "icon": {"color": BURNT, "font-size": "16px"},
                               "nav-link": {"color": COCOA, "font-size": "15px", "--hover-color": SAND},
                               "nav-link-selected": {"background-color": BURNT, "color": "white"}})

    uploaded = st.file_uploader("Use your own daily records (optional)", type=["csv", "xlsx", "xls"])

if model is None:
    st.error("Model file not found. Put **model_poultry.joblib** in the same folder as poultrymod.py.")
    st.stop()
raw = read_file(uploaded)
if raw is None:
    st.error("No data found. Put the CSV next to poultrymod.py or upload a file in the sidebar.")
    st.stop()
try:
    data = prepare(raw)
except ValueError as error:
    st.error(str(error))
    st.stop()

with st.sidebar:
    st.markdown("### Filters")
    first, last = data["Date"].min().date(), data["Date"].max().date()
    picked = st.date_input("Date range", (first, last), min_value=first, max_value=last)
    start, end = (picked if isinstance(picked, (list, tuple)) and len(picked) == 2 else (first, last))
    houses = st.multiselect("House", sorted(data["House"].unique()), default=sorted(data["House"].unique()))
    alert_filter = st.radio("Model alert", ["All days", "HIGH RISK only", "Not high only"])
    with st.expander("More filters: breed, stage, season"):
        breeds = st.multiselect("Breed", sorted(data["Breed"].unique()), default=sorted(data["Breed"].unique()))
        stages = st.multiselect("Stage", ["Brooding", "Growing", "Laying"], default=["Brooding", "Growing", "Laying"])
        seasons = st.multiselect("Season", sorted(data["Season"].unique()), default=sorted(data["Season"].unique()))
    threshold = st.slider("Alert threshold (chance)", 0.10, 0.90, 0.50, 0.05,
                          help="A house is flagged HIGH RISK when the model's chance is at or above this value. "
                               "Lower = catches more outbreaks but gives more false alarms.")

scored = predict(data, model, threshold)
view = scored[(scored["Date"].dt.date.between(start, end)) & scored["House"].isin(houses) & scored["Breed"].isin(breeds)
              & scored["Stage"].isin(stages) & scored["Season"].isin(seasons)]
if alert_filter == "HIGH RISK only":
    view = view[view["Model Alert"] == "HIGH RISK"]
elif alert_filter == "Not high only":
    view = view[view["Model Alert"] == "Not high"]

if view.empty and page in ["Overview", "Risk Alerts", "House Monitor"]:
    st.warning("No records match the filters. Widen the date range or select more houses.")
    st.stop()

# ---------------------------------------------------------------------
# 6. PAGE: OVERVIEW
# ---------------------------------------------------------------------
if page == "Overview":
    st.title("Farm overview")
    st.caption(f"{start:%d %b %Y} – {end:%d %b %Y} · {len(houses)} house(s) · farm records")

    last_day = view[view["Date"] == view["Date"].max()]
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Birds alive (last day)", f"{int(last_day['Closing Birds'].sum()):,}" if "Closing Birds" in view else f"{int(last_day['Opening Birds'].sum()):,}")
    c2.metric("Birds died", f"{int(view['Mortality'].sum()):,}")
    c3.metric("Deaths per 1,000/day", f"{view['Mortality'].sum() / view['Opening Birds'].sum() * 1000:.2f}")
    c4.metric("Days flagged HIGH RISK", f"{(view['Model Alert'] == 'HIGH RISK').sum():,}")
    c5.metric("Days with disease signs", f"{int(view['Disease Signs Seen'].sum()):,}")

    daily = view.groupby("Date", as_index=False).agg(Deaths=("Mortality", "sum"))
    daily["7-day average"] = daily["Deaths"].rolling(7, min_periods=1).mean()
    bars = alt.Chart(daily).mark_bar(color=NUDE, opacity=0.9).encode(
        x=alt.X("Date:T", title=None), y=alt.Y("Deaths:Q", title="Birds died"),
        tooltip=[alt.Tooltip("Date:T", format="%d %b %Y"), "Deaths:Q"])
    line = alt.Chart(daily).mark_line(color=BURNT, strokeWidth=3).encode(
        x="Date:T", y="7-day average:Q", tooltip=[alt.Tooltip("Date:T", format="%d %b %Y"), alt.Tooltip("7-day average:Q", format=".1f")])
    show_chart((bars + line).properties(height=300, title="Birds that died each day (orange line = 7-day average)"))
    plain("Most days only a few birds die. The tall spikes are outbreaks or heat waves, the events the model is built to warn about.")

    left, right = st.columns(2)
    with left:
        by_house = view.groupby("House", as_index=False).agg(Deaths=("Mortality", "sum"), Birds=("Opening Birds", "sum"))
        by_house["Deaths per 1,000 birds per day"] = by_house["Deaths"] / by_house["Birds"] * 1000
        show_chart(alt.Chart(by_house).mark_bar(color=BURNT, cornerRadiusEnd=4).encode(
            x=alt.X("Deaths per 1,000 birds per day:Q"), y=alt.Y("House:N", title=None, sort="-x"),
            tooltip=["House", "Deaths", alt.Tooltip("Deaths per 1,000 birds per day:Q", format=".2f")])
            .properties(height=230, title="Death rate by house"))
    with right:
        causes = view[view["Mortality"] > 0].groupby("Main Cause of Death", as_index=False)["Mortality"].sum() \
            if "Main Cause of Death" in view else pd.DataFrame(columns=["Main Cause of Death", "Mortality"])
        show_chart(alt.Chart(causes).mark_bar(cornerRadiusEnd=4).encode(
            x=alt.X("Mortality:Q", title="Birds died"), y=alt.Y("Main Cause of Death:N", title=None, sort="-x"),
            color=alt.Color("Mortality:Q", scale=alt.Scale(range=[NUDE, BURNT]), legend=None),
            tooltip=["Main Cause of Death", "Mortality"]).properties(height=230, title="What the birds died of"))

    left, right = st.columns(2)
    with left:
        monthly = view.assign(Month=view["Date"].dt.to_period("M").dt.to_timestamp()) \
            .groupby(["Month", "Model Alert"], as_index=False).size()
        show_chart(alt.Chart(monthly).mark_bar().encode(
            x=alt.X("yearmonth(Month):O", title=None), y=alt.Y("size:Q", title="House-days"),
            color=alt.Color("Model Alert:N", scale=alt.Scale(domain=["HIGH RISK", "Not high"], range=[BURNT, NUDE]),
                            legend=alt.Legend(orient="top", title=None)),
            tooltip=[alt.Tooltip("yearmonth(Month):O", title="Month"), "Model Alert", alt.Tooltip("size:Q", title="Days")])
            .properties(height=260, title="Days flagged HIGH RISK each month"))
    with right:
        signs = {"Disease signs seen": "Disease Signs Seen", "Vaccination overdue": "Is Vaccination Overdue",
                 "Young chicks": "Is Young Chick", "Heat spike": "Is New Max Temperature"}
        rows = []
        for label, col in signs.items():
            for flag, name in [(1, "Sign present"), (0, "Sign absent")]:
                part = view[view[col] == flag]
                if len(part):
                    rows.append({"Sign": label, "Group": name, "% flagged HIGH": (part["Model Alert"] == "HIGH RISK").mean() * 100})
        show_chart(alt.Chart(pd.DataFrame(rows)).mark_bar(cornerRadiusEnd=3).encode(
            y=alt.Y("Sign:N", title=None), yOffset="Group:N", x=alt.X("% flagged HIGH:Q", title="% of days flagged HIGH RISK"),
            color=alt.Color("Group:N", scale=alt.Scale(domain=["Sign present", "Sign absent"], range=[BURNT, NUDE]),
                            legend=alt.Legend(orient="top", title=None)),
            tooltip=["Sign", "Group", alt.Tooltip("% flagged HIGH:Q", format=".0f")])
            .properties(height=320, title="Warning signs and the model's alerts"))
    plain("Disease signs, young chicks and overdue vaccinations are when the model raises the alarm most often, the same signs a good poultry manager watches.")

# ---------------------------------------------------------------------
# 7. PAGE: RISK ALERTS
# ---------------------------------------------------------------------
elif page == "Risk Alerts":
    st.title("Risk alerts")
    latest_date = view["Date"].max()
    latest = view[view["Date"] == latest_date].sort_values("Chance of High Mortality", ascending=False)
    st.subheader(f"Each house on {latest_date:%A %d %B %Y}")
    st.caption("Change the date range in the sidebar to see the alerts for any other day.")
    c1, c2, c3 = st.columns(3)
    c1.metric("Houses checked", latest["House"].nunique())
    c2.metric("Houses at HIGH RISK", int((latest["Model Alert"] == "HIGH RISK").sum()))
    c3.metric("Birds in HIGH-RISK houses", f"{int(latest.loc[latest['Model Alert'] == 'HIGH RISK', 'Opening Birds'].sum()):,}")
    for _, row in latest.iterrows():
        risk_card(f"{row['House']} ({row['Breed']}, {int(row['Age (weeks)'])} weeks, {int(row['Opening Birds']):,} birds)", row)

    st.subheader("All HIGH-RISK alerts in the selected period")
    alerts = view[view["Model Alert"] == "HIGH RISK"].sort_values("Date", ascending=False)
    table = alerts[["Date", "House", "Age (weeks)", "Mortality", "Health Observation", "Vaccination Status", "Chance of High Mortality"]].copy()
    table["Date"] = table["Date"].dt.date
    st.dataframe(table, hide_index=True, column_config={
        "Chance of High Mortality": st.column_config.ProgressColumn("Chance of High Mortality", min_value=0, max_value=1, format="%.2f")})
    st.download_button("Download alerts (CSV)", table.to_csv(index=False).encode("utf-8"), "high_risk_alerts.csv", "text/csv")

# ---------------------------------------------------------------------
# 8. PAGE: HOUSE MONITOR
# ---------------------------------------------------------------------
elif page == "House Monitor":
    st.title("House monitor")
    house = st.selectbox("Choose a house", sorted(view["House"].unique()))
    h = view[view["House"] == house].sort_values("Date")
    latest = h.iloc[-1]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Birds (latest day)", f"{int(latest['Opening Birds']):,}")
    c2.metric("Age", f"{int(latest['Age (weeks)'])} weeks")
    c3.metric("Birds died (period)", f"{int(h['Mortality'].sum()):,}")
    c4.metric("Days flagged HIGH RISK", int((h["Model Alert"] == "HIGH RISK").sum()))
    risk_card(f"{house} on {latest['Date']:%d %b %Y}", latest)

    show_chart(alt.Chart(h).mark_bar().encode(
        x=alt.X("Date:T", title=None), y=alt.Y("Mortality:Q", title="Birds died"),
        color=alt.Color("Model Alert:N", scale=alt.Scale(domain=["HIGH RISK", "Not high"], range=[BURNT, NUDE]),
                        legend=alt.Legend(orient="top", title="Model alert on that day")),
        tooltip=[alt.Tooltip("Date:T", format="%d %b %Y"), "Mortality", "Health Observation", "Model Alert",
                 alt.Tooltip("Chance of High Mortality:Q", format=".0%")])
        .properties(height=280, title=f"{house}: deaths per day, coloured by the model's alert"))
    plain("Orange bars are days when the model warned of high mortality in the coming week. Look for orange bars appearing just before the spikes in deaths.")

    feed = h.melt(id_vars="Date", value_vars=["Feed Ratio", "Water Ratio"], var_name="Measure", value_name="Ratio")
    base = alt.Chart(pd.DataFrame({"y": [1.0]})).mark_rule(color=COCOA, strokeDash=[4, 4]).encode(y="y:Q")
    show_chart((alt.Chart(feed).mark_line(strokeWidth=2.5).encode(
        x=alt.X("Date:T", title=None), y=alt.Y("Ratio:Q", title="Today ÷ last week's average", scale=alt.Scale(domain=[0.5, 1.5], clamp=True)),
        color=alt.Color("Measure:N", scale=alt.Scale(range=[BURNT, AMBER]), legend=alt.Legend(orient="top", title=None)),
        tooltip=[alt.Tooltip("Date:T", format="%d %b %Y"), "Measure", alt.Tooltip("Ratio:Q", format=".2f")]) + base)
        .properties(height=240, title="Feed and water compared with last week (1.0 = normal)"))
    plain("When the lines drop below the dotted line, the birds are eating or drinking less than usual, often the first sign of illness.")

    recent = h.tail(14)[["Date", "Mortality", "Temperature (°C)", "Feed per Bird (g)", "Water per Bird (ml)",
                         "Health Observation", "Vaccination Status", "Model Alert"]].copy()
    recent["Date"] = recent["Date"].dt.date
    st.subheader("Last 14 records")
    st.dataframe(recent.sort_values("Date", ascending=False), hide_index=True)

# ---------------------------------------------------------------------
# 9. PAGE: CHECK A HOUSE (type in today's records)
# ---------------------------------------------------------------------
elif page == "Check a House":
    st.title("Check a house")
    st.caption("Type in today's records for one house. The app turns them into the same features the model learned from.")
    EXAMPLES = {
        "Healthy laying house": dict(age=40, deaths_today=1, deaths_week=4, feed=110.0, feed_avg=111.0, water=250.0,
                                     water_avg=252.0, hen_day=78.0, vacc="Up to date", days_vacc=20, obs="Normal"),
        "Outbreak starting (example)": dict(age=35, deaths_today=6, deaths_week=14, feed=88.0, feed_avg=112.0, water=205.0,
                                            water_avg=255.0, hen_day=64.0, vacc="Overdue", days_vacc=68,
                                            obs="Nervous signs and sharp egg drop"),
        "Young chicks, 2 weeks": dict(age=2, deaths_today=4, deaths_week=20, feed=18.0, feed_avg=17.0, water=40.0,
                                      water_avg=38.0, hen_day=0.0, vacc="Up to date", days_vacc=5, obs="Normal"),
    }
    ex = EXAMPLES[st.radio("Start from an example", list(EXAMPLES), horizontal=True)]
    with st.form("check"):
        c1, c2, c3 = st.columns(3)
        with c1:
            st.markdown("**Flock**")
            day = st.date_input("Date", value=date.today())
            breed = st.selectbox("Breed", sorted(data["Breed"].unique()))
            age = st.number_input("Age (weeks)", 0, 100, ex["age"])
            birds = st.number_input("Birds alive this morning", 1, 100000, 2800)
            deaths_today = st.number_input("Deaths today", 0, 10000, ex["deaths_today"])
            deaths_week = st.number_input("Deaths in the last 7 days (incl. today)", 0, 10000, ex["deaths_week"])
        with c2:
            st.markdown("**Weather**")
            temp = st.number_input("Highest house temperature today (°C)", 15.0, 45.0, 32.0, 0.5)
            hottest_week = st.number_input("Highest temperature in the previous 7 days (°C)", 15.0, 45.0, 33.5, 0.5)
            humidity = st.number_input("Humidity (%)", 10, 100, 75)
            rain = st.number_input("Rainfall today (mm)", 0.0, 200.0, 0.0)
            forecast = st.number_input("Forecast highest temperature, next 3 days (°C)", 15.0, 45.0, 32.5, 0.5)
        with c3:
            st.markdown("**Feed, water, eggs and health**")
            feed = st.number_input("Feed per bird today (g)", 0.0, 200.0, ex["feed"])
            feed_avg = st.number_input("Average feed per bird, last 7 days (g)", 1.0, 200.0, ex["feed_avg"])
            water = st.number_input("Water per bird today (ml)", 0.0, 600.0, ex["water"])
            water_avg = st.number_input("Average water per bird, last 7 days (ml)", 1.0, 600.0, ex["water_avg"])
            hen_day = st.number_input("Laying rate today (%)", 0.0, 100.0, ex["hen_day"])
            vacc = st.selectbox("Vaccination status", ["Up to date", "Overdue"], index=["Up to date", "Overdue"].index(ex["vacc"]))
            days_vacc = st.number_input("Days since last vaccination", 0, 365, ex["days_vacc"])
            obs = st.selectbox("Health observation today", HEALTH_OPTIONS, index=HEALTH_OPTIONS.index(ex["obs"]))
        submitted = st.form_submit_button("Check the risk", type="primary")

    if submitted:
        row = pd.DataFrame([{
            "Season": SEASONS[day.month], "Breed": breed,
            "Stage": "Brooding" if age < 4 else ("Growing" if age < 18 else "Laying"),
            "Age (weeks)": age, "Opening Birds": birds, "Mortality": deaths_today, "Temperature (°C)": temp,
            "Humidity (%)": humidity, "Rainfall (mm)": rain,
            "Heat Index": round(0.8 * temp + humidity / 100 * (temp - 14.4) + 46.4, 1),
            "Forecast Max Temperature Next 3 Days (°C)": forecast, "Feed per Bird (g)": feed, "Water per Bird (ml)": water,
            "Days Since Last Vaccination": days_vacc, "Health Observation": obs, "Hen-Day Production (%)": hen_day,
            "Deaths Last 7 Days per 1,000 Birds": deaths_week / birds * 1000,
            "Feed Ratio": feed / feed_avg, "Water Ratio": water / water_avg,
            "Is New Max Temperature": int(temp > hottest_week), "Is Vaccination Overdue": int(vacc == "Overdue"),
            "Disease Signs Seen": int(obs not in ["Normal", "Panting and heat stress"]), "Is Young Chick": int(age < 4)}])
        result = predict(row, model, threshold).iloc[0]
        risk_card("This house", result)
        st.progress(float(result["Chance of High Mortality"]), text=f"Chance of high mortality in the next 7 days: {result['Chance of High Mortality']:.0%}")

# ---------------------------------------------------------------------
# 10. PAGE: MODEL PERFORMANCE
# ---------------------------------------------------------------------
elif page == "Model Performance":
    st.title("How good is the model?")
    if "High Mortality" not in scored:
        st.info("The uploaded file has no 'Mortality Risk Next 7 Days' column, so the model cannot be scored on it.")
        st.stop()
    cutoff = scored["Date"].quantile(0.8, interpolation="nearest")
    test = scored[scored["Date"] > cutoff]
    y_true, y_pred = test["High Mortality"], (test["Model Alert"] == "HIGH RISK").astype(int)
    st.caption(f"Tested on {test['Date'].min():%d %b} – {test['Date'].max():%d %b %Y}: months the model never saw while learning. "
               f"Algorithm: {type(model.named_steps['classifier']).__name__} (simplified, 4 levels). Threshold: {threshold:.2f}")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Outbreaks caught", f"{int(((y_pred == 1) & (y_true == 1)).sum())} of {int(y_true.sum())}")
    c2.metric("Recall", f"{recall_score(y_true, y_pred):.0%}")
    c3.metric("Precision", f"{precision_score(y_true, y_pred, zero_division=0):.0%}")
    c4.metric("False alarms", int(((y_pred == 1) & (y_true == 0)).sum()))
    plain("<b>Recall</b> = how many real bad weeks the model caught (like a smoke alarm ringing for real fires). "
          "<b>Precision</b> = how many of its alarms were real. On a farm, missing an outbreak costs far more than a false alarm.")

    left, right = st.columns(2)
    with left:
        cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
        cm_df = pd.DataFrame({"Actual": ["Not high", "Not high", "High", "High"],
                              "Predicted": ["Not high", "HIGH RISK", "Not high", "HIGH RISK"],
                              "Days": cm.ravel(),
                              "Meaning": ["Correct: normal", "False alarm", "Outbreak MISSED", "Outbreak CAUGHT"]})
        base = alt.Chart(cm_df).encode(x=alt.X("Predicted:N", sort=["Not high", "HIGH RISK"], title="Model said", axis=alt.Axis(labelAngle=0, orient="top")),
                                       y=alt.Y("Actual:N", sort=["Not high", "High"], title="What happened"))
        rect = base.mark_rect(stroke="white", strokeWidth=4).encode(
            color=alt.Color("Meaning:N", scale=alt.Scale(domain=["Correct: normal", "False alarm", "Outbreak MISSED", "Outbreak CAUGHT"],
                                                          range=[SAND, "#FDBA74", BURNT, ORANGE]), legend=None),
            tooltip=["Meaning", "Days"])
        text = base.mark_text(fontSize=15, fontWeight="bold", lineBreak="|").encode(
            text=alt.Text("label:N"), color=alt.condition(alt.datum.Meaning == "Outbreak MISSED", alt.value("white"), alt.value(COCOA))
        ).transform_calculate(label="datum.Days + '|' + datum.Meaning")
        show_chart((rect + text).properties(height=320, title="Confusion matrix (test months)"))
    with right:
        tree = model.named_steps["classifier"]
        names = [n.split("__", 1)[1].replace("_", ": ", 1) for n in model.named_steps["preprocessor"].get_feature_names_out()]
        imp = pd.Series(tree.feature_importances_, index=names).sort_values(ascending=False).head(8).reset_index()
        imp.columns = ["Feature", "Share"]
        show_chart(alt.Chart(imp).mark_bar(cornerRadiusEnd=4).encode(
            x=alt.X("Share:Q", axis=alt.Axis(format="%"), title="Share of the decision"),
            y=alt.Y("Feature:N", sort="-x", title=None),
            color=alt.Color("Share:Q", scale=alt.Scale(range=[NUDE, BURNT]), legend=None),
            tooltip=["Feature", alt.Tooltip("Share:Q", format=".0%")]).properties(height=320, title="What the model looks at most"))

    st.subheader("How the model decides")
    raw_names = model.named_steps["preprocessor"].get_feature_names_out()
    flags = ["Is New Max Temperature", "Is Vaccination Overdue", "Disease Signs Seen", "Is Young Chick"]

    def box_text(i):
        if tree.tree_.children_left[i] == -1:
            share = tree.tree_.n_node_samples[i] / tree.tree_.n_node_samples[0]
            return f"{'HIGH RISK' if tree.tree_.value[i][0].argmax() == 1 else 'Not high'}\n({share:.0%} of days)"
        name, thr = raw_names[tree.tree_.feature[i]], tree.tree_.threshold[i]
        clean = name.split("__", 1)[1]
        if name.startswith("cat__"):
            col, val = clean.split("_", 1)
            return f"{col}\nis NOT '{val}'?"
        if clean in flags:
            return f"{clean}?\n= No"
        return f"{clean}\n<= {thr:,.2f}?" if thr < 10 else f"{clean}\n<= {thr:,.0f}?"

    fig, ax = plt.subplots(figsize=(24, 10))
    nodes = [n for n in plot_tree(tree, filled=True, rounded=True, fontsize=10, ax=ax) if n.get_text().strip() not in ("True", "False")]
    for i, node in enumerate(nodes):
        node.set_text(box_text(i))
        leaf, high = tree.tree_.children_left[i] == -1, tree.tree_.value[i][0].argmax() == 1
        patch = node.get_bbox_patch()
        if patch is not None:
            patch.set_edgecolor(COCOA)
            patch.set_facecolor(BURNT if leaf and high else (NUDE if leaf else CREAM))
        node.set_color("white" if leaf and high else COCOA)
        if leaf:
            node.set_fontweight("bold")
    st.pyplot(fig)
    plain("Start at the top box and answer the question: <b>Yes → go left, No → go right</b>. "
          "The bottom boxes give the answer: burnt orange = HIGH RISK, nude = Not high.")
