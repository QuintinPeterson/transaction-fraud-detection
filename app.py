from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

from src.models.cost import FALSE_ALARM_COST, MISSED_FRAUD_COST, best_cutoff, total_cost

REPORT = Path(__file__).parent / "reports" / "cutoffs.csv"
BLUE, GRAY = "#257de0", "#666666"

st.set_page_config(page_title="Fraud detection", layout="wide")


@st.cache_data
def load_report():
    return pd.read_csv(REPORT)


report = load_report()


def get_table(model, data):
    return report[(report["model"] == model) & (report["data"] == data)].reset_index(drop=True)


st.title("Transaction fraud detection")
st.write(
    "When should a bank flag a card transaction as fraud? Set what each mistake "
    "costs, then see how the model does on transactions it never trained on."
)

models = list(report["model"].unique())
left, middle, right = st.columns(3)
model = left.selectbox("Model", models, index=models.index("Logistic regression + SMOTE"))
missed_cost = middle.number_input("Cost of a missed fraud ($)", 0, 100_000, MISSED_FRAUD_COST, step=100)
alarm_cost = right.number_input("Cost of a false alarm ($)", 0, 10_000, FALSE_ALARM_COST, step=5)

# The suggested cutoff comes from cross-validation, never from the test set
suggested = best_cutoff(get_table(model, "cross-validation"), missed_cost, alarm_cost)
test = get_table(model, "test")
test["cost"] = total_cost(test["missed"], test["false_alarms"], missed_cost, alarm_cost)

cutoff = st.select_slider(
    f"Cutoff (suggested: {suggested:g})",
    options=test["cutoff"].tolist(),
    value=suggested,
    key=f"{model}-{missed_cost}-{alarm_cost}",
    help="Transactions scoring at or above the cutoff get flagged. Higher means fewer flags.",
)

now = test[test["cutoff"] == cutoff].iloc[0]
frauds = int(now["caught"] + now["missed"])
flagged = int(now["caught"] + now["false_alarms"])

a, b, c, d = st.columns(4)
a.metric("Fraud caught", f"{int(now['caught'])} of {frauds}")
b.metric("False alarms", f"{int(now['false_alarms']):,}")
c.metric("Flags that are really fraud", f"{now['caught'] / flagged:.0%}" if flagged else "n/a")
d.metric("Estimated loss", f"${now['cost']:,.0f}")
st.caption(
    f"Test set: {int(now[['caught', 'missed', 'false_alarms', 'cleared']].sum()):,} transactions. "
    f"Flagging nothing would cost ${frauds * missed_cost:,.0f}."
)

st.subheader("Estimated loss at each cutoff")
hover = alt.selection_point(on="pointerover", nearest=True, fields=["cutoff"], empty=False)
base = alt.Chart(test).encode(
    x=alt.X("cutoff:Q", title="Cutoff", scale=alt.Scale(domain=[0, 1])),
    y=alt.Y("cost:Q", title="Estimated loss", axis=alt.Axis(format="$,.0f", tickCount=5),
            scale=alt.Scale(domain=[0, max(float(frauds * missed_cost), 1.0)], clamp=True)),
)
tooltip = [
    alt.Tooltip("cutoff:Q", title="Cutoff"),
    alt.Tooltip("cost:Q", title="Estimated loss", format="$,.0f"),
    alt.Tooltip("caught:Q", title="Fraud caught"),
    alt.Tooltip("missed:Q", title="Fraud missed"),
    alt.Tooltip("false_alarms:Q", title="False alarms", format=","),
]
line = base.mark_line(color=BLUE, strokeWidth=2)
targets = base.mark_point(size=200, opacity=0).encode(tooltip=tooltip).add_params(hover)
hover_dot = base.mark_point(color=BLUE, filled=True, size=70).encode(
    opacity=alt.condition(hover, alt.value(1), alt.value(0))
)
current = base.transform_filter(alt.datum.cutoff == cutoff)
rule = alt.Chart(pd.DataFrame({"cutoff": [cutoff]})).mark_rule(color=GRAY, strokeDash=[4, 4]).encode(x="cutoff:Q")
dot = current.mark_point(color=BLUE, filled=True, size=110, opacity=1)
st.altair_chart((rule + line + dot + hover_dot + targets).properties(height=320), width="stretch")
st.caption("The dashed line marks the cutoff you picked. Losses above the cost of flagging nothing are cut off at the top.")

st.subheader("All models at their suggested cutoffs")
rows = []
for name in models:
    c_best = best_cutoff(get_table(name, "cross-validation"), missed_cost, alarm_cost)
    t = get_table(name, "test")
    r = t[t["cutoff"] == c_best].iloc[0]
    rows.append({
        "Model": name,
        "Cutoff": f"{c_best:g}",
        "Fraud caught": f"{int(r['caught'])} of {frauds}",
        "False alarms": f"{int(r['false_alarms']):,}",
        "Estimated loss": f"${total_cost(r['missed'], r['false_alarms'], missed_cost, alarm_cost):,.0f}",
    })
st.table(pd.DataFrame(rows).set_index("Model"))
