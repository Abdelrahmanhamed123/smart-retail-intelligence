import os

import pandas as pd
import plotly.express as px
import streamlit as st

import assistant
import core

st.set_page_config(page_title="Smart Retail Intelligence", page_icon="🛒", layout="wide")

@st.cache_resource
def load():
    return core.load()

@st.cache_data(show_spinner="Mining rules…")
def mine(sup, conf, lift, scope):
    return core.mine(load(), sup, conf, lift, scope)

@st.cache_data(show_spinner="Clustering…")
def recluster(k, algo):
    return core.recluster(load(), k, algo)

try:
    D = load()
except Exception as e:
    st.error(f"Could not load project artifacts. Run the notebook first. Details: {e}")
    st.stop()
M, d = D["metrics"], D["metrics"]["data"]
products = sorted(D["items"].Description.astype(str))

def show(fig):
    st.plotly_chart(fig, width="stretch")

page = st.sidebar.radio("Page", ["Sales analytics", "Customer segments", "Recommendations", "Churn risk",
                                 "What-If simulator", "AI assistant", "Models & insights"])
st.sidebar.caption("AIE323 · Data Mining · UCI Online Retail II")
st.title("🛒 Smart Retail & Customer Intelligence")

if page == "Sales analytics":
    a, b, c, e = st.columns(4)
    a.metric("Revenue", f"£{d['revenue']/1e6:.1f}M")
    b.metric("Invoices", f"{d['invoices']:,}")
    c.metric("Identified customers", f"{d['customers']:,}")
    e.metric("Products", f"{d['products']:,}")
    what = st.selectbox("Monthly measure", ["revenue", "orders", "customers"])
    show(px.line(D["monthly"], x="Month", y=what, markers=True, title=f"Monthly {what}"))
    st.caption("Autumn is the peak season. December 2011 contains only nine days.")
    n = st.slider("Number of products / countries", 5, 20, 10)
    by = st.radio("Rank products by", ["units", "revenue"], horizontal=True)
    left, right = st.columns(2)
    with left:
        show(px.bar(D["products"].nlargest(n, by).iloc[::-1], x=by, y="Description", orientation="h", title="Best sellers"))
    with right:
        cn = D["country"]
        if st.checkbox("Exclude United Kingdom", True):
            cn = cn[cn.Country != "United Kingdom"]
        show(px.bar(cn.head(n).iloc[::-1], x="revenue", y="Country", orientation="h", title="Revenue by country"))
    st.subheader("Least-selling products (listed over a year)")
    st.dataframe(D["least_products"], hide_index=True)
    show(px.imshow(D["heatmap"].set_index("Day"), aspect="auto", title="Orders by weekday and hour", color_continuous_scale="Blues"))

elif page == "Customer segments":
    s = D["segments"]
    st.dataframe(s.round(2), hide_index=True)
    left, right = st.columns(2)
    with left:
        show(px.pie(s, names="Segment", values="customers", title="Share of customers"))
    with right:
        show(px.pie(s, names="Segment", values="revenue", title="Share of revenue"))
    show(px.scatter(D["customers"], x="Recency", y="Monetary", color="Segment", log_y=True, hover_data=["Customer ID", "Frequency"], title="Customers"))
    pick = st.selectbox("Recommended action for", s.Segment)
    st.info(core.ACTIONS[pick])
    st.subheader("Segment new customers")
    c1, c2, c3 = st.columns(3)
    r = c1.number_input("Recency (days)", 0, 1000, 20)
    f = c2.number_input("Frequency (orders)", 1, 1000, 5)
    mny = c3.number_input("Monetary (£)", 1.0, 1e6, 1500.0)
    name = core.segment(D, pd.DataFrame([[r, f, mny]], columns=core.RFM))[0]
    st.success(f"**{name}** — {core.ACTIONS[name]}")
    up = st.file_uploader("Or upload a CSV with columns Recency, Frequency, Monetary", type="csv")
    if up:
        try:
            x = pd.read_csv(up)
            values = x[core.RFM].apply(pd.to_numeric, errors="coerce")
            if x.empty or values.isna().any().any() or (values < 0).any().any():
                st.error("The file must have rows, and the three columns must be non-negative numbers.")
            else:
                x["Segment"] = core.segment(D, values)
                st.dataframe(x, hide_index=True)
                st.download_button("Download results", x.to_csv(index=False), "segments.csv")
        except KeyError:
            st.error("Missing column. Required: Recency, Frequency, Monetary.")
        except Exception as e:
            st.error(f"Could not read the file: {e}")

elif page == "Recommendations":
    cart = st.multiselect("Products in the cart", products, default=["GREEN REGENCY TEACUP AND SAUCER"])
    if cart:
        out = core.recommend(D, cart, st.slider("How many", 3, 10, 5))
        st.dataframe(out, hide_index=True)
        ruled = out[out.source == "association rule"]
        if len(ruled):
            show(px.bar(ruled, x="confidence", y="product", orientation="h", color="lift", title="Rule confidence"))
            st.caption("Confidence: share of baskets with the cart items that also had the product. Lift > 1: more often than by chance.")
        else:
            st.warning("No rule matches this cart; popular products are shown instead.")
    else:
        st.info("Choose at least one product.")

elif page == "Churn risk":
    st.caption("Estimated probability of **no purchase in the next 90 days**. It is a model estimate, not a certainty.")
    c1, c2, c3 = st.columns(3)
    r = c1.number_input("Days since last purchase", 0, 1000, 60)
    f = c2.number_input("Number of orders", 1, 1000, 3)
    mny = c3.number_input("Total spend (£)", 1.0, 1e6, 800.0)
    p = core.churn_probability(D, core.features(D, r, f, mny))
    st.metric("Churn risk", f"{p:.0%}")
    st.progress(p)
    st.caption("Other behaviour features (tenure, products, items per order) are set to typical values.")
    show(px.bar(D["importance"], x="importance", y=D["importance"].columns[0], orientation="h", title="What the model relies on"))

elif page == "What-If simulator":
    t1, t2, t3 = st.tabs(["Customer behaviour", "Rule-mining settings", "Clustering settings"])
    with t1:
        cid = st.selectbox("Original customer", D["customers"]["Customer ID"], index=10)
        base = D["customers"][D["customers"]["Customer ID"] == cid].iloc[0]
        c1, c2, c3 = st.columns(3)
        r = c1.slider("Recency (days)", 0, 750, int(base.Recency), key=f"r{cid}")
        f = c2.slider("Orders", 1, max(100, int(base.Frequency)), int(base.Frequency), key=f"f{cid}")
        mny = c3.slider("Spend (£)", 1, max(20000, int(base.Monetary) + 1), max(1, int(round(base.Monetary))), key=f"m{cid}")
        before = base[D["churn"]["features"]].to_frame().T.astype(float)
        unchanged = r == int(base.Recency) and f == int(base.Frequency) and mny == max(1, int(round(base.Monetary)))
        after = before if unchanged else core.features(D, r, f, mny, base)
        p0, p1 = core.churn_probability(D, before), core.churn_probability(D, after)
        s0, s1 = base.Segment, core.segment(D, after)[0]
        a, b = st.columns(2)
        a.metric("Segment", s1, f"was {s0}", delta_color="off")
        b.metric("Churn risk", f"{p1:.0%}", f"{(p1 - p0) * 100:+.1f} points", delta_color="inverse")
        comp = pd.DataFrame({"version": ["Original", "Modified"], "churn risk": [p0, p1]})
        show(px.bar(comp, x="version", y="churn risk", color="version", range_y=[0, 1]))
    with t2:
        c1, c2, c3, c4 = st.columns(4)
        sup = c1.slider("Min support", 0.01, 0.05, 0.02, 0.005, format="%.3f")
        conf = c2.slider("Min confidence", 0.1, 0.9, 0.3, 0.05)
        lift = c3.slider("Min lift", 1.0, 20.0, 1.0, 0.5)
        scope = c4.selectbox("Baskets", ["All countries", "United Kingdom", "International", "Christmas season (Sep-Nov)"])
        r0, i0, n0 = mine(0.02, 0.3, 1.0, "All countries")
        r1, i1, n1 = mine(sup, conf, lift, scope)
        a, b, c = st.columns(3)
        a.metric("Baskets", f"{n1:,}", f"{n1 - n0:+,}", delta_color="off")
        b.metric("Frequent itemsets", f"{i1:,}", f"{i1 - i0:+,}", delta_color="off")
        c.metric("Rules", f"{len(r1):,}", f"{len(r1) - len(r0):+,}", delta_color="off")
        comp = pd.DataFrame({"version": ["Original"] * 2 + ["Modified"] * 2, "measure": ["itemsets", "rules"] * 2, "count": [i0, len(r0), i1, len(r1)]})
        show(px.bar(comp, x="measure", y="count", color="version", barmode="group"))
        st.caption("Original = support 0.02, confidence 0.30, lift 1, all countries.")
        st.dataframe(r1.head(15), hide_index=True)
    with t3:
        k = st.slider("Number of clusters", 2, 8, 4)
        algo = st.radio("Algorithm", ["K-Means", "Hierarchical (Ward)"], horizontal=True)
        s0, pr0 = recluster(4, "K-Means")
        s1, pr1 = recluster(k, algo)
        st.metric("Silhouette", f"{s1:.3f}", f"{s1 - s0:+.3f} vs K-Means k=4")
        comp = pd.concat([pr0.assign(version="Original"), pr1.assign(version="Modified")])
        show(px.bar(comp, x="cluster", y="customers", color="version", barmode="group", title="Cluster sizes (cluster numbers are not matched between versions)"))
        st.dataframe(pr1, hide_index=True)
    st.warning("What-if results show how the model or mining output responds to inputs. They do not prove cause and effect.")

elif page == "AI assistant":
    try:
        key = st.secrets.get("GEMINI_API_KEY")
        model = st.secrets.get("GEMINI_MODEL", "gemini-flash-lite-latest")
    except Exception:
        key, model = os.getenv("GEMINI_API_KEY"), os.getenv("GEMINI_MODEL", "gemini-flash-lite-latest")
    st.caption("Ask in English or Arabic. Answers come from the project results." + ("" if key else " (Offline mode)"))
    examples = ["What are the best selling products?", "Describe the customer segments", "What is bought with green regency teacup?", "ما هي دقة موديل التسرب؟", "Tell me about customer 14646"]
    pick = None
    for col, q in zip(st.columns(len(examples)), examples):
        if col.button(q):
            pick = q
    q = st.chat_input("Your question") or pick
    history = st.session_state.setdefault("chat", [])
    if q:
        history.append((q, assistant.answer(D, q, key, model)))
    for question, res in history:
        with st.chat_message("user"):
            st.write(question)
        with st.chat_message("assistant"):
            st.markdown(res["text"])
            if res["table"] is not None:
                st.dataframe(res["table"].head(10), hide_index=True)
            st.caption(res["mode"])

else:
    st.subheader("Actionable insights")
    for i, t in enumerate(D["insights"], 1):
        st.markdown(f"{i}. {t}")
    for title, name in [("Clustering evaluation", "cluster_eval"), ("Apriori vs FP-Growth", "algo_compare"),
                        ("Recommender evaluation (future baskets)", "recommender_eval"), ("Churn classifiers", "classifier_eval")]:
        st.subheader(title)
        st.dataframe(D[name], hide_index=True)
    st.subheader("Limitations")
    st.markdown("- Data is from 2009-2011 and one mainly-UK retailer.\n- Rules ignore purchase order and price.\n- Churn is a 90-day proxy and is seasonal.\n- The assistant covers a defined set of question types.")
