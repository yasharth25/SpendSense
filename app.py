import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from datetime import date, timedelta
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.ensemble import IsolationForest
import calendar

st.set_page_config(page_title="SpendSense | Financial Intelligence", page_icon="💸", layout="wide")
st.markdown("""<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Space+Grotesk:wght@500;600;700&display=swap');
html,body,[class*="css"]{font-family:'DM Sans',sans-serif}
.stApp{background:radial-gradient(circle at 10% 0%,#192642 0%,#0b1220 42%,#080d18 100%);color:#edf2ff}
[data-testid="stSidebar"]{background:linear-gradient(180deg,#111c30,#0b1322);border-right:1px solid #263651}
h1,h2,h3{font-family:'Space Grotesk',sans-serif;color:#f3f6ff}
.block-container{padding-top:1.5rem;max-width:1500px}
div[data-testid="stMetric"]{background:linear-gradient(145deg,rgba(30,46,72,.95),rgba(17,29,48,.95));border:1px solid #2b405e;padding:18px;border-radius:17px}
div[data-testid="stMetric"] label{color:#a9b8d0!important}
div[data-testid="stMetric"] [data-testid="stMetricValue"]{color:#f4f7ff!important;font-weight:800}
.stButton>button{border-radius:11px;border:1px solid #3d5a7c;background:#1b2b43;color:#eff7ff;font-weight:700}
.hero{padding:25px 28px;border-radius:22px;background:linear-gradient(115deg,#182b48,#17243b 55%,#183d4a);border:1px solid #36516e;margin-bottom:18px}
.kicker{color:#7ce6d1;letter-spacing:2px;font-size:11px;font-weight:800}
.hero-title{font-family:'Space Grotesk';font-size:35px;font-weight:800;color:#f4f7ff;margin:5px 0}
.hero-sub{color:#b7c8dd;font-size:14px}
.insight{background:#14243a;border:1px solid #2d4966;border-left:4px solid #71dfc8;border-radius:12px;padding:13px 15px;margin:8px 0}
</style>""",unsafe_allow_html=True)

CATS={
"Food & Dining":"swiggy zomato restaurant cafe coffee dominos pizza food takeaway",
"Groceries":"dmart bigbasket blinkit grocery supermarket vegetables fruits",
"Transport":"uber ola taxi metro fuel petrol train bus railway",
"Shopping":"amazon flipkart myntra shopping clothes shoes electronics lifestyle",
"Bills & Utilities":"electricity airtel jio water internet broadband mobile recharge",
"Entertainment":"netflix spotify movie bookmyshow gaming steam subscription",
"Health":"pharmacy medicine doctor clinic hospital gym fitness",
"Education":"coursera udemy books course tuition education college"}
@st.cache_resource
def build_model():
    texts=[]; labels=[]
    for cat,phrase in CATS.items():
        words=phrase.split()
        for i in range(20):
            texts.append(" ".join(words[i%len(words):]+words[:i%len(words)])); labels.append(cat)
    p=Pipeline([("tfidf",TfidfVectorizer(ngram_range=(1,2))),("clf",LogisticRegression(max_iter=1000))])
    return p.fit(texts,labels)
model=build_model()

@st.cache_data
def demo_data():
    rng=np.random.default_rng(42)
    items={"Food & Dining":["Swiggy","Zomato","Cafe Coffee Day","Dominos"],
    "Groceries":["DMart","BigBasket","Blinkit"],"Transport":["Uber","Ola","Metro","Fuel Station"],
    "Shopping":["Amazon","Flipkart","Myntra"],"Bills & Utilities":["Electricity Board","Airtel","Jio"],
    "Entertainment":["Netflix","Spotify","BookMyShow"],"Health":["Apollo Pharmacy","Clinic","Gym"],
    "Education":["Coursera","Udemy","Books Store"]}
    ranges={"Food & Dining":(100,900),"Groceries":(250,2200),"Transport":(40,850),"Shopping":(300,5000),
    "Bills & Utilities":(250,2500),"Entertainment":(99,799),"Health":(100,1600),"Education":(200,3000)}
    start=date.today()-timedelta(days=179); rows=[]
    for _ in range(520):
        cat=str(rng.choice(list(items))); merchant=str(rng.choice(items[cat])); lo,hi=ranges[cat]
        amount=float(np.round(rng.uniform(lo,hi),2))
        if rng.random()<.035: amount*=rng.uniform(3.5,7)
        d=start+timedelta(days=int(rng.integers(0,180)))
        rows.append([d.isoformat(),merchant,amount,cat,str(rng.choice(["UPI","Card","Cash","Net Banking"],p=[.55,.25,.12,.08]))])
    for merchant,amount,cat in [("Netflix",649,"Entertainment"),("Spotify",119,"Entertainment"),("Airtel",499,"Bills & Utilities"),("Gym",999,"Health")]:
        for m in range(6):
            d=start+timedelta(days=m*30+int(rng.integers(0,3)))
            rows.append([d.isoformat(),merchant,float(amount),cat,"Card"])
    return pd.DataFrame(rows,columns=["date","description","amount","category","payment_method"]).sort_values("date")

def clean(frame):
    frame=frame.copy()
    if not {"date","description","amount"}.issubset(frame.columns):
        raise ValueError("CSV must contain date, description and amount columns.")
    frame["date"]=pd.to_datetime(frame["date"],errors="coerce")
    frame["amount"]=pd.to_numeric(frame["amount"],errors="coerce")
    frame["description"]=frame["description"].fillna("Unknown").astype(str)
    frame=frame.dropna(subset=["date","amount"]); frame=frame[frame.amount>0].copy()
    if "payment_method" not in frame: frame["payment_method"]="Not specified"
    if "category" not in frame: frame["category"]=None
    frame["category"]=frame["category"].fillna("").astype(str)
    missing=frame.category.str.strip().eq("")
    if missing.any(): frame.loc[missing,"category"]=model.predict(frame.loc[missing,"description"])
    frame["payment_method"]=frame.payment_method.fillna("Not specified").astype(str)
    return frame.sort_values("date").reset_index(drop=True)

def rupees(x): return f"₹{x:,.0f}"
def style(fig,height=330):
    fig.update_layout(height=height,paper_bgcolor="rgba(0,0,0,0)",plot_bgcolor="rgba(0,0,0,0)",font_color="#dce7f7",margin=dict(l=10,r=10,t=35,b=10),legend_title_text="")
    fig.update_xaxes(gridcolor="rgba(145,170,205,.12)"); fig.update_yaxes(gridcolor="rgba(145,170,205,.12)")
    return fig

if "transactions" not in st.session_state: st.session_state.transactions=demo_data()
try: df=clean(st.session_state.transactions)
except Exception as e: st.error(str(e)); st.stop()

with st.sidebar:
    st.markdown("## 💸 SpendSense")
    st.caption("AI FINANCIAL INTELLIGENCE")
    st.divider()
    up=st.file_uploader("Import transactions (CSV)",type=["csv"],help="Required: date, description, amount. Optional: category, payment_method.")
    if up:
        try:
            loaded=pd.read_csv(up); clean(loaded); st.session_state.transactions=loaded
            st.success(f"Loaded {len(loaded):,} rows"); st.rerun()
        except Exception as e: st.error(str(e))
    if st.button("↻ Restore demo data"): st.session_state.transactions=demo_data(); st.rerun()
    st.caption("Demo transactions are synthetic. Uploaded data stays in this Streamlit session.")

st.markdown("""<div class="hero"><div class="kicker">PERSONAL FINANCE • MACHINE LEARNING</div>
<div class="hero-title">SpendSense ✦</div><div class="hero-sub">See where your money goes. Detect what feels off. Make smarter decisions.</div></div>""",unsafe_allow_html=True)

st.markdown("""<style>
div[role="radiogroup"]{display:flex;flex-wrap:wrap;gap:10px;padding:10px 0 18px 0}
div[role="radiogroup"] label{background:linear-gradient(145deg,#192c46,#142238);border:1px solid #304967;border-radius:12px;padding:10px 16px!important;min-height:42px;cursor:pointer;transition:all .15s ease}
div[role="radiogroup"] label:hover{border-color:#6fe0c8;background:#1b3a4a}
div[role="radiogroup"] label:has(input:checked){background:linear-gradient(120deg,#174d4a,#1d3d55);border:1px solid #6fe0c8;box-shadow:0 0 0 1px rgba(111,224,200,.15)}
div[role="radiogroup"] label p{color:#e8f2ff;font-weight:700;font-size:13px}
</style>""",unsafe_allow_html=True)
pages=["Overview","Transactions","AI Categorizer","Anomaly Detection","Forecasting","Subscriptions","Insights"]
page=st.radio("NAVIGATION",pages,horizontal=True,label_visibility="collapsed",key="top_navigation")

total=df.amount.sum(); month_now=pd.Timestamp.today().to_period("M")
monthly=df.assign(month=df.date.dt.to_period("M")).groupby("month").amount.sum().sort_index()
current=df.loc[df.date.dt.to_period("M")==month_now,"amount"].sum()
prev=monthly.iloc[-2] if len(monthly)>1 else 0
delta=(current-prev)/prev*100 if prev else 0
cats=df.groupby("category").amount.sum().sort_values(ascending=False)
top=cats.index[0] if len(cats) else "—"

if page=="Overview":
    st.subheader("Your money, at a glance")
    a,b,c,d=st.columns(4)
    a.metric("Total tracked spend",rupees(total),f"{len(df):,} transactions")
    b.metric("This month",rupees(current),f"{delta:+.1f}% vs previous month" if prev else "Current period")
    c.metric("Average transaction",rupees(df.amount.mean()))
    d.metric("Top spending category",top)
    left,right=st.columns([1.4,1])
    with left:
        st.markdown("### Spending over time")
        daily=df.assign(day=df.date.dt.date).groupby("day",as_index=False).amount.sum()
        f=px.area(daily,x="day",y="amount",color_discrete_sequence=["#6fe0c8"])
        f.update_traces(line_width=2,fillcolor="rgba(111,224,200,.13)")
        st.plotly_chart(style(f,340),use_container_width=True)
    with right:
        st.markdown("### Where it goes")
        cat=df.groupby("category",as_index=False).amount.sum()
        f=px.pie(cat,names="category",values="amount",hole=.64,color_discrete_sequence=px.colors.qualitative.Pastel)
        f.update_traces(textposition="inside",textinfo="percent")
        st.plotly_chart(style(f,340),use_container_width=True)
    left,right=st.columns(2)
    with left:
        st.markdown("### Monthly spending")
        m=df.assign(month=df.date.dt.to_period("M").astype(str)).groupby("month",as_index=False).amount.sum()
        st.plotly_chart(style(px.bar(m,x="month",y="amount",color="amount",color_continuous_scale=["#24415d","#6fe0c8"]),300),use_container_width=True)
    with right:
        st.markdown("### Recent transactions")
        st.dataframe(df.sort_values("date",ascending=False)[["date","description","category","amount"]].head(8),use_container_width=True,hide_index=True)
    st.markdown("### Quick signals")
    st.markdown(f"<div class='insight'>✨ Highest-spend category: <b>{top}</b> — <b>{rupees(cats.iloc[0])}</b>.</div>",unsafe_allow_html=True)
    st.markdown(f"<div class='insight'>📊 {len(df):,} transactions across {df.date.dt.date.nunique()} days.</div>",unsafe_allow_html=True)

elif page=="Transactions":
    st.subheader("Transaction explorer")
    x,y,z=st.columns(3)
    category=x.selectbox("Category",["All"]+sorted(df.category.unique().tolist()))
    query=y.text_input("Search merchant / description")
    dates=z.date_input("Date range",(df.date.min().date(),df.date.max().date()))
    view=df.copy()
    if category!="All": view=view[view.category==category]
    if query: view=view[view.description.str.contains(query,case=False,na=False)]
    if isinstance(dates,tuple) and len(dates)==2: view=view[view.date.dt.date.between(dates[0],dates[1])]
    st.metric("Filtered spend",rupees(view.amount.sum()),f"{len(view)} transactions")
    st.dataframe(view.sort_values("date",ascending=False),use_container_width=True,hide_index=True,
        column_config={"amount":st.column_config.NumberColumn("Amount (₹)",format="₹%.2f")})
    st.download_button("⬇ Download filtered CSV",view.to_csv(index=False).encode(), "spendsense_transactions.csv","text/csv")

elif page=="AI Categorizer":
    st.subheader("AI expense categorizer")
    st.caption("Text classification with TF-IDF features and Logistic Regression.")
    left,right=st.columns(2)
    with left:
        description=st.text_input("Transaction description",placeholder="e.g. Swiggy order")
        if st.button("✦ Categorize"):
            if description.strip():
                probs=model.predict_proba([description])[0]; prediction=model.classes_[int(np.argmax(probs))]
                st.success(f"Predicted category: {prediction}")
                st.progress(float(np.max(probs)),text=f"Model confidence: {np.max(probs):.0%}")
            else: st.warning("Enter a description first.")
        st.markdown("Try: Uber ride, Netflix plan, BigBasket groceries, Apollo Pharmacy")
    with right:
        st.markdown("### Category distribution")
        counts=df.category.value_counts().rename_axis("category").reset_index(name="transactions")
        st.plotly_chart(style(px.bar(counts,x="transactions",y="category",orientation="h",color="transactions",color_continuous_scale=["#29455e","#6fe0c8"]),350),use_container_width=True)
    st.markdown("### Categorized transaction sample")
    st.dataframe(df[["description","category","amount"]].sample(min(12,len(df)),random_state=7),use_container_width=True,hide_index=True)

elif page=="Anomaly Detection":
    st.subheader("Unusual spending radar")
    st.caption("Isolation Forest flags transactions that differ from common spending patterns.")
    features=pd.DataFrame({"amount":df.amount,"day_of_week":df.date.dt.dayofweek,"day_of_month":df.date.dt.day,
        "category_frequency":df.category.map(df.category.value_counts(normalize=True))})
    if len(df)>=10:
        detector=IsolationForest(contamination=.045,random_state=42).fit(features)
        df["flag"]=detector.predict(features); df["anomaly_score"]=-detector.score_samples(features)
        unusual=df[df.flag==-1].sort_values("anomaly_score",ascending=False)
    else: unusual=df.iloc[0:0].copy()
    a,b,c=st.columns(3)
    a.metric("Flagged transactions",len(unusual)); b.metric("Share flagged",f"{len(unusual)/max(1,len(df)):.1%}")
    c.metric("Flagged spend",rupees(unusual.amount.sum() if len(unusual) else 0))
    df["pattern"]=df.flag.map({1:"Typical",-1:"Unusual"}) if "flag" in df else "Typical"
    f=px.scatter(df,x="date",y="amount",color="pattern",color_discrete_map={"Typical":"#6fe0c8","Unusual":"#ff7f8a"},hover_data=["description","category"])
    st.plotly_chart(style(f,360),use_container_width=True)
    st.markdown("### Transactions to review")
    if len(unusual): st.dataframe(unusual[["date","description","category","amount","anomaly_score"]].head(30),use_container_width=True,hide_index=True)
    else: st.success("No unusual transactions were flagged.")
    st.info("An anomaly is a prompt for review, not proof of fraud.")

elif page=="Forecasting":
    st.subheader("End-of-month spending forecast")
    st.caption("Linear Regression projects cumulative current-month spend using daily transaction history.")
    today=pd.Timestamp.today().normalize(); first=today.replace(day=1)
    last=today.replace(day=calendar.monthrange(today.year,today.month)[1])
    now=df[df.date.between(first,today)]
    if now.date.dt.date.nunique()>=3:
        daily=now.groupby(now.date.dt.date).amount.sum().reset_index(); daily.columns=["day","spend"]
        daily["day_num"]=(pd.to_datetime(daily.day)-first).dt.days+1; daily=daily.sort_values("day_num")
        X=daily[["day_num"]]; y=daily.spend.cumsum(); reg=LinearRegression().fit(X,y)
        actual=float(y.iloc[-1]); predicted=max(float(reg.predict(pd.DataFrame({"day_num":[last.day]}))[0]),actual)
        pace=actual/max((today-first).days+1,1)*last.day
        a,b,c=st.columns(3); a.metric("Spent so far",rupees(actual)); b.metric("Projected month-end",rupees(predicted)); c.metric("Simple run-rate",rupees(pace))
        days=np.arange(1,last.day+1); fitted=np.maximum(reg.predict(pd.DataFrame({"day_num":days})),0)
        hist=daily.set_index("day_num").spend.cumsum(); fig=go.Figure()
        fig.add_trace(go.Scatter(x=hist.index,y=hist.values,name="Actual",mode="lines+markers",line=dict(color="#6fe0c8",width=3)))
        fig.add_trace(go.Scatter(x=days,y=fitted,name="Regression trend",mode="lines",line=dict(color="#f6b86b",width=3,dash="dash")))
        fig.update_layout(xaxis_title="Day of month",yaxis_title="Cumulative spend (₹)")
        st.plotly_chart(style(fig,380),use_container_width=True)
    else: st.warning("Add at least three current-month transaction days to generate a forecast.")
    st.markdown("### Historical monthly totals")
    m=df.assign(month=df.date.dt.to_period("M").astype(str)).groupby("month",as_index=False).amount.sum()
    st.dataframe(m.sort_values("month",ascending=False),use_container_width=True,hide_index=True)

elif page=="Subscriptions":
    st.subheader("Recurring payment detector")
    st.caption("Looks for repeated merchant charges at roughly monthly intervals with stable amounts.")
    recurring=[]
    for merchant,g in df.groupby(df.description.str.lower()):
        dates=sorted(g.date.dropna().unique())
        if len(dates)>=2:
            gaps=np.diff(pd.to_datetime(dates).values).astype("timedelta64[D]").astype(int)
            if 25<=float(np.median(gaps))<=35 and g.amount.std()/max(g.amount.mean(),1)<.18:
                recurring.append({"Merchant":g.description.iloc[0],"Typical charge (₹)":g.amount.median(),"Occurrences":len(g),
                    "Interval (days)":round(float(np.median(gaps)),1),"Estimated annual cost (₹)":g.amount.median()*12})
    if recurring:
        sub=pd.DataFrame(recurring).sort_values("Estimated annual cost (₹)",ascending=False)
        a,b=st.columns(2); a.metric("Likely subscriptions",len(sub)); b.metric("Estimated annual recurring cost",rupees(sub["Estimated annual cost (₹)"].sum()))
        st.plotly_chart(style(px.bar(sub,x="Merchant",y="Estimated annual cost (₹)",color="Estimated annual cost (₹)",color_continuous_scale=["#29455e","#f6b86b"]),320),use_container_width=True)
        st.dataframe(sub,use_container_width=True,hide_index=True)
    else: st.info("No recurring monthly payments detected. Include multiple months of transaction history.")
    st.markdown("<div class='insight'>Review unused services, duplicate plans and annual renewals before they are charged.</div>",unsafe_allow_html=True)

elif page=="Insights":
    st.subheader("Financial behaviour insights")
    left,right=st.columns(2)
    with left:
        tmp=df.copy(); tmp["day_type"]=np.where(tmp.date.dt.dayofweek>=5,"Weekend","Weekday")
        w=tmp.groupby("day_type",as_index=False).amount.mean()
        st.markdown("### Weekday vs weekend")
        st.plotly_chart(style(px.bar(w,x="day_type",y="amount",color="day_type",color_discrete_map={"Weekday":"#6fe0c8","Weekend":"#f6b86b"}),300),use_container_width=True)
    with right:
        p=df.groupby("payment_method",as_index=False).amount.sum()
        st.markdown("### Payment method mix")
        st.plotly_chart(style(px.pie(p,names="payment_method",values="amount",hole=.55,color_discrete_sequence=px.colors.qualitative.Pastel),300),use_container_width=True)
    st.markdown("### Category × month heatmap")
    heat=df.assign(month=df.date.dt.to_period("M").astype(str)).pivot_table(index="category",columns="month",values="amount",aggfunc="sum",fill_value=0)
    st.plotly_chart(style(px.imshow(heat,aspect="auto",color_continuous_scale="Tealgrn",labels=dict(x="Month",y="Category",color="Spend (₹)")),400),use_container_width=True)
    st.markdown("### Suggested actions")
    msgs=[f"Your largest spending category is {top}. Inspect its merchant breakdown for potential savings.",
          "Review recurring charges monthly and cancel services you no longer use.",
          "Use anomaly alerts to review unexpectedly high purchases."]
    if prev and current>prev: msgs.insert(1,f"Current-month spending is {((current/prev)-1):.0%} higher than the previous month.")
    for msg in msgs: st.markdown(f"<div class='insight'>💡 {msg}</div>",unsafe_allow_html=True)

st.divider()
st.markdown("<div style='text-align:center;color:#71839e;font-size:12px'>SPENDSENSE • AI FINANCIAL BEHAVIOUR INTELLIGENCE • DEMO / EDUCATIONAL USE</div>",unsafe_allow_html=True)
