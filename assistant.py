"""Smart Data Mining Assistant (English + Arabic).

Every number comes from the project artifacts: an intent is detected, the matching query runs on the real
results, and the answer is built from that evidence. If a Gemini API key is configured, the language model
only rephrases the retrieved evidence (and helps with unclear questions); without a key it works offline.
"""
import difflib
import json
import re
import urllib.request

import core

def _norm(text):
    text = text.lower().strip()
    text = re.sub("[أإآ]", "ا", text).replace("ة", "ه").replace("ى", "ي")
    return re.sub(r"[\u064b-\u0652]", "", text)

# order matters: the first matching intent wins
INTENTS = [
    ("recommend", r"recommend|bought with|goes with|frequently bought|suggest|رشح|اقترح|ترشيح|بيتشري مع|يشتري مع|توصي"),
    ("customer", r"customer\s*#?\s*\d{5}|عميل\s*(رقم)?\s*\d{5}|\b1[2-8]\d{3}\b"),
    ("churn", r"churn|accura|auc|model perf|تسرب|دقه|الموديل|النموذج|هيسيب"),
    ("cluster_quality", r"silhouette|cluster quality|hierarch|k-?means|how many clusters|عدد الكلاستر|جوده"),
    ("segments", r"segment|champion|hibernat|at.?risk|vip|شرايح|شريحه|فئات|تقسيم|العملاء المميزين|افضل العملاء"),
    ("rules", r"rule|lift|confidence|apriori|fp.?growth|association|basket|قواعد|الارتباط|السله"),
    ("least", r"least|worst|slow|lowest sell|اقل (المنتجات|مبيعا)|الاقل|اسوا"),
    ("best", r"best|top (selling )?product|most (sold|popular)|اكثر المنتجات|اكتر المنتجات|افضل المنتجات|الاكثر|اكتر منتج|احسن المنتجات"),
    ("country", r"countr|uk\b|germany|france|netherlands|eire|دوله|دول|بلد"),
    ("trend", r"month|trend|peak|season|when|busiest|hour|day|شهر|ذروه|موسم|امتي|وقت|ساعه|يوم"),
    ("insights", r"insight|advice|what should|action|نصيحه|توصيات|نعمل ايه|استنتاج"),
    ("data", r"data|rows|how many|clean|cancel|revenue|sales|customers|products|داتا|بيانات|كام|ايرادات|مبيعات|تنضيف|عملاء"),
]

def detect(question):
    q = _norm(question)
    for name, pattern in INTENTS:
        if re.search(_norm(pattern) if name != "customer" else pattern, q):
            return name
    return None

def find_product(D, question):
    names = D["items"].Description.tolist()
    text = re.sub(r"[^a-z0-9' ]", " ", question.lower())
    text = re.sub(r"\b(what|is|are|bought|with|recommend|for|the|a|frequently|goes|suggest|products?|to|of|someone|who|buys|together)\b", " ", text)
    words = [w for w in text.split() if len(w) > 2]
    if not words:
        return None
    sold = D["products"].set_index("Description").orders
    hits = [n for n in names if all(w in n.lower() for w in words)]
    if hits:
        return max(hits, key=lambda n: sold.get(n, 0))
    close = difflib.get_close_matches(" ".join(words).upper(), names, n=1, cutoff=0.55)
    return close[0] if close else None

def retrieve(D, question):
    """Return (intent, answer_en, answer_ar, evidence_table_or_None)."""
    intent, m = detect(question), D["metrics"]
    d, table = m["data"], None
    if intent == "recommend":
        product = find_product(D, question)
        if not product:
            return intent, "Please name a product in English, e.g. 'What is bought with green regency teacup?'", "اكتب اسم المنتج بالإنجليزي، مثال: رشح مع green regency teacup", None
        table = core.recommend(D, [product])
        top = table.iloc[0]
        items = ", ".join(table["product"].head(3))
        note = f"confidence {top.confidence:.0%}, lift {top.lift:.1f}" if top.source == "association rule" else "no rule found, popular items shown"
        note_ar = f"الثقة {top.confidence:.0%} والـlift {top.lift:.1f}" if top.source == "association rule" else "لا توجد قاعدة، هذه المنتجات الأكثر شعبية"
        return intent, f"With {product}, recommend: {items} ({note}).", f"مع {product} نرشح: {items} ({note_ar}).", table
    if intent == "customer":
        cid = int(re.search(r"\d{5}", question).group())
        row = D["customers"][D["customers"]["Customer ID"] == cid]
        if row.empty:
            return intent, f"Customer {cid} is not in the data.", f"العميل {cid} غير موجود في البيانات.", None
        r = row.iloc[0]
        p = core.churn_probability(D, row[D["churn"]["features"]])
        return intent, (f"Customer {cid}: {r.Segment}; last purchase {r.Recency:.0f} days before the data ends, {r.Frequency:.0f} orders, £{r.Monetary:,.0f}. Model estimate of no purchase in the next 90 days: {p:.0%}. Action: {core.ACTIONS[r.Segment]}"), (
            f"العميل {cid}: شريحة {r.Segment}، آخر شراء قبل {r.Recency:.0f} يوم من نهاية البيانات، {r.Frequency:.0f} طلب، £{r.Monetary:,.0f}. تقدير الموديل لعدم الشراء خلال 90 يوم: {p:.0%}."), row
    if intent == "churn":
        c = m["churn"]
        return intent, (f"Best churn model: {c['best']} (chosen by cross-validation). Test ROC-AUC {c['test_auc']:.3f}, F1 {c['f1']:.3f}, accuracy {c['accuracy']:.1%}, recall {c['recall']:.1%}, precision {c['precision']:.1%}. Most important feature: {c['top_feature']}."), (
            f"أفضل موديل لتوقع التسرب: {c['best']}. ROC-AUC = {c['test_auc']:.3f} و F1 = {c['f1']:.3f} والدقة {c['accuracy']:.1%}. أهم عامل: {c['top_feature']}."), D["classifier_eval"].drop(columns="params")
    if intent == "cluster_quality":
        c = m["clustering"]
        return intent, (f"k={c['k']} was chosen. Silhouette: K-Means {c['sil_kmeans']:.3f}, Hierarchical (Ward) {c['sil_hier']:.3f}, rule-based baseline {c['sil_baseline']:.3f}. k=2 scores higher ({c['sil_k2']:.3f}) but is less actionable."), (
            f"اخترنا k={c['k']}. معامل Silhouette: ‏K-Means {c['sil_kmeans']:.3f}، Hierarchical {c['sil_hier']:.3f}، الـbaseline {c['sil_baseline']:.3f}. قيمة k=2 أعلى ({c['sil_k2']:.3f}) لكنها أقل فائدة عملياً."), D["cluster_eval"].query("k == 4")
    if intent == "segments":
        s = D["segments"]
        en = "; ".join(f"{r.Segment}: {r.customers:,} customers, {r.revenue_share:.0%} of revenue" for r in s.itertuples())
        ar = "؛ ".join(f"{r.Segment}: {r.customers:,} عميل، {r.revenue_share:.0%} من الإيرادات" for r in s.itertuples())
        return intent, f"Customer segments — {en}.", f"شرائح العملاء: {ar}.", s
    if intent == "rules":
        t = D["rules"].head(5)
        r = t.iloc[0]
        return intent, (f"{len(D['rules']):,} rules (min support {m['rules']['min_support']}, confidence {m['rules']['min_conf']}). Highest lift: {r.antecedent} → {r.consequent} (confidence {r.confidence:.0%}, lift {r.lift:.1f})."), (
            f"لدينا {len(D['rules']):,} قاعدة. أعلى lift: ‏{r.antecedent} ← {r.consequent} (الثقة {r.confidence:.0%}، lift {r.lift:.1f})."), t
    if intent == "least":
        t = D["least_products"].head(5)
        names = ", ".join(t.Description)
        return intent, f"Slowest sellers (listed over a year): {names}.", f"أقل المنتجات مبيعاً (معروضة من أكثر من سنة): {names}.", t
    if intent == "best":
        by = "revenue" if re.search("revenue|money|ايراد|فلوس|قيمه", _norm(question)) else "units"
        t = D["products"].nlargest(5, by)[["Description", "units", "revenue"]]
        names = ", ".join(f"{r.Description} ({getattr(r, by):,.0f})" for r in t.itertuples())
        return intent, f"Top products by {by}: {names}.", f"أفضل المنتجات حسب {'الإيرادات' if by == 'revenue' else 'الكمية'}: {names}.", t
    if intent == "country":
        c = D["country"]
        named = [x for x in c.Country if x.lower() in question.lower()]
        if named:
            r = c[c.Country == named[0]].iloc[0]
            return intent, f"{r.Country}: £{r.revenue:,.0f} revenue, {r.orders:,} orders, average order £{r.avg_order:,.0f}.", f"{r.Country}: إيرادات £{r.revenue:,.0f}، عدد الطلبات {r.orders:,}، متوسط الطلب £{r.avg_order:,.0f}.", c[c.Country == named[0]]
        t = c.head(5)
        names = ", ".join(f"{r.Country} £{r.revenue:,.0f}" for r in t.itertuples())
        return intent, f"The UK holds {d['uk_share']:.0%} of revenue. Top countries: {names}.", f"المملكة المتحدة تمثل {d['uk_share']:.0%} من الإيرادات. أعلى الدول: {names}.", t
    if intent == "trend":
        t = D["monthly"]
        p = t[t.Month < "2011-12"].nlargest(1, "revenue").iloc[0]
        return intent, f"Peak month: {p.Month} (£{p.revenue:,.0f}). Busiest day: {d['best_day']}; busiest hour: {d['best_hour']}:00.", f"أعلى شهر: {p.Month} (£{p.revenue:,.0f}). أكثر يوم: {d['best_day']} وأكثر ساعة: {d['best_hour']}:00.", t
    if intent == "insights":
        return intent, "Key actions:\n- " + "\n- ".join(D["insights"]), "أهم التوصيات (بالإنجليزي كما في التقرير):\n- " + "\n- ".join(D["insights"]), None
    if intent == "data":
        return intent, (f"{d['raw_rows']:,} raw rows → {d['clean_rows']:,} clean sales rows ({d['start']} to {d['end']}): {d['customers']:,} identified customers, {d['invoices']:,} invoices, {d['products']:,} products, {d['countries']} countries, £{d['revenue']:,.0f} revenue."), (
            f"{d['raw_rows']:,} صف خام ← {d['clean_rows']:,} صف مبيعات نظيف: {d['customers']:,} عميل، {d['invoices']:,} فاتورة، {d['products']:,} منتج، {d['countries']} دولة، إيرادات £{d['revenue']:,.0f}."), D["cleaning_audit"]
    return None, ("I can answer about: data and cleaning, sales trends, countries, best/least sellers, customer segments, a customer ID, churn model, clustering quality, association rules and product recommendations."), (
        "أقدر أجاوب عن: البيانات وتنضيفها، اتجاه المبيعات، الدول، أكثر وأقل المنتجات، شرائح العملاء، رقم عميل، موديل التسرب، جودة التقسيم، قواعد الارتباط، وترشيح المنتجات."), None

def _gemini(question, evidence, key, model):
    prompt = ("You are a retail data-mining assistant. Answer in the language of the question using ONLY the "
              "evidence. Never invent numbers or products. If the evidence does not answer it, say so.\n"
              f"QUESTION: {question}\nEVIDENCE: {evidence}")
    req = urllib.request.Request(
        f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
        data=json.dumps({"contents": [{"parts": [{"text": prompt}]}]}).encode(),
        headers={"Content-Type": "application/json", "x-goog-api-key": key})
    with urllib.request.urlopen(req, timeout=20) as r:
        return json.load(r)["candidates"][0]["content"]["parts"][0]["text"]

def answer(D, question, api_key=None, model="gemini-flash-lite-latest"):
    question = question[:500]
    intent, en, ar, table = retrieve(D, question)
    text = ar if re.search(r"[\u0600-\u06ff]", question) else en
    mode = "offline (computed from project results)"
    if api_key:
        evidence = en if intent else json.dumps(dict(metrics=D["metrics"], segments=D["segments"].to_dict("records"), insights=D["insights"]))
        if table is not None:
            evidence += "\n" + table.head(10).to_csv(index=False)
        try:
            text, mode = _gemini(question, evidence, api_key, model), "Gemini, grounded on project results"
        except Exception:
            mode = "offline (Gemini unavailable)"
    return dict(intent=intent, text=text, table=table, mode=mode)
