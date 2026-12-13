import json, pandas as pd
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import *
from reportlab.lib import colors
from reportlab.lib.utils import ImageReader
M=json.load(open('artifacts/metrics.json')); d=M['data']; c=M['clustering']; r=M['rules']; h=M['churn']
ins=json.load(open('artifacts/insights.json'))
S=getSampleStyleSheet(); S['BodyText'].leading=13.5; S['BodyText'].spaceAfter=4
cell=S['BodyText'].clone('cell',fontSize=8,leading=10,spaceAfter=0); NAVY=colors.HexColor('#14324a')
for n in ('Title','Heading1','Heading2'): S[n].textColor=NAVY
P=lambda t,s='BodyText':Paragraph(t,S[s]); E=[]
def H(t):E.append(P(t,'Heading1'))
def H2(t):E.append(P(t,'Heading2'))
def T(rows,w=None):
    rows=[[Paragraph(str(x).replace('&','&amp;'),cell) for x in r_] for r_ in rows]
    t=Table(rows,colWidths=w or [515/len(rows[0])]*len(rows[0]),repeatRows=1)
    t.setStyle(TableStyle([('GRID',(0,0),(-1,-1),.4,colors.grey),('BACKGROUND',(0,0),(-1,0),colors.HexColor('#dbe8f2')),('VALIGN',(0,0),(-1,-1),'TOP')])); E.extend([t,Spacer(1,8)])
def F(n,cap,w=500,mh=240):
    iw,ih=ImageReader(f'figures/{n}.png').getSize(); k=min(w/iw,mh/ih)
    E.append(KeepTogether([Image(f'figures/{n}.png',iw*k,ih*k),P(f'<i>{cap}</i>')]))
def csv(n):return pd.read_csv(f'artifacts/{n}.csv')
def df(x):
    x=x.copy()
    for col in x.select_dtypes('float'): x[col]=x[col].map(lambda v:'-' if pd.isna(v) else f'{v:,.3f}')
    return [list(x.columns)]+x.values.tolist()
E+= [P('Smart Retail &amp; Customer Intelligence System','Title'),P('AIE323 Data Mining, Final Project (Project 1). Alamein International University.')]
T([['Name','ID'],['Mohamed Ayman','23101454'],['Omar Abdou','23101430'],['Abdelrahman Hamed','23101420'],['Mohamed Sedeek','23101463'],['Loay Mohamed','23101442'],['Mazen Essam','23101447']],[250,100])
P_=E.append
P_(P('Deployment URL: ______________________ &nbsp;&nbsp; GitHub: ______________________'))
H('1. Dataset understanding')
P_(P(f"UCI Online Retail II (https://archive.ics.uci.edu/dataset/502/online+retail+ii): transactions of a UK online gift-ware retailer, {d['start']} to {d['end']}, {d['raw_rows']:,} rows. No target variable exists; the churn label is engineered."))
T([['Attribute','Type','Meaning'],['Invoice','categorical','C prefix = cancellation'],['StockCode','categorical','product code'],['Description','text','product name'],['Quantity','integer','units'],['InvoiceDate','datetime','time of sale'],['Price','float','unit price (£)'],['Customer ID','categorical','may be missing'],['Country','categorical','customer country']],[100,90,325])
H('2. Data preparation')
T(df(csv('cleaning_audit')),[380,135])
P_(P(f"Duplicates include the overlap between the two sheets. {d['cancel_invoice_rate']:.1%} of invoices are cancellations; {d['matched_cancellations']:,} original sales matched to a cancellation were also removed. Rows without Customer ID ({d['missing_id_share']:.1%} of raw) stay in sales and basket analysis but cannot be used for customer-level models. Large customers are genuine wholesalers, so outliers are not deleted; log1p and standardisation reduce their influence. Country needs no encoding because no model uses it as a feature."))
P_(P("<b>Leakage control:</b> the churn features use only data before a cut-off and the label comes from the following 90 days; scaling sits inside the model pipeline; tuning uses training folds only; the recommender is evaluated on baskets later than the ones used for mining."))
H('3. Exploratory data analysis')
P_(P(f"Revenue is £{d['revenue']:,.0f}; the UK provides {d['uk_share']:.0%}. {d['repeat_rate']:.0%} of identified customers are repeat buyers and the top 20% provide {d['top20_share']:.0%} of identified revenue. Nineteen figures with interpretations are in the notebook; key ones follow."))
for n,cap in [('01_monthly_revenue','Revenue peaks each autumn (gift season); December 2011 is partial.'),('03_countries','EIRE, Netherlands, Germany and France lead export revenue.'),('04_aov_country','Several export markets place far larger orders than the UK, typical of wholesale.'),('06_top_revenue','Revenue leaders differ from unit leaders, so stock planning needs both views.'),('08_pareto',f"About {d['pareto_pct_products']:.0%} of products give 80% of revenue."),('09_heatmap','Orders concentrate on weekdays around midday; Saturday is almost empty.'),('10_rfm_dist','RFM is heavily skewed; log transform makes it usable for distance-based clustering.'),('11_corr','Frequency and Monetary are strongly related; Recency is negatively related to both.')]: F(n,cap,mh=200)
H('4. Feature engineering and selection')
P_(P("Customer features: Recency, Frequency, Monetary, average order value, unique products, tenure, average gap between orders, items per order. Comparison with K-Means (k=4):"))
T(df(csv('feature_sets')),[380,135])
P_(P("Plain RFM clearly beats the 8-feature and PCA versions; capping gives only a marginal change, so uncapped RFM is used."))
H('5. Customer segmentation')
P_(P("Three approaches: a quantile-score RFM baseline, K-Means, and agglomerative clustering (Ward, average, complete linkage), tried for k = 2 to 8 with silhouette, Davies-Bouldin, Calinski-Harabasz and elbow."))
e=csv('cluster_eval'); T(df(e[e.k==4].drop(columns=['inertia','k'])))
F('13_cluster_eval','Cluster metrics across k.')
P_(P(f"k=2 has the highest K-Means silhouette ({c['sil_k2']:.3f}) but gives only two groups. k=4 is chosen near the elbow for actionability. Silhouette at k=4: K-Means {c['sil_kmeans']:.3f}, Ward {c['sil_hier']:.3f}, baseline {c['sil_baseline']:.3f}; stability across seeds (ARI) {c['stability']:.3f}; agreement with Ward {c['ari']:.2f}. The moderate values mean segments overlap. A high average-linkage score can come from very unbalanced clusters (see the 'smallest' column)."))
T(df(csv('segments')))
H('6. Association rules and recommendation')
T(df(csv('algo_compare')))
P_(P("Apriori and FP-Growth return identical itemsets and rules. In this mlxtend implementation and data size, Apriori (low-memory mode) was faster; FP-Growth's usual advantage is not guaranteed."))
x=csv('rules').head(6); T(df(x),[190,165,50,60,50])
P_(P(f"The recommender was tuned and tested on {r['test_baskets']:,} baskets after 1 Sep 2011 (rules mined only before that date): hit-rate@5 {r['hit']:.3f} against {r['hit_base']:.3f} for the popularity baseline. The absolute value is still low, and the support was chosen on these same test baskets, so treat it as slightly optimistic."))
T(df(csv('recommender_eval')),[200,70,90,85,70])
H('7. Churn-risk classification (extension)')
P_(P(f"Label: no purchase in the next 90 days. Train cut-off 10 Jun 2011 ({h['n_train']:,} customers, churn {h['train_rate']:.0%}); test cut-off 10 Sep 2011 ({h['n_test']:,}, churn {h['test_rate']:.0%}). Hyperparameters by 5-fold grid search on training data. The two snapshots share customers but their outcome windows do not overlap."))
x=csv('classifier_eval').drop(columns='params'); T(df(x))
F('18_churn_eval',f"{h['best']} selected by cross-validation.")
P_(P(f"Recall is {h['recall']:.0%} and precision {h['precision']:.0%}: the model over-predicts churn in the Christmas season because the churn rate fell from the training period. Recency dominates permutation importance; a 4-feature model ({', '.join(h['selected'])}) reaches AUC {h['auc_selected']:.3f}, so the other features add very little. Models are close to each other."))
F('19_importance','Permutation importance.',mh=180)
H('8. Actionable insights')
for i,t in enumerate(ins,1): P_(P(f"{i}. {t}"))
H('9. Deployment')
P_(P("Streamlit app with sales analytics, customer segments (single and CSV batch), recommendations, churn risk, What-If simulator, AI assistant and model comparison. It loads the models and rules produced by the notebook and uses the same preprocessing. Input checks handle missing columns, non-numeric and negative values."))
H('10. Bonus features')
H2('Smart assistant')
P_(P("Intent detection (English and Arabic), then a query on the real artifacts, then an answer with its evidence table. With a Gemini API key the model rephrases only that evidence; language-model output should still be checked against the table. Verified examples (automated test):"))
T([['Question','Answer checked against'],['What are the best selling products?','products table: top item by units'],['Describe the customer segments','segments table: Champions count'],['What is bought with green regency teacup?','association rules: teacup recommended'],['ما هي دقة موديل التسرب؟ (churn accuracy, Arabic)','metrics file: test ROC-AUC']] if False else [['Question','Answer checked against'],['What are the best selling products?','products table: top item by units'],['Describe the customer segments','segments table: Champions count'],['What is bought with green regency teacup?','association rules: teacup recommended'],['Churn model accuracy (asked in Arabic)','metrics file: test ROC-AUC']])
H2('What-If analysis')
T([['Scenario','Original → modified','Reading'],['Customer 12356: Recency 23 → 300 days','Champions, churn risk 34% → At-Risk Regulars, 81%','Long inactivity raises estimated risk'],['Minimum support 0.02 → 0.015 (confidence 0.3)','101 → 255 rules; 325 → 595 itemsets','Lower support admits rarer patterns'],['Minimum confidence 0.3 → 0.6 (support 0.02)','101 → 16 rules','Stricter rules, less coverage'],['Clusters 4 → 6 (K-Means)','silhouette 0.365 → 0.333','More clusters, weaker separation']],[180,190,145])
P_(P("These show how models respond to inputs; they do not establish causation."))
H('11. Limitations and future work')
T([['Priority / limitation','Improvement and implementation','Why / benefit','How to test'],
['1. Rules ignore order, time, price; hit-rate is low','Item-item collaborative filtering and a sequential model, blended with rules','More relevant and personal suggestions','Hit-rate@5, NDCG@5 on a separate later period, then A/B test'],
['2. Data from 2009-2011, one mainly-UK retailer','Monthly retraining pipeline with drift monitoring (PSI)','Keeps patterns current','Rolling-origin backtest; alert if PSI > 0.2'],
['3. Churn proxy, seasonality shift','BG/NBD or survival model, season features, several cut-offs, probability calibration','Better ranking and fewer false alarms','PR-AUC, Brier score, calibration curve'],
['4. Moderate silhouette; k is a business choice','GMM or HDBSCAN; add return-behaviour features','Better separated segments','Silhouette, stability ARI, campaign response'],
['5. Assistant covers fixed question types','LLM function calling over the same query functions','Handles free-form questions','Accuracy on 50+ bilingual questions']],[125,155,105,130])
SimpleDocTemplate('report/Project_Report.pdf',pagesize=A4,leftMargin=40,rightMargin=40,topMargin=40,bottomMargin=40).build(E)
