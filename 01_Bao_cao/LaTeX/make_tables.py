import pandas as pd, numpy as np, sys
R='../../03_Ma_nguon/data-leakage-evaluation-reliability/results/'   # thư mục results của mã nguồn
OUT='tables/'  # thư mục bảng của báo cáo
ML={'logistic_regression':'LR','decision_tree':'DT','random_forest':'RF',
    'decision_tree_grown':'DT$^{g}$','random_forest_grown':'RF$^{g}$'}
def n(x,d=3,sign=False):
    if pd.isna(x): return '--'
    if round(x,d)==0: x=0.0
    s=f"{x:+.{d}f}" if sign else f"{x:.{d}f}"
    if sign and x==0: s=s.replace('+','')
    s=s.replace('-','\\textminus{}') if False else s
    return s.replace('.','{,}').replace('-','−')
def ms(m,s,d=3,sign=False): return f"{n(m,d,sign)} $\\pm$ {n(s,d)}"
LV={'-':'--','1:10':'1:10','1:1':'1:1','k=10':'$k=10$',
 'sens=0.3, fpr=0.1':'yếu','sens=0.6, fpr=0.05':'vừa','sens=0.9, fpr=0.01':'mạnh',
 'coverage=10%':'10\\%','coverage=30%':'30\\%','coverage=50%':'50\\%','coverage=80%':'80\\%',
 'low-card | V-label':'low / V-label','low-card | naive':'low / naive','high-card | V-label':'high / V-label','high-card | naive':'high / naive',
 'q=5%':'$q=5\\%$','q=10%':'$q=10\\%$','q=20%':'$q=20\\%$'}
def big(summ, metric, order, models, fname, sameV=False, d=3):
    s=summ[summ.metric==metric]
    lines=[]
    prev=None
    for sc,lv in order:
        for m in models:
            r=s[(s.scenario==sc)&(s.level==lv)&(s.model==m)]
            if r.empty: continue
            r=r.iloc[0]
            key=(sc,lv)
            lab=f"{sc} & {LV[lv]}" if key!=prev else " & "
            if key!=prev and prev is not None: lines.append('\\midrule')
            prev=key
            cells=[lab, ML[m], ms(r.control_V_mean,r.control_V_sd), ms(r.contam_eval_mean,r.contam_eval_sd),
                   ms(r.delta_contam_mean,r.delta_contam_sd,d,sign=True)]
            if sameV: cells.append(ms(r.delta_sameV_mean,r.delta_sameV_sd,d,sign=True))
            cells+= [n(r.contam_H_mean), ms(r.delta_clean_mean,r.delta_clean_sd,d,sign=True),
                     n(r.optimism_gap_mean,d,sign=True), f"{int(r.n_seeds_delta_contam_pos)}/5"]
            lines.append(' & '.join(cells)+' \\\\')
    open(OUT+fname,'w').write('\n'.join(lines)+'\n')

pre=pd.read_csv(R+'preprocessing/preprocessing_summary.csv')
fea=pd.read_csv(R+'feature/feature_summary.csv')
dup=pd.read_csv(R+'duplicate/duplicate_summary.csv')
M3=['logistic_regression','decision_tree','random_forest']
big(pre,'AP',[('P1','-'),('P2','-'),('P3','1:10'),('P3','1:1'),('P6','k=10')],M3,'pre_ap.tex',sameV=True,d=4)
big(pre,'ROC_AUC',[('P3','1:10'),('P3','1:1'),('P6','k=10')],M3,'pre_auc.tex',sameV=True)
FO=[('F2','sens=0.3, fpr=0.1'),('F2','sens=0.6, fpr=0.05'),('F2','sens=0.9, fpr=0.01'),
    ('F3','coverage=10%'),('F3','coverage=30%'),('F3','coverage=50%'),('F3','coverage=80%'),
    ('F4','low-card | V-label'),('F4','low-card | naive'),('F4','high-card | V-label'),('F4','high-card | naive')]
big(fea,'AP',FO,M3,'fea_ap.tex')
big(fea,'ROC_AUC',FO[7:],M3,'fea_auc_f4.tex')
DO=[('D1','-'),('U1','-'),('D3','q=5%'),('D3','q=10%'),('D3','q=20%')]
big(dup,'AP',DO,M3+['decision_tree_grown','random_forest_grown'],'dup_ap.tex',d=4)

# theory
pi=0.0491
def ap_mem(c,p=pi): return c+p*(1-c)+p*c*(1-p)*np.log(1+(1-c)/(c*p))
def ap_f2(s,f,p=pi):
    a=s*p; b=f*(1-p); ppv=a/(a+b); N1=(a+b)/p
    p0=(1-s)*p/((1-s)*p+(1-f)*(1-p)); A=p0*N1
    return s*ppv + p0*((1-s)+(s-A)*np.log((A+1-s)/A)), ppv
ft=fea[fea.metric=='AP']
rows=[]
for (s,f),lv in zip([(0.3,0.1),(0.6,0.05),(0.9,0.01)],[o[1] for o in FO[:3]]):
    th,ppv=ap_f2(s,f); g=ft[(ft.scenario=='F2')&(ft.level==lv)].set_index('model').contam_eval_mean
    rows.append(f"F2 & $s={n(s,1)},\\ f={n(f,2)}$ & {n(ppv,3)} & {n(th,3)} & {n(g['logistic_regression'])} & {n(g['decision_tree'])} & {n(g['random_forest'])} \\\\")
rows.append('\\midrule')
for c,lv in zip([0.1,0.3,0.5,0.8],[o[1] for o in FO[3:7]]):
    th=ap_mem(c); g=ft[(ft.scenario=='F3')&(ft.level==lv)].set_index('model').contam_eval_mean
    rows.append(f"F3 & $c={int(c*100)}\\%$ & -- & {n(th,3)} & {n(g['logistic_regression'])} & {n(g['decision_tree'])} & {n(g['random_forest'])} \\\\")
rows.append('\\midrule')
dt=dup[dup.metric=='AP']
for q,lv in zip([0.05,0.1,0.2],['q=5%','q=10%','q=20%']):
    th=ap_mem(q); g=dt[(dt.scenario=='D3')&(dt.level==lv)].set_index('model').contam_eval_mean
    rows.append(f"D3 & $q={int(q*100)}\\%$ & -- & {n(th,3)} & {n(g['logistic_regression'])} & {n(g['decision_tree'])} & {n(g['random_forest'])} \\\\")
c=319.6/10199; th=ap_mem(c); g=dt[(dt.scenario=='D1')].set_index('model').contam_eval_mean
rows.append(f"D1 & $c\\approx{n(c*100,1)}\\%$ & -- & {n(th,3)} & {n(g['logistic_regression'])} & {n(g['decision_tree'])} & {n(g['random_forest'])} \\\\")
open(OUT+'theory.tex','w').write('\n'.join(rows)+'\n')
print(open(OUT+'theory.tex').read())

# D3 subsets
d3=pd.read_csv(R+'duplicate/d3_subset_deltas.csv')
g=d3.groupby(['eval_set','level','model'])[['ΔAP','ΔROC_AUC','ΔRecall']].mean().reset_index()
lines=[]
for lv in ['q=5%','q=10%','q=20%']:
    for m in M3+['decision_tree_grown','random_forest_grown']:
        a=g[(g.level==lv)&(g.model==m)].set_index('eval_set')
        lab=LV[lv] if m=='logistic_regression' else ''
        lines.append(f"{lab} & {ML[m]} & {n(a.loc['V_leaked','ΔAP'],3,True)} & {n(a.loc['V_leaked','ΔROC_AUC'],3,True)} & {n(a.loc['V_rest','ΔAP'],4,True)} & {n(a.loc['V','ΔAP'],3,True)} \\\\")
    if lv!='q=20%': lines.append('\\midrule')
open(OUT+'d3_subset.tex','w').write('\n'.join(lines)+'\n')

# overview
ov=pd.read_csv(R+'summary/summary_overview_ap.csv'); oa=pd.read_csv(R+'summary/summary_overview_rocauc.csv')
lines=[];prev=None
for i,r in ov.iterrows():
    if r['Nhóm']!=prev and prev is not None: lines.append('\\midrule')
    prev=r['Nhóm']
    a=oa.iloc[i]
    nm=r['Kịch bản'].replace('%','\\%').replace('|','/')
    lines.append(f"{nm} & {n(r['Δ_contam Log'],4,True)} & {n(r['Δ_contam Dec'],4,True)} & {n(r['Δ_contam Ran'],4,True)} & {n(a['Δ_contam Log'],4,True)} & {n(a['Δ_contam Dec'],4,True)} & {n(a['Δ_contam Ran'],4,True)} & {n(r['Δ_clean (max |·|)'],4)} & {n(r['Gap max'],3,True)} \\\\")
open(OUT+'overview.tex','w').write('\n'.join(lines)+'\n')

# baseline control table (P1 control) AP, ROC, F1, Prec, Rec on V and H
lines=[]
for m in M3:
    rr=[ML[m]]
    for met in ['AP','ROC_AUC','F1','Precision','Recall']:
        r=pre[(pre.scenario=='P1')&(pre.model==m)&(pre.metric==met)].iloc[0]
        rr+= [ms(r.control_V_mean,r.control_V_sd), ]
    r=pre[(pre.scenario=='P1')&(pre.model==m)&(pre.metric=='AP')].iloc[0]
    rr.append(ms(r.control_H_mean,r.control_H_sd))
    r=pre[(pre.scenario=='P1')&(pre.model==m)&(pre.metric=='ROC_AUC')].iloc[0]
    rr.append(ms(r.control_H_mean,r.control_H_sd))
    lines.append(' & '.join(rr)+' \\\\')
open(OUT+'baseline.tex','w').write('\n'.join(lines)+'\n')
print(open(OUT+'baseline.tex').read())
