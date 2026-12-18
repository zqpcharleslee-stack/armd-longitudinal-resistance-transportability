"""Build editable G5 supplementary tables and figures from aggregate outputs."""
import csv,re,argparse
from pathlib import Path
from docx import Document
from docx.shared import Inches,Pt,RGBColor
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.enum.section import WD_ORIENT
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
def el(name,**attrs):
 x=OxmlElement('w:'+name)
 for a,b in attrs.items():x.set(qn('w:'+a),str(b))
 return x
def text(p,x,sz=11,bold=False,clr='000000'):
 for i,a in enumerate(re.split(r'((?<=1 \+ )x(?=\))|P\. aeruginosa|E\. coli|K\. pneumoniae|(?<=Holm )P\b|(?<=Holm\n)P\b|\bP(?=\s*(?:[/=<>]|values?\b)))',x)):
  for piece in re.split('(†)',a):
   if not piece:continue
   r=p.add_run(piece);r.bold=bold;r.italic=i%2==1;r.font.name='Times New Roman';r.font.size=Pt(sz);r.font.color.rgb=RGBColor.from_string(clr)
   if piece=='†':r.font.superscript=True
def doc(title,wide=True):
 d=Document();sec=d.sections[0]
 if wide:sec.orientation=WD_ORIENT.LANDSCAPE
 sec.page_width=Inches(11 if wide else 8.5);sec.page_height=Inches(8.5 if wide else 11)
 sec.left_margin=sec.right_margin=Inches(.63 if wide else .75)
 sec.top_margin=Inches(.58 if wide else .73);sec.bottom_margin=Inches(.59 if wide else .7)
 sec.footer_distance=Inches(.28);p=sec.footer.paragraphs[0];p.alignment=2
 text(p,title+'     /     ',9,False,'000000')
 p._p.append(el('fldSimple',instr='PAGE'))
 d.core_properties.title=title;d.core_properties.author=''
 return d
def para(d,t,sz=11,b=False,br=False,sp=5,color='000000'):
 p=d.add_paragraph();q=p.paragraph_format;q.space_before=Pt(0);q.space_after=Pt(sp);q.line_spacing=1.06;q.page_break_before=br
 if b:q.keep_with_next=True;qpr=p._p.get_or_add_pPr();qpr.append(el('outlineLvl',val='0'))
 text(p,t,sz,b,color);return p
def table(d,headers,rows,widths,sz=10,pad=3,step=4,left=(0,),width=9.71):
 t=d.add_table(rows=0,cols=len(headers));t.autofit=False;t.alignment=1
 sizes=[Inches(width*w/sum(widths)) for w in widths]
 for i,w in enumerate(sizes):t.columns[i].width=w
 b=el('tblBorders')
 for side in ('top','left','bottom','right','insideH','insideV'):
  b.append(el(side,val='single' if side in ('top','bottom') else 'nil',sz=12,color='000000'))
 t._tbl.tblPr.append(b)
 mar=el('tblCellMar')
 for a in ['left','right']:mar.append(el(a,w=52,type='dxa'))
 t._tbl.tblPr.append(mar)
 for k,row in enumerate([headers]+rows):
  assert len(row)==len(headers)
  r=t.add_row();pr=r._tr.get_or_add_trPr();pr.append(el('cantSplit'))
  if k==0:pr.append(el('tblHeader'))
  for j,(v,c) in enumerate(zip(row,r.cells)):
   c.width=sizes[j];c.vertical_alignment=WD_CELL_VERTICAL_ALIGNMENT.CENTER
   props=c._tc.get_or_add_tcPr()
   if k<2:
    border=el('tcBorders')
    border.append(el('bottom' if k==0 else 'top',val='single',sz=8,color='000000'))
    props.append(border)
   props.append(el('shd',val='clear',color='auto',fill='FFFFFF'))
   p=c.paragraphs[0];p.alignment=0 if j in left else 1
   q=p.paragraph_format;q.space_before=q.space_after=Pt(pad);q.line_spacing=1.0
   text(p,str(v),sz,k==0 or (j==0 and k>0 and step==1))
 return t
def head(title,summary):
 para(d,title,15,True,len(d.paragraphs)>0,5)
 para(d,summary,11,False,False,8,'000000')
def note(t):
 p=para(d,t,10,sp=0);p.paragraph_format.space_before=Pt(4)
 p.alignment=WD_ALIGN_PARAGRAPH.LEFT
 p.paragraph_format.line_spacing=1.0
def read(key):
 f=next(args.tables.glob('table_'+key+'*.csv')) if key!='G5' else args.tables/'Table_S8.csv'
 with f.open(encoding='utf-8-sig') as fp:return list(csv.DictReader(fp))
def site(r):return r['health_system'].split()[0]
drugs=['ceftriaxone','ciprofloxacin','levofloxacin','piperacillin_tazobactam']
names=['Ceftriaxone','Ciprofloxacin','Levofloxacin','Piperacillin–tazobactam']
ab=['CRO','CIP','LVX','TZP']
sites=['MGB','UTSW','Stanford','ECUH']
def ordered(rows):return sorted(rows,key=lambda r:(drugs.index(r['antibiotic']),sites.index(site(r))))
def ident(r):return [ab[drugs.index(r['antibiotic'])],site(r)]
def n(x):return f'{int(x):,}'
def num(x,k=4,sign=False):return format(float(x),('+' if sign else '')+f'.{k}f').replace('-','−')
def ci(r,key,add='_ci',sign=True):
 return num(r[key],4,sign)+' ('+num(r[key+add+'_lo'])+', '+num(r[key+add+'_hi'])+')'
def pa(x):
 if x in ['','nan']:return '—'
 return '<0.001' if float(x)<.001 else num(x,3)
def probs(r,key):
 return pa(r[key+'_p'])+' / '+pa(r[key+'_p_holm12'])
def askey(r):return r['antibiotic'],site(r)
def run():
 global d
 d=doc('Antimicrobial resistance history   /   Supplementary material')
 head('Table S1. Data sources and harmonization across four US health systems','MGB supplied the development data. We evaluated frozen models at the other three systems. Percentages below describe source orders unless indicated.')
 raw=read('s0_variable_alignment')
 def fields(prefix):
  record,=[r for r in raw if r['variable_or_property'].startswith(prefix)]
  return list(record.values())[2:6]
 spans=[re.findall(r'\d{4}-\d{4}',x.replace('–','-')) for x in fields('Official clinical span')]
 abx=[v.split(' / ') for v in fields('Prior 90d systemic Abx')]
 rows=[
 ['Study years']+[v[0].replace('-','–') for v in spans],
 ['De-identified years in source data']+[v[1].replace('-','–') for v in spans],
 ['Day calculation','Completed days','Calendar days','Completed days','Nearest whole day'],
 ['Prior resistance to CRO, CIP or LVX','Curated records','Curated records','Curated and cohort records','Curated records'],
 ['Prior resistance to TZP','Curated records','Cohort cultures','Cohort cultures','Cohort cultures'],
 ['Prior report time verified','Curated resistance only','No','No','No'],
 ['Hospital setting','Inpatient or other','Inpatient or ICU','Inpatient or ICU','Inpatient or ICU'],
 ['Prior antibiotics, any (%)']+[v[0] for v in abx],
 ['Prior TZP exposure (%)']+['Unavailable' if 'absent' in v[-1] else v[-1] for v in abx],
 ['Any recorded procedure (%)']+[v.split(' / ')[0] for v in fields('Prior 90d procedures')],
 ['Nursing home visit (%)']+[v.split('%')[0] for v in fields('Prior 0-90d')],
 ['Area Deprivation Index missing (%)']+[v.split('(')[1].split('%')[0] for v in fields('Within-state ADI rank')],
 ['Median observable history, days']+[v.split(' / ')[1].rstrip('d') for v in fields('EHR active lookback')]]
 table(d,['Feature']+sites,rows,[2.72,1.98,1.55,1.95,1.65],10.5,4,1)
 note('MGB, Mass General Brigham. UTSW, UT Southwestern Medical Center. Stanford, Stanford Health Care. ECUH, ECU Health. ICU, intensive care unit. Drug abbreviations throughout are CRO, ceftriaxone, CIP, ciprofloxacin, LVX, levofloxacin, and TZP, piperacillin–tazobactam.')
 note('Study years refer to clinical activity. De-identified dates preserve intervals within patients. Day calculations apply to reconstructed intervals. At ECUH, we retained supplied resistance offsets and required a gap of more than one day to classify tests as later than a curated resistance record. Table S7 examines calendar days instead. The MGB hospital category includes observation, psychiatric inpatient care and day surgery.')
 note('Antibiotics and procedures refer to days 1–90 before ordering. Visits include the index date because times were unavailable. Absent TZP medication records at ECUH were coded as zero. Missing deprivation scores were imputed using the development median with a missingness indicator.')
 head('Table S2. Selection of positive cultures with prior resistance','Starting from positive cultures with a measured result for the drug, the three exclusion columns and eligible orders partition the tested orders in each row.')
 rows=[]
 for r in ordered(read('s0f')):
  rows.append(ident(r)+[n(r[k]) for k in ['N_positive_orders','N_positive_with_target_AST','N_no_recorded_prior_R','N_excl_0_14d_or_not_vis','N_gt_730d_prior_R','N_eval_15_730d','n_patients_eval']]+[r['eval_inpatient_pct'],r['eval_urine_pct']])
 table(d,['Drug','System','Positive\norders','Tested\norders','No prior\nR','Too recent /\nunavailable','R only\n>730 d','Eligible\norders','Unique\npatients','Hospital\n%','Urine\n%'],rows,[.55,.87,.96,.92,.91,1.05,.82,.84,.8,.75,.65],10.5,4.2,4,(0,1))
 note('R denotes recorded resistance to the specified drug. Orders with only recent (0–14 days) or unavailable records did not qualify. A qualifying record fell 15–730 days before the index order. At MGB, curated resistance also required a report before the index order.')
 note('Positive orders repeat across drugs within a system. Eligible orders and patient counts are drug-specific. Each patient may contribute multiple orders. Hospital and urine percentages refer to eligible orders. Figure S1 shows how the unit changes from orders to order–drug pairs.')
 head('Table S3. Testing history and organism composition of eligible orders','The four history columns partition eligible orders by the availability and result of a subsequent same-drug test. The final columns describe selected organisms in the index culture.')
 g={askey(r):r for r in read('s0g')}
 rows=[]
 for r in ordered(read('s0b')):
  a=g[askey(r)]
  assert int(r['n_missing_latest_AST_label'])==0
  cols=['n_no_intervening_AST_coded_LatestR','n_Latest_R_with_intervening','n_Latest_I','n_Latest_S']
  assert sum(int(r[k]) for k in cols)==int(r['N_orders_15_730d'])
  rows.append(ident(r)+[n(r['N_orders_15_730d'])]+[n(r[k])+' ('+num(100*int(r[k])/int(r['N_orders_15_730d']),1)+')' for k in cols]+[a[k] for k in ['pct_E_coli','pct_K_pneumoniae','pct_P_aeruginosa']])
 table(d,['Drug','System','Orders','No later test\nn (%)','Later R\nn (%)','Later I\nn (%)','Later S\nn (%)','E. coli\n%','K. pneumoniae\n%','P. aeruginosa\n%'],rows,[.5,.76,.61,1.14,1.14,.93,1.14,.61,1.1,.95],10,4,4,(0,1))
 note('The most recent eligible result remains resistant (R) without a subsequent qualifying test. For tested orders, the latest eligible result is R, intermediate (I), or susceptible (S). Tests within 15 days of ordering do not count. No eligible order lacked a latest label. Percentages may differ from 100 because of rounding.')
 note('Organisms describe the composition of the study population. Neither the prior nor the current organism was a model input. The prior and current specimens could differ. Table S8 examines the external orders in the later S column.')


 pb=ordered(read('main_zerorefit_pathB'));fw=ordered(read('main_zerorefit_strong'))
 assert list(map(askey,pb))==list(map(askey,fw))
 for a,rs,tag,base,h,desc in [('A',pb,'PathB','M_Recent','M2_Full','Primary comparison'),('B',fw,'Strong','StrongBase','StrongFull','Fixed-window comparison')]:
  head('Table S4'+(' (continued)' if a=='B' else '')+'. Predictive performance before local updating   /   '+a+'. '+desc,'MGB estimates use patient-grouped cross-validation. The three external systems use the same fitted MGB models without local refitting.')
  rows=[]
  for r in rs:
   z=tag+'_dAUROC';v=tag+'_dBrier'
   rows.append(ident(r)+[ci(r,base+'_auroc','',False).replace(' (','\n('),ci(r,h+'_auroc','',False).replace(' (','\n('),ci(r,z).replace(' (','\n('),probs(r,z),ci(r,v).replace(' (','\n('),probs(r,v)])
  table(d,['Drug','System','Comparator AUROC\n(95% CI)','History AUROC\n(95% CI)','ΔAUROC\n(95% CI)','P / Holm P','ΔBrier score\n(95% CI)','P / Holm P'],rows,[.5,.76,1.38,1.38,1.46,1.16,1.56,1.16],9.5,.62,4,(0,1))
  note('AUROC, area under the receiver operating characteristic curve. Differences use history minus comparator. Positive ΔAUROC and negative ΔBrier favor history. Intervals use 10,000 patient-clustered resamples. Holm adjustment covers 12 external pairs per comparison and metric. A dash marks internal estimates outside that family.')
 head('Table S4 (continued). Absolute calibration and error of the history models','C. Both history models used the same orders. Events and denominators apply to both models.')
 rows=[]
 for r,g in zip(pb,fw):
  rows.append(ident(r)+[n(r['n_events_RI'])+' / '+n(r['N_orders'])]+[ci(r,'M2_Full_'+k,'',False).replace(' (','\n(') for k in ['brier','citl','cal_slope']]+[num(r['M2_Full_ece_10q'])]+[num(g['StrongFull_'+k]) for k in ['citl','cal_slope','ece_10q']])
 table(d,['Drug','System','Events / orders','Primary Brier\n(95% CI)','Primary CITL\n(95% CI)','Primary slope\n(95% CI)','Primary\nECE','Fixed\nCITL','Fixed\nslope','Fixed\nECE'],rows,[.49,.77,1.22,1.35,1.55,1.39,.62,.7,.64,.59],9.5,.5,4,(0,1))
 note('CITL, calibration-in-the-large (ideal 0). A calibration slope of 1 is ideal. ECE is the mean absolute difference between observed and predicted proportions across ten risk groups, weighted by group size. Events are orders with an intermediate or resistant isolate. MGB estimates are out of fold.')
 rc=read('s1b')
 for step,desc in [(1,'Intercept only'),(2,'Intercept and slope')]:
  head('Table S5'+(' (continued)' if step==2 else '')+'. Local recalibration   /   '+('A' if step==1 else 'B')+'. '+desc,'Updated models were assessed in held-out patients at each external system. Each update used four of five patient folds.')
  rows=[]
  for r in ordered([x for x in rc if x['recal_stage'].startswith('Recal_Step'+str(step))]):
   rows.append(ident(r)+['Primary' if r['model_family']=='PathB' else 'Fixed',num(r['Base_auroc']),num(r['Full_auroc']),ci(r,'dAUROC'),pa(r['dAUROC_p_holm12']),ci(r,'dBrier'),pa(r['dBrier_p_holm12']),num(r['Full_cal_slope']),num(r['Full_ece_10q'])])
  assert len(rows)==24
  table(d,['Drug','System','Pair','Base\nAUROC','History\nAUROC','ΔAUROC (95% CI)','Holm\nP','ΔBrier (95% CI)','Holm\nP','Slope','ECE'],rows,[.44,.68,.61,.65,.65,2.01,.48,2.05,.49,.56,.56],9.5,1.4,6,(0,1))
  note('Base is the comparator. Fixed denotes the fixed-window comparison. Slope and expected calibration error (ECE) refer to the updated history model. Differences compare updated history and comparator predictions on the same orders. See Table S4 for frozen performance and Table S2 for denominators.')
  note('Intervals use 10,000 patient-clustered resamples of the held-out predictions. Holm adjustments are separate for each metric, comparison, and update across 12 external drug–system pairs. Updating within folds can change the ordering of predictions across folds.')
 epi=read('aux_epi')
 rows=[]
 def rr(r,key='aRR',lo='aRR_lo',hi='aRR_hi'):
  return num(r[key],2)+' ('+num(r[lo],2)+'–'+num(r[hi],2)+')'
 for r in pb:
  a={x['stratum']:x for x in epi if askey(x)==askey(r)}
  z=a['G5_MostRecentS']
  rows.append(ident(r)+[num(a['No_prior_any']['adj_std_prob_pct'],1),rr(a['15-90d']),rr(a['>730d']),rr(z),rr(z,'aRR_G5_vs_G3','aRR_G5_vs_G3_lo','aRR_G5_vs_G3_hi')])
 head('Table S6. Time since resistance and subsequent testing   /   A. Adjusted associations','The time analysis uses positive, tested cultures with and without prior resistance. The history comparisons use the eligible 15–730-day cohorts.')
 table(d,['Drug','System','No prior R\nstandardized %','15–90 days\naRR (95% CI)','>730 days\naRR (95% CI)','G5 versus G1\naRR (95% CI)','G5 versus G3\naRR (95% CI)'],rows,[.54,.9,1.2,1.75,1.75,1.75,1.75],10.5,4,4,(0,1))
 note('The time contrasts use no recorded prior resistance (R) as the reference. Standardized probabilities come from logistic regression. Adjusted risk ratios (aRRs) come from modified Poisson models with patient-clustered uncertainty. These models adjust for shared baseline predictors in Table S9.')
 note('G1 denotes one resistant day and no later culture. G3 denotes repeated or latest resistance without a later intermediate or susceptible result. G5 denotes a susceptible latest result. Figure S2 shows all five mutually exclusive groups. Panel B adds adjustment for time since resistance.')
 rows=[]
 for r in ordered(read('s2b')):
  def contrast(tag,g):
   a='G5_vs_G'+str(g)+'_'+tag+'_'
   return rr(r,a+'aRR',a+'lo',a+'hi')
  rows.append(ident(r)+[contrast('rcs',1),contrast('rcs',3),r['common_support_days'].replace('-','–').rstrip('d'),n(r['N_overlap'])+' ('+num(r['pct_retained'],1)+')',contrast('ov',1),contrast('ov',3)])
 head('Table S6 (continued). B. Accounting for time since the last resistant result','The first two comparisons use all eligible orders. The last two restrict the analysis to the range of elapsed days shared by G1, G3, and G5.')
 table(d,['Drug','System','Adjusted\nG5 vs G1','Adjusted\nG5 vs G3','Shared\ndays','Retained\nn (%)','Restricted\nG5 vs G1','Restricted\nG5 vs G3'],rows,[.52,.78,1.51,1.51,.72,1.02,1.51,1.51],10,4,4,(0,1))
 note('Estimates are adjusted risk ratios (95% confidence intervals). Time since resistance was modeled using a four-knot restricted cubic spline on log(1 + days). The common interval is the intersection of the 5th–95th percentile ranges for G1, G3, and G5 in each cohort. Table S2 gives unrestricted denominators.')
 note('For TZP, the confidence intervals for G5 versus G1 included 1 at MGB and UTSW after restriction to the shared range. The corresponding comparisons with G3 were below 1.')
 rows=[]
 for r in ordered([z for z in read('s4a') if z['lag_buffer']!='>=15d']+read('s4b')):
  rows.append(ident(r)+[r.get('lag_buffer','R only').replace('>=','≥').replace('d',' days'),n(r['N_orders'])])
  for k in ['PathB','StrongA5']:rows[-1].append(num(r[k+'_dAUROC'],4,True)+' ('+num(r[k+'_lo'])+', '+num(r[k+'_hi'])+')')
 head('Table S7. External sensitivity analyses   /   A. Minimum lag and outcome definition','Longer lags retain the intermediate-or-resistant outcome. The resistance-only analysis uses the 15-day minimum lag.')
 assert len(rows)==36
 table(d,['Drug','System','Condition','Orders','Primary ΔAUROC (95% CI)','Fixed-window ΔAUROC (95% CI)'],rows,[.55,.98,1.0,.8,2.65,2.65],9,.6,3,(0,1))
 note('R only counts resistant isolates as events. Differences are history minus comparator. Intervals use 1,000 resamples by patient. Table S4 shows the 15-day results for both comparisons.')
 rows=[]
 era=ordered(read('s10'))
 def retained(year):
  return n(sum(int(x['N_orders']) for x in era if x['era_filter']=='>='+str(year)))
 external=n(sum(int(x['N_orders']) for x in pb if site(x)!='MGB'))
 for r in era:
  rows.append(ident(r)+[r['era_filter'].replace('>=','≥'),n(r['N_orders']),num(r['pct_of_full_cohort'],1),num(r['PathB_dAUROC'],4,True),num(r['Strong_dAUROC'],4,True),num(r['PathB_dBrier'],4,True)])
 head('Table S7 (continued). B. External validation in more recent calendar periods',f'Of {external} external evaluations, {retained(2015)} dated from 2015 onward and {retained(2019)} from 2019 onward. Models remained frozen.')
 table(d,['Drug','System','Order year','Orders','Retained %','Primary\nΔAUROC','Fixed-window\nΔAUROC','Primary\nΔBrier'],rows,[.6,.9,1.0,.9,1.1,1.2,1.3,1.1],10,.52,6,(0,1))
 note('Retention uses the full drug–system cohort. De-identified order years do not identify when laboratories changed susceptibility breakpoints.')
 changes=[]
 for label in ['Exclude_Day0_NH_1_90d','Drop_WithinState_ADI']:
  z=[v for v in read('s3b') if v['ablation_type']==label and site(v)!='MGB']
  assert len(z)==12
  change=[float(v['Diff_M2_AUROC']) for v in z]
  gains=sum(float(v['Ablated_PathB_dAUROC'])>0 for v in z)
  changes.append((num(min(change),4,True)+' to '+num(max(change),4,True),gains))
 note(f'Primary history model AUROC changed by {changes[0][0]} after excluding same-day nursing home visits and by {changes[1][0]} after separately omitting the within-state Area Deprivation Index.' + (' In both analyses, the history model had higher AUROC in all 12 external pairs.' if all(g==12 for _,g in changes) else ''))
 with (args.tables/'ecuh_day_sensitivity.csv').open(encoding='utf-8-sig') as f:
  results=list(csv.DictReader(f))
 def byrule(rule):
  return {(x['drug'],x['family']):x for x in results if x['rule']==rule and x['group']=='All'}
 original,alt=byrule('study'),byrule('calendar')
 assert len(alt)==8 and original.keys()==alt.keys()
 difference=max(abs(float(alt[k]['delta_auc'])-float(original[k]['delta_auc'])) for k in original)
 size=sum(int(v['n']) for k,v in alt.items() if k[1]=='Primary')
 initial=sum(int(v['n']) for k,v in original.items() if k[1]=='Primary')
 max_individual=max(float(v['full_max_abs_change']) for v in alt.values())
 tz=alt[('piperacillin_tazobactam','Fixed')]
 counts=[sum(int(v['full_change_ge_10']) for k,v in alt.items() if k[1]==f) for f in ('Primary','Fixed')]
 note(f'Using calendar days without a tolerance at ECUH retained {n(size)} of {n(initial)} evaluations. The maximum absolute change in ΔAUROC was {num(difference,5)}. Among evaluations eligible under both definitions, predicted risks changed by ≥10 percentage points in {counts[0]} drug-specific evaluations for the primary history model and {counts[1]} for the fixed-window history model (maximum change, {num(max_individual*100,1)} percentage points).')
 note(f'With calendar days, fixed-window ΔAUROC for TZP at ECUH was {num(tz["delta_auc"])} (95% CI {num(tz["dAUROC_lo"],5)} to {num(tz["dAUROC_hi"],5)}, Holm-adjusted P = {num(tz["dAUROC_p_holm12"],4)}). We used 10,000 patient-clustered resamples and repeated the 12-pair Holm adjustment with the four revised ECUH estimates.')
 g5=read('G5')
 total=n(sum(int(v['orders']) for v in g5))
 rows=[]
 for r in g5:
  rows.append([ab[drugs.index(r['drug'])],r['site'].upper() if r['site']!='stanford' else 'Stanford',n(r['patients']),n(r['events'])+' / '+n(r['orders'])]+[r[k].replace(' (','\n(').replace('-','−') for k in ['one','multiple','crude_RD_pp']]+[num(r['base_AUROC']),num(r['full_AUROC']),r['delta_AUROC'].replace(' (','\n(').replace('-','−')])
 head('Table S8. Post hoc analysis among orders with a susceptible latest result',f'In {total} external evaluations, we compared one prior resistant day with at least two. The two frozen fixed-window models were then evaluated within the entire subgroup at each site.')
 table(d,['Drug','System','Patients','Events /\norders','One day\nn/N (%)','≥2 days\nn/N (%)','Crude RD, pp\n(95% CI)','Base\nAUROC','History\nAUROC','ΔAUROC\n(95% CI)'],rows,[.5,.75,.61,.81,.86,.86,1.1,.66,.66,1.54],10,2.1,3,(0,1))
 note('All eligible orders had prior same-drug resistance. G5 denotes a susceptible latest eligible result. Events are current non-susceptible orders. Crude risk difference (RD) is the percentage with ≥2 resistant days minus the percentage with one, in percentage points (pp).')
 note('Base denotes the comparator. ΔAUROC is the history model minus the comparator. We used 10,000 patient-clustered bootstrap resamples for pointwise 95% intervals without multiplicity adjustment. Models were neither trained nor recalibrated in G5.')


 head('Table S9. Model specifications and selected coefficients','Each drug has two paired comparisons. Within each pair, the history model adds resistance features to the comparator. All models predict the probability of non-susceptibility for the index order.')
 par=read('s7b');rows=[]
 for j,drug in enumerate(drugs):
  for mode,desc,block in [('M2_Full','Primary','rcs_last_r'),('M_Strong_Full','Fixed window','rcs_latest_ast')]:
   a=[r for r in par if r['antibiotic']==drug and r['model_specification']==mode]
   def co(b):return ', '.join(num(r['l2_coefficient'],5) for r in a if r['feature_block']==b)
   knots=next(r['knot_or_scaling_note'] for r in a if r['feature_block']==block).split('days=[')[1].rstrip(']')
   rows.append([ab[j],desc,co('Intercept'),knots,co(block),co('n_prior_r' if mode=='M2_Full' else 'older_r')])
 table(d,['Drug','History model','Intercept','Spline knots (days)','Spline coefficients in basis order','Other resistance coefficients'],rows,[.47,1.07,.82,2.04,2.37,2.29],10,4,2,(0,1))
 note('Shared predictors include age group, setting, specimen, observable history, prior antibiotic exposure (target class and other agents), procedures, nursing home visits, deprivation rank, and its missingness indicator. Both comparators include the most recent eligible same-drug result. Drug abbreviations appear in Table S1.')
 note('Primary pair. The comparator includes indicators, counts, and recency of any culture and same-drug tests after the first qualifying resistance. The history model adds a spline for time since the latest resistance and the count of distinct resistant days (last column).')
 note('Fixed-window pair. Both models count days with cultures and same-drug tests over days 15–730 and include test indicators, culture recency, and a spline for time since the latest eligible test. The history model adds an earlier-resistance indicator, number of earlier resistant days, and time since the last earlier resistance, in that order. Only days before the latest test day qualify.')
 note('Counts and elapsed days use log(1 + x). Conditional timing terms are zero in the absence of a record. Numeric inputs and spline bases are standardized with training estimates. Categorical variables use first-level reference coding. The table shows selected terms. Reproduction requires fitted preprocessing and all coefficients. Script 05 defines the pipelines. The code package maps the 16 reported fits to filenames and checksums.')
 flow=read('s0f')
 source=sum(int(r['N_source_orders']) for r in flow if r['antibiotic']==drugs[0])
 development=sum(int(r['N_eval_15_730d']) for r in flow if site(r)=='MGB')
 for k,title,fn,subtitle,caption,w in [
 (1,'Selection of drug-specific evaluations','FigureS1_Flow','Positive culture orders are counted once for each study drug with an observed susceptibility result.',f'Across {n(source)} source culture orders, {n(development)} drug-specific evaluations were eligible at MGB and {external} at the three external systems. A single order can qualify for more than one drug. Table S2 gives exclusions by drug and system.',8.94),
 (2,'Standardized non-susceptibility by testing history','FigureS2_History','Each point represents the standardized percentage for one health system and one history group.','The five groups are mutually exclusive. G5 (latest susceptible) and G4 (latest intermediate) take precedence over G3 (repeat or latest resistance). G2 indicates a later culture without a qualifying same-drug test after a single resistant day. G1 indicates a single resistant day with no later culture. The groups describe recorded histories and do not imply that the same organism persisted.',9.6)]:
  head('Figure S'+str(k)+'. '+title,subtitle)
  pp=d.add_paragraph();pp.alignment=1;pp.paragraph_format.space_after=Pt(3)
  shape=pp.add_run().add_picture(str(args.figures/(fn+'.png')),width=Inches(w))
  shape._inline.docPr.set('descr',caption if k==1 else 'For each drug and health system, standardized non-susceptibility was lower in G5 than in G3.')
  note(caption)
  if k==2:note('Points average fitted probabilities over each drug–system cohort, without adjustment for time since resistance. Table S6 reports adjusted comparisons and uncertainty. The separate post hoc analysis in Table S8 evaluates unadjusted rates and frozen model predictions within external G5 orders.')
 d.save(args.out)
if __name__=='__main__':
 base=Path(__file__).resolve().parents[1]/'outputs'
 parser=argparse.ArgumentParser()
 parser.add_argument('--tables',type=Path,default=base/'analysis/tables')
 parser.add_argument('--figures',type=Path,default=base/'figures_g5')
 parser.add_argument('--out',type=Path,default=base/'Supplementary_Material_G5.docx')
 args=parser.parse_args()
 run()

