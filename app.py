import json,datetime as dt
from pathlib import Path
import streamlit as st
from engine import *
ROOT=Path(__file__).resolve().parent
st.set_page_config(page_title='Matchday Lab | EPL',page_icon='⚽',layout='wide')
@st.cache_data
def load():return pd.read_csv(ROOT/'replay.csv',keep_default_na=False),pd.read_csv(ROOT/'history.csv.gz',parse_dates=['match_date']),json.loads((ROOT/'model.json').read_text())
r,g,meta=load();m=meta['model'];last=g.match_date.max();teams=sorted(set(r.home)|set(r.away));colors=['#4f9cf9','#aab9bc','#179d82']
st.markdown('''<div style="background:linear-gradient(105deg,#082c31,#12504c);color:white;border-radius:16px;padding:25px 32px;border-left:8px solid #96e8ae"><small style="letter-spacing:3px;color:#b0f0ca">FOOTBALL ANALYTICS &nbsp; / &nbsp; EPL</small><h1 style="color:white;margin:0;padding:6px 0">Matchday Lab</h1><span>Read the form. Make your pick. Reveal the result.</span></div>''',unsafe_allow_html=True)
st.caption(f"Senior project • Emeka Olisa   |   Data through {last:%d %b %Y}   |   No betting odds used in training")
st.write('**For Premier League fans who are new to forecasting:** choose a past match, compare the chances of each result, and make your own pick before revealing the score.')
st.info('**Start here**\n\n1. In **Matchweek Finder**, choose a match and review the three probabilities.\n2. Make your pick under "Your pick", then switch on **Reveal match result** to compare it with the model and the real score.\n\nAnalyst? Open **Model Comparison** to test the full model against a simpler one.')
with st.expander('New here? Football and forecast terms'):
 st.write('**Goals** decide a single match. **League points** accumulate across the season: a win earns 3, a draw earns 1 per team, and a loss earns 0. For example, 20 wins and 5 draws earn 65 league points—not 65 goals.')
 st.write('**Home** means the host club; **away** means the visitor. **Form** is recent results: W = win, D = draw, L = loss. **Top chance** is the largest of three probabilities, not a guarantee. A **percentage-point gap** measures the difference between probabilities: 45% minus 40% is 5 percentage points, not 5 league points.')
 st.write('Start with Matchweek Finder for one game, Model Scorecard for the whole season, Expected vs. Actual for one club, or Fixture Simulator for a hypothetical matchup.')
def bars(vals,h,a):
 for nm,v,c,box in zip([h,'Draw',a],vals[::-1],colors[::-1],st.columns(3)):
  with box:
   st.metric(nm,f'{float(v):.1%}');st.markdown(f'<div style="background:#dee8e5;height:8px;border-radius:8px"><div style="background:{c};width:{100*v:.2f}%;height:8px;border-radius:8px"></div></div>',unsafe_allow_html=True)
def form(s):return ' '.join({'W':'🟢 W','D':'⚪ D','L':'🔴 L'}[x] for x in s) or 'No prior games'
from insights import enrich,club_points,comparable,goal_rates
from compare import render_compare
r=enrich(r);weeks=sorted(r.week.unique());default_week=weeks[min(14,len(weeks)-1)]
def weekname(w):
 start=pd.Timestamp(w);return f'{start:%d %b} – {start+pd.Timedelta(days=6):%d %b %Y}'
def team_pick(x):return {'Home win':x.home,'Draw':'Draw','Away win':x.away}[x['pick']]
def trust(x):
 lo,hi,n,k=comparable(r,x);st.write(f'Among earlier 2024/25 fixtures, **{n}** had a top pick in the same probability band ({lo:.0%} to below {hi:.0%}).')
 if n:st.write(f'The top pick was correct **{k} of {n} times ({k/n:.1%})**. This pools home, draw and away picks; it is not a team-specific win rate.')
 if n<30:st.warning('Fewer than 30 comparisons: too little evidence for a stable rate.')
 st.caption('Only dates before this fixture count. Past hit rates describe this sample, not a guarantee for this match.')
t1,t2,t4,t3,t5=st.tabs(['Matchweek Finder','Model Scorecard','Expected vs. Actual','Fixture Simulator','Model Comparison'])
with t1:
 st.subheader('Which match has a clear favorite, and which is a close call?');st.caption('2024/25 replay • Calendar weeks run Monday–Sunday, not official league rounds. No final scores in the finder.')
 club_filter=st.selectbox('Browse a club',['All clubs']+teams);pool=r if club_filter=='All clubs' else r[(r.home==club_filter)|(r.away==club_filter)];available=sorted(pool.week.unique());a,b=st.columns(2);wk=a.selectbox('Week starting',available,index=available.index(default_week) if default_week in available else 0,format_func=weekname);order=b.selectbox('Sort fixtures',['Strongest favorite','Closest call','Kickoff date']);q=pool[pool.week==wk].sort_values({'Strongest favorite':'confidence','Closest call':'gap','Kickoff date':'date'}[order],ascending=order!='Strongest favorite');st.caption('Strongest favorite = largest top probability. Closest call = smallest gap between the top two outcomes.')
 table=pd.DataFrame({'Date':q.date,'Fixture':q.home+' vs '+q.away,'Model pick':q.apply(team_pick,axis=1),'Top chance':q.confidence.map('{:.1%}'.format),'Lead over second pick (percentage points)':(100*q.gap).round(1)});st.dataframe(table,hide_index=True,use_container_width=True)
 i=st.selectbox('Explore a fixture',q.index,format_func=lambda j:f'{r.at[j,"home"]} vs {r.at[j,"away"]}');x=r.loc[i];st.divider();st.caption(f'MATCH PREVIEW   /   {x.date}');st.header(f'{x.home} vs {x.away}');bars(x[LABELS].to_numpy(float),x.home,x.away);st.write(f'**Model pick: {team_pick(x)} • {x.confidence:.1%}.** The other two outcomes together account for {1-x.confidence:.1%}.')
 for box,t,s in zip(st.columns(2),[x.home,x.away],[x.home_form,x.away_form]):box.write(f'**{t}** · last five EPL results');box.caption(form(s)+'  ·  oldest first')
 st.markdown('#### Ask Matchday Lab');question=st.radio('Choose a question',['Why this pick?','Can I trust this forecast?','What was this week’s biggest upset?'],horizontal=True)
 if question=='Why this pick?':
  if m['kind']!='logistic':
   gh,ga=goal_rates(m,x);st.write(f'The model estimates **{gh:.2f} goals for {x.home}** and **{ga:.2f} for {x.away}**. It combines possible scorelines into home-win, draw, and away-win chances; **{team_pick(x)}** has the largest share.')
  measures={'points_5':'Points / game · last 5','xg_5':'Expected goals / game · last 5','shots_on_target_5':'Shots on target / game · last 5','venue':'Points / game · last 5 home or away','elo':'Opponent-adjusted Elo','rest':'Days since EPL match · capped at 30'}
  st.markdown('**How did the teams compare before kickoff?**');st.caption('Expected goals (xG) measures chance quality: higher means better scoring opportunities. Shots on target are attempts that score or would enter the goal without a save or goal-line block. Elo is a team-strength rating that changes with results and opponent strength; higher is stronger. Points per game means league points earned divided by matches played.');st.caption('Matchup facts, not a ranking of model drivers. Missing history is shown as —; the model uses training medians.')
  for key,phrase in [('xg_5','created more expected goals per game'),('shots_on_target_5','put more shots on target per game')]:
   h,a=pd.to_numeric([x['home_'+key],x['away_'+key]],errors='coerce');
   if np.isfinite([h,a]).all() and round(h,2)!=round(a,2):st.write(f'• **{x.home if h>a else x.away}** {phrase} over its last five EPL matches ({max(h,a):.2f} vs {min(h,a):.2f}).')
  st.table(pd.DataFrame({'Pre-match input':measures.values(),**{t:[f'{float(x[p+k]):.2f}' if x[p+k]!='' else '—' for k in measures] for p,t in [('home_',x.home),('away_',x.away)]}}).set_index('Pre-match input'))
 elif question=='Can I trust this forecast?':trust(x)
 else:
  st.caption('Biggest upset = the result the model gave the lowest probability among all fixtures that week. This can spoil another match.')
  if st.button('Reveal this week’s biggest upset',key='upset'+wk):
   full=r[r.week==wk];probs=full.apply(lambda v:v[v.actual],axis=1);u=full.loc[probs.idxmin()];st.info(f'{u.home} {u.hg} – {u.ag} {u.away} · {u.actual}. The model gave that outcome {probs.min():.1%}.')
 guess=st.radio('Your pick',[x.home,'Draw',x.away],index=None,horizontal=True,key=f'guess{i}');
 if st.toggle('Reveal match result',key=f'reveal{i}'):
  winner={'Home win':x.home,'Draw':'Draw','Away win':x.away}[x.actual];st.info(f'Full time: {x.home} {x.hg} – {x.ag} {x.away}  |  Model: '+('correct' if x['pick']==x.actual else 'incorrect')+(f'  |  Your pick: {"correct" if guess==winner else "incorrect"}' if guess else ''))
with t4:
 st.subheader('Which clubs beat their forecast?');st.write('League points are not goals: a win earns 3, a draw 1 and a loss 0. Actual points here are earned on the pitch. Expected points are a forecast average, not predicted league standings. A 50% win chance and a 25% draw chance give 3 × 0.50 + 0.25 = 1.75 expected points.');end=st.selectbox('Include results through the end of',weeks,index=len(weeks)-1,format_func=weekname);tot=club_points(r[r.week<=end]);club=st.selectbox('Spotlight a club',sorted(tot.index),index=sorted(tot.index).index('Arsenal') if 'Arsenal' in tot.index else 0);v=tot.loc[club];a,b,c=st.columns(3);a.metric('Expected league points',f'{v["Expected points"]:.1f}');b.metric('Actual league points',int(v['Actual points']));c.metric('Above / below forecast',f'{v["Above / below"]:+.1f}');st.caption('Ranked by actual minus expected points. A positive gap alone does not establish why the club exceeded expectations.');st.dataframe(tot.round(1),use_container_width=True)
with t2:
 st.subheader('How often did the model pick the right result?');st.caption('Each match has three possible results. A correct pick means the single highest-probability result happened. The club filter counts both home and away matches.');club2=st.selectbox('Evaluate a club',['League-wide']+teams);z=r if club2=='League-wide' else r[(r.home==club2)|(r.away==club2)];correct=z['pick']==z.actual;ss=st.columns(3);ss[0].metric('Forecast accuracy',f'{correct.mean():.1%}');ss[1].metric('Correct picks',f'{correct.sum()} / {len(z)}');ss[2].metric('Draws identified',f'{((z["pick"]=="Draw")&(z.actual=="Draw")).sum()} / {(z.actual=="Draw").sum()}');base=[('Matchday Lab',correct.mean()),('Always home',(z.actual=='Home win').mean())];
 if club2=='League-wide':base.append(('Original app · same season',170/380))
 st.markdown('**Did the model beat always picking the home club?**');st.caption('Accuracy is the percentage of matches called correctly. The odds comparison is withheld until the home/away labels can be checked against source odds.');st.dataframe(pd.DataFrame([(k,f'{v:.1%}') for k,v in base],columns=['Approach','Accuracy']),hide_index=True);st.markdown('#### Where did the model miss?');cm=pd.crosstab(z['pick'],z.actual).reindex(index=LABELS,columns=LABELS,fill_value=0);cm.index.name='Prediction ↓ / actual →';st.table(cm);st.caption('Read across a row: the diagonal is correct. The draw row counts games the model actually called draws.')
 st.markdown('#### Did the model give enough probability to draws?')
 st.write(f"Adding the draw chances gives **{z.Draw.sum():.1f} expected draws**; **{(z.actual=='Draw').sum()} actually happened** in these {len(z)} fixtures. This counts probability across all games, not just draws picked as the most likely result.")
 st.markdown('#### When the model said 60%, how often was it right?')
 st.caption('Group matches by the chance given to the top pick. Compare the average forecast with the share that actually came true. Small groups can differ by chance.')
 bands=pd.cut(z.confidence,[0,.4,.5,.6,.7,.8,.9,1],include_lowest=True,labels=['Up to 40%','Over 40–50%','Over 50–60%','Over 60–70%','Over 70–80%','Over 80–90%','Over 90–100%']);cal=z.assign(band=bands,hit=correct).groupby('band',observed=True).agg(Matches=('hit','size'),Forecast=('confidence','mean'),Observed=('hit','mean')).reset_index();cal.columns=['Top-pick chance','Matches','Average forecast','Actually correct'];
 for c in ['Average forecast','Actually correct']:cal[c]=cal[c].map('{:.1%}'.format)
 st.dataframe(cal,hide_index=True)
 with st.expander('Experiment: did adjusting the draw chance improve forecasts?'):
  st.write('League-wide results (not club-filtered). Each season uses earlier data only. The trial rescales the chance of a draw based on earlier forecast errors. Log loss penalizes confident mistakes; lower is better. The earlier seasons also informed model choice, so this is a historical comparison, not a fresh blind test.')
  trial=pd.read_csv(ROOT/'forecast_trial.csv');st.dataframe(trial.drop(columns='log_multiplier').rename(columns={'season':'Season','method':'Method','matches':'Matches','correct':'Correct picks','log_loss':'Log loss','expected_draws':'Expected draws','actual_draws':'Actual draws'}).round(4),hide_index=True);st.write('Decision: retain the original forecast. Both methods got 210 of 380 right in 2024/25, with almost identical probability scores.')
 with st.expander('How the model was chosen'):
  st.write('Trained through 2021/22. Selected the lowest log loss on 2022/23–2023/24, then refit through 2023/24. The table is validation, not test. Lower log loss rewards better probabilities.');st.dataframe(pd.DataFrame(meta['validation']).round(4),hide_index=True);st.write(f"Selected: {meta['selection']} · {len(m['features'])} inputs. 2024/25 is a historical comparison, not a new blind test.")
 st.download_button('Download match predictions and actual results (CSV)',z[['date','home','away',*LABELS,'pick','actual']].to_csv(index=False),'matchday_predictions.csv')
 with st.expander('Do newly promoted clubs need a different forecast?'):
  study=pd.read_csv(ROOT/'promoted_results.csv');st.write('We tested each promoted club’s first five league games across three seasons. Each season was predicted using models trained on earlier seasons only. The alternative starts partly from earlier promoted clubs’ results and reduces that influence game by game.')
  st.write('Across 44 distinct promoted-club fixtures, both versions picked 26 correctly. The adjustment slightly worsened pooled log loss (lower is better), so we kept the original. The established-club rows are context, not a matched control group.')
  st.dataframe(study.round(3),hide_index=True)
 with st.expander('Which forecasts were recorded before kickoff?'):
  st.caption('Separate from historical replays. The publication evidence is the repository commit before kickoff, not the timestamp written inside a file. Results are stored separately.')
  entries=[]
  for file in sorted((ROOT/'predictions').glob('*.json')):
   rec=json.loads(file.read_text());result=ROOT/'outcomes'/file.name;score=json.loads(result.read_text()) if result.exists() else None
   entries.append({'Issued (UTC)':rec['issued_utc'],'Kickoff (UTC)':rec['kickoff_utc'],'Fixture':rec['home']+' vs '+rec['away'],**{k:f'{rec["probabilities"][k]:.1%}' for k in LABELS},'Pick':rec['pick'],'Final score':f'{score["home_goals"]}–{score["away_goals"]}' if score else 'Not recorded','Model ID':rec['model_sha256'][:12]})
  if entries: st.dataframe(pd.DataFrame(entries).sort_values('Kickoff (UTC)',ascending=False),hide_index=True)
  else: st.info('No pre-kickoff forecasts have been published yet. Historical simulations are not counted here.')
with t3:
 st.subheader('Build a matchup');st.write('Choose two clubs from the 2024/25 field. Only games before your chosen date count toward form. This is a scenario, not a live schedule.');a,b,c=st.columns(3);h=a.selectbox('Home club',teams,index=teams.index('Arsenal'));away=b.selectbox('Away club',[t for t in teams if t!=h]);day=pd.Timestamp(c.date_input('Kickoff date',value=(last+pd.Timedelta(days=1)).date(),min_value=dt.date(2024,8,1)));past=g[g.match_date<day];cut=past.match_date.max();st.caption(f'Latest completed match used: {cut:%d %b %Y} • No injuries, transfers or confirmed lineups included.')
 if day>last:st.warning('Beyond workbook coverage: this is a what-if using frozen team history, not a current-season forecast.')
 hist=History();
 for row in past.itertuples():hist.add(row)
 yr=day.year-int(day.month<7);feat,_=hist.fixture(h,away,day,f'{yr}-{str(yr+1)[-2:]}');bars(predict(m,pd.DataFrame([feat]))[0],h,away)
with t5:
 render_compare(r,LABELS,ROOT)
