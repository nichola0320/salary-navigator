import streamlit as st
import pandas as pd
import altair as alt
from train_model import load_data, train, FEATURES
st.set_page_config(page_title='Salary Navigator',page_icon='📊',layout='centered')
st.markdown('''<style>
.block-container {max-width: 1050px; padding-top: 2.5rem; padding-bottom: 3rem;}
.hero {background:#14263d;color:white;padding:28px 32px;border-radius:18px;margin-bottom:24px;}
.hero h1 {color:white!important;font-size:2.3rem;margin:0;}
.hero p {color:#dbe7f3!important;font-size:1rem;margin:8px 0 0;}
.hero small {color:#70d6d0;font-weight:700;letter-spacing:2px;}
[data-testid="stMetric"] {border:1px solid rgba(128,128,128,.35);border-radius:14px;padding:16px;}
[data-testid="stMetricValue"] {font-size:2rem;font-weight:700;}
[data-testid="stWidgetLabel"] p {font-size:1rem;font-weight:600;}
</style><div class="hero"><small>MOMENTUM 4 · DATA LAB</small><h1>Salary Navigator</h1><p>글로벌 데이터 직군 연봉 예측 및 거주지 비교</p></div>''',unsafe_allow_html=True)
@st.cache_resource
def setup():
    d=load_data(); return d,train(d)
d,model=setup()
labels={'experience_level':{'EN':'신입','MI':'중급','SE':'고급','EX':'임원'},'job_group':{'Analyst':'데이터 분석가','Scientist':'데이터 과학자','Engineer':'엔지니어','ML/AI/Research':'ML/AI 연구직','Lead/Manager':'관리직'},'company_size':{'S':'소기업','M':'중기업','L':'대기업'},'employment_type':{'FT':'풀타임','PT':'파트타임','CT':'계약직','FL':'프리랜서'}}
def pick(title,key,default):
    opts=list(labels[key]); return st.selectbox(title,opts,index=opts.index(default),format_func=labels[key].get)
with st.form('conditions'):
    st.subheader('근무 조건')
    a,b=st.columns(2)
    with a:
        exp=pick('경력','experience_level','SE'); job=pick('직무','job_group','Scientist'); year=st.selectbox('근무 연도',[2020,2021,2022],index=2); remote=st.selectbox('원격근무 비율',[0,50,100],index=2,format_func=lambda x:f'{x}%')
    with b:
        co=st.selectbox('회사 소재지',[1,0],format_func=lambda x:'미국' if x else '비미국'); res=st.selectbox('직원 거주지',[0,1],format_func=lambda x:'미국' if x else '비미국'); size=pick('회사 규모','company_size','M'); emp=pick('고용 형태','employment_type','FT')
    st.form_submit_button('예상 연봉 확인',use_container_width=True,type='primary')
base=dict(experience_level=exp,job_group=job,work_year=year,remote_ratio=remote,company_size=size,employment_type=emp)
def predict(c,r):
    return float(model.predict(pd.DataFrame([{**base,'is_us':c,'us_resident':r}])[FEATURES])[0])
st.markdown(f'''<div style="background:#14263d;color:white;padding:24px 28px;border-radius:16px;margin:12px 0 24px"><div style="color:#bcd0e3;font-size:1rem">예상 연봉 (USD)</div><div style="font-size:2.8rem;font-weight:750;color:#70d6d0">${predict(co,res):,.0f}</div><div style="color:#dbe7f3">Random Forest 모델 예측 · 2020~2022년 데이터 기반</div></div>''',unsafe_allow_html=True)
if (co,res)==(0,1): st.warning('비미국 기업·미국 거주 집단은 전체 2건뿐이므로 예측에 특히 주의하세요.')
st.subheader('회사 위치와 거주지 변경 시 비교')
rows=[]
for g,c,r in [('A',1,1),('B',1,0),('D',0,0)]:
    rows.append({'집단':g,'예상 연봉':predict(c,r)})
chart=alt.Chart(pd.DataFrame(rows)).mark_bar(cornerRadiusEnd=5).encode(x=alt.X('예상 연봉:Q',title='예상 연봉 (USD)',axis=alt.Axis(tickCount=5,format='$,.0f',labelFontSize=12,titleFontSize=13)),y=alt.Y('집단:N',sort=['A','B','D'],axis=alt.Axis(labelFontSize=15,title=None)),color=alt.Color('집단:N',scale=alt.Scale(domain=['A','B','D'],range=['#426DA9','#E99438','#328C76']),legend=None),tooltip=['집단','예상 연봉']).properties(height=230)
st.altair_chart(chart,use_container_width=True)
cols=st.columns(3)
for col,row in zip(cols,rows):
    col.metric(row['집단']+' 집단',f"${row['예상 연봉']:,.0f}")
st.caption('A: 미국 기업·미국 거주 / B: 미국 기업·비미국 거주 / D: 비미국 기업·비미국 거주. 나머지 입력 조건은 고정한 모델 예측이며 인과 효과가 아닙니다.')
st.subheader('실제 데이터 참고')
m=d[(d.job_group==job)&(d.experience_level==exp)&(d.work_year==year)&(d.is_us==co)&(d.us_resident==res)]
x,y=st.columns(2); x.metric('유사 조건 표본 수',f'{len(m)}건'); y.metric('실제 연봉 중앙값',f'${m.salary_in_usd.median():,.0f}' if len(m) else '표본 없음')
st.caption('유사 조건: 직무·경력·연도·회사 소재지·거주지 일치. 원격근무, 회사 규모, 고용 형태는 이 집계에서 제외.')
if len(m)<5: st.warning('유사 조건 표본이 5건 미만입니다. 중앙값과 예측을 신중하게 해석하세요.')
st.info('2020~2022년 607건 기반의 연구용 프로토타입입니다. 비미국권은 하나로 묶으며 물가·세금·현재 시장 변화는 반영하지 않습니다. 실제 채용 연봉을 보장하지 않습니다.')
