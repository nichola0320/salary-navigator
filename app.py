import streamlit as st
import pandas as pd
import altair as alt
from train_model import load_data, train, FEATURES
st.set_page_config(page_title='Salary Navigator',page_icon='📊',layout='centered')
st.markdown('''<style>
.block-container {max-width:1050px;padding-top:2.5rem;padding-bottom:3rem;}
.hero {border-bottom:1px solid #D6DCE4;padding:12px 0 24px;margin-bottom:18px;}
.hero h1 {font-size:2.5rem;margin:12px 0;color:#171717;}
.hero p {color:#2D5898;font-weight:600;}
[data-testid="stWidgetLabel"] p {font-size:1rem;font-weight:600;}
[data-testid="stMetricValue"] {font-size:1.8rem;font-weight:700;color:#2D5898;}
</style><div class="hero"><div style="display:flex;justify-content:space-between;color:#2D5898;font-weight:700">DATA LAB / 04 <span style="color:#68717D">MOMENTUM</span></div><h1>Salary Navigator</h1><p>글로벌 데이터 직군 연봉 예측 서비스</p><div>607건의 연봉 데이터로 알아보는 나의 예상 연봉</div></div>''',unsafe_allow_html=True)
@st.cache_resource
def setup():
    d=load_data(); return d,train(d)
d,model=setup()
labels={'experience_level':{'EN':'신입','MI':'중급','SE':'고급','EX':'임원'},'job_group':{'Analyst':'데이터 분석가','Scientist':'데이터 과학자','Engineer':'엔지니어','ML/AI/Research':'ML/AI 연구직','Lead/Manager':'관리직'},'company_size':{'S':'소기업','M':'중기업','L':'대기업'},'employment_type':{'FT':'풀타임','PT':'파트타임','CT':'계약직','FL':'프리랜서'}}
def pick(title,key,default):
    opts=list(labels[key]); return st.selectbox(title,opts,index=opts.index(default),format_func=labels[key].get)
with st.form('conditions'):
    st.subheader('01  근무 조건')
    a,b=st.columns(2)
    with a:
        exp=pick('경력','experience_level','SE'); job=pick('직무','job_group','Scientist'); year=st.selectbox('근무 연도',[2020,2021,2022],index=2); remote=st.selectbox('원격근무 비율',[0,50,100],index=2,format_func=lambda x:f'{x}%')
    with b:
        co=st.selectbox('회사 소재지',[1,0],format_func=lambda x:'미국' if x else '비미국'); res=st.selectbox('직원 거주지',[0,1],format_func=lambda x:'미국' if x else '비미국'); size=pick('회사 규모','company_size','M'); emp=pick('고용 형태','employment_type','FT')
    submitted = st.form_submit_button('예상 연봉 확인',use_container_width=True,type='primary')
base=dict(experience_level=exp,job_group=job,work_year=year,remote_ratio=remote,company_size=size,employment_type=emp)
base.update(is_us=co,us_resident=res)
if submitted or 'prediction_conditions' not in st.session_state:
    st.session_state.prediction_conditions=base.copy()
base=st.session_state.prediction_conditions
prediction=float(model.predict(pd.DataFrame([base])[FEATURES])[0])
st.subheader('02  나의 예상 연봉')
st.markdown(f'''<div style="background:#EDF3FA;padding:24px;border-left:5px solid #2D5898;border-radius:6px;color:#171717"><div>연간 예상 연봉 (USD)</div><div style="font-size:2.8rem;font-weight:800;color:#2D5898">${prediction:,.0f}</div><div>Random Forest · 2020~2022년 데이터 기반</div></div>''',unsafe_allow_html=True)
labels.update({'is_us':{1:'미국',0:'비미국'},'us_resident':{1:'미국',0:'비미국'},'work_year':{2020:'2020년',2021:'2021년',2022:'2022년'},'remote_ratio':{0:'0%',50:'50%',100:'100%'}})
st.divider()
st.subheader('03  항목별 연봉 분석')
st.caption('나의 예상 연봉과 원본 데이터의 항목별 실제 연봉을 비교합니다. 다른 조건은 고정하지 않은 단순 집계입니다.')
fields=[('경력','experience_level'),('회사 소재지','is_us'),('직무','job_group'),('직원 거주지','us_resident'),('근무 연도','work_year'),('회사 규모','company_size'),('원격근무 비율','remote_ratio'),('고용 형태','employment_type')]
metric=st.radio('비교 기준',['중앙값','평균'],horizontal=True)
stat='median' if metric=='중앙값' else 'mean'
for tab,(title,key) in zip(st.tabs([x[0] for x in fields]),fields):
    with tab:
        st.markdown(f'**{title}별 실제 연봉 {metric}**')
        grouped=d.groupby(key).salary_in_usd.agg(['mean','median','size'])
        rows=[]
        for val,name in labels[key].items():
            if val not in grouped.index: continue
            g=grouped.loc[val]
            rows.append({'항목':name,'연봉':float(g[stat]),'표본 수':int(g['size']),'구분':'선택 범주' if val==base[key] else '다른 범주'})
        rows.append({'항목':'나의 예상 연봉','연봉':prediction,'표본 수':None,'구분':'모델 예측'})
        frame=pd.DataFrame(rows)
        chart=alt.Chart(frame).mark_bar(cornerRadiusEnd=3).encode(x=alt.X('연봉:Q',title='연봉 (USD)',axis=alt.Axis(format='$,.0f',tickCount=5),scale=alt.Scale(zero=True)),y=alt.Y('항목:N',sort=frame['항목'].tolist(),title=None,axis=alt.Axis(labelLimit=240,labelFontSize=13,labelColor=alt.ExprRef(expr=f"datum.label === {__import__('json').dumps(labels[key][base[key]], ensure_ascii=False)} ? '#2D5898' : '#68717D'"),labelFontWeight=alt.ExprRef(expr=f"datum.label === {__import__('json').dumps(labels[key][base[key]], ensure_ascii=False)} ? 'bold' : 'normal'"))),color=alt.Color('구분:N',scale=alt.Scale(domain=['선택 범주','다른 범주','모델 예측'],range=['#2D5898','#B1B7BF','#709ACD']),legend=None),tooltip=[alt.Tooltip('항목:N'),alt.Tooltip('연봉:Q',format='$,.0f'),alt.Tooltip('표본 수:Q',format='.0f')]).properties(height=max(180,42*len(rows)))
        st.altair_chart(chart,use_container_width=True)
        if base[key] in grouped.index:
            g=grouped.loc[base[key]]; value=float(g[stat]); count=int(g['size'])
            a,b,c=st.columns(3)
            a.metric(f'{labels[key][base[key]]} {metric}',f'${value:,.0f}')
            b.metric('예상 연봉과의 차이',f'{(prediction/value-1)*100:+.1f}%' if value else '계산 불가')
            c.metric('실제 표본 수',f'{count}건')
            if count<5: st.warning('선택 범주의 표본이 5건 미만입니다.')
        st.caption('파란색: 선택 범주 · 회색: 다른 범주 · 연한 파란색: 모델 예측. 예측값은 실제 관측값이 아닙니다.')
match=d[(d.is_us==base['is_us']) & (d.us_resident==base['us_resident']) & (d.experience_level==base['experience_level']) & (d.job_group==base['job_group']) & (d.work_year==base['work_year'])]
if len(match)<5: st.warning('직무·경력·연도·회사 소재지·거주지가 모두 일치하는 표본이 5건 미만이므로 예측 해석에 주의하세요.')
st.info('2020~2022년 데이터 607건 기반 연구용 프로토타입입니다. 비미국권은 하나로 묶으며 물가·세금·현재 시장 변화는 반영하지 않습니다. 실제 채용 연봉을 보장하지 않습니다.')
st.markdown('<div style="text-align:center;color:#68717D;padding:16px">MOMENTUM · 4조 · 2026.12</div>',unsafe_allow_html=True)
