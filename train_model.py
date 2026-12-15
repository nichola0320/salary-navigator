from pathlib import Path
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
BASE=['experience_level','job_group','work_year','remote_ratio','company_size','employment_type']
FEATURES=BASE+['is_us','us_resident']
RULES=[('Lead/Manager',['manager','director','head of','lead','principal','staff']),('ML/AI/Research',['machine learning','ml ','ai ','computer vision','nlp','research']),('Engineer',['engineer','architect','etl','developer']),('Analyst',['analyst','analytics'])]
def load_data():
    d=pd.read_csv(Path(__file__).with_name('ds_salaries.csv'))
    d['job_group']=d.job_title.map(lambda t: next((g for g,ks in RULES if any(k in t.lower() for k in ks)),'Scientist'))
    d['is_us']=(d.company_location=='US').astype(int)
    d['us_resident']=(d.employee_residence=='US').astype(int)
    return d

def train(d):
    p=Pipeline([('pre',ColumnTransformer([('cat',OneHotEncoder(handle_unknown='ignore'),BASE)],remainder='passthrough')),('model',RandomForestRegressor(n_estimators=300,min_samples_leaf=5,random_state=42,n_jobs=-1))])
    return p.fit(d[FEATURES],d.salary_in_usd)
