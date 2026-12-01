"""Reproduz a limpeza do estudo anterior, ajusta KNN apenas no treino e salva Pipeline."""
import json
from pathlib import Path
import pandas as pd, numpy as np, sklearn, joblib
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.neighbors import KNeighborsRegressor
from sklearn.model_selection import train_test_split, GridSearchCV, KFold
from sklearn.metrics import r2_score, mean_absolute_error, root_mean_squared_error
from preprocessamento import preparar_dados
BASE=Path(__file__).parent
NUMERICAS=['potencia_hp','velocidade_kmh','aceleracao_0_100_s','assentos','torque_nm']
CATEGORICAS=['fabricante','combustivel']
ATRIBUTOS=NUMERICAS+CATEGORICAS
ALVO='preco_usd'
def treinar():
    dados,auditoria=preparar_dados(pd.read_csv(BASE/'dados/Cars Datasets 2025.csv',encoding='cp1252'))
    auditoria['atributos_no_modelo_atual']=len(ATRIBUTOS)
    dados['veiculo']=dados['Cars Names'].str.strip()
    colunas=['veiculo']+ATRIBUTOS+['motor','cilindrada_cc','bateria_kwh',ALVO]
    dados[colunas].to_csv(BASE/'dados/dataset_legivel.csv',index=False)
    X,y=dados[ATRIBUTOS],dados[ALVO]
    xtr,xte,ytr,yte=train_test_split(X,y,test_size=.2,random_state=42)
    prep=ColumnTransformer([('num',Pipeline([('imp',SimpleImputer(strategy='median')),('scale',StandardScaler())]),NUMERICAS),('cat',Pipeline([('imp',SimpleImputer(strategy='most_frequent')),('onehot',OneHotEncoder(handle_unknown='ignore',sparse_output=False))]),CATEGORICAS)])
    pipe=Pipeline([('preparar',prep),('modelo',TransformedTargetRegressor(regressor=KNeighborsRegressor(),transformer=StandardScaler()))])
    grid=GridSearchCV(pipe,{'modelo__regressor__n_neighbors':[3,5,11],'modelo__regressor__weights':['uniform','distance'],'modelo__regressor__metric':['euclidean','manhattan']},scoring='neg_root_mean_squared_error',cv=KFold(5,shuffle=True,random_state=42),n_jobs=1)
    grid.fit(xtr,ytr); model=grid.best_estimator_; pred=model.predict(xte)
    metrics={'modelo':'KNN','sklearn_version':sklearn.__version__,'r2_teste':round(float(r2_score(yte,pred)),6),'mae_teste':round(float(mean_absolute_error(yte,pred)),2),'rmse_teste':round(float(root_mean_squared_error(yte,pred)),2),'rmse_cv':round(float(-grid.best_score_),2),'n_treino':len(xtr),'n_teste':len(xte),'parametros':grid.best_params_,'auditoria':auditoria,'erro_abs_p90':round(float(np.quantile(abs(yte-pred),.9)),2)}
    joblib.dump(model,BASE/'modelo/modelo.joblib',compress=3)
    (BASE/'modelo/metricas.json').write_text(json.dumps(metrics,ensure_ascii=False,indent=2))
    amostra=xte.dropna().head(8); previsoes=model.predict(amostra)
    (BASE/'modelo/amostra_conferencia.json').write_text(json.dumps([{'entrada':r,'previsao_no_treino':float(p)} for r,p in zip(amostra.to_dict('records'),previsoes)],ensure_ascii=False,indent=2))
    print(json.dumps(metrics,ensure_ascii=False,indent=2))
if __name__=='__main__': treinar()
