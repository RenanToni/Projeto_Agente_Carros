"""Ferramentas determinísticas de dados, previsão e validação, adaptadas do kit."""
import json, math, re, unicodedata
import pandas as pd, numpy as np, joblib, sklearn
from treinar import BASE, NUMERICAS, CATEGORICAS, ALVO
DF=pd.read_csv(BASE/'dados/dataset_legivel.csv'); MODELO=joblib.load(BASE/'modelo/modelo.joblib'); METRICAS=json.loads((BASE/'modelo/metricas.json').read_text())
if METRICAS['sklearn_version'] != sklearn.__version__: raise RuntimeError('Versão scikit-learn incompatível: retreine ou instale requirements.txt')
UNIDADE_ALVO='US$'; TAREFA='regressao'
ATRIBUTOS={k:{'descricao':d,'tipo':t} for k,d,t in [('fabricante','fabricante ou marca','texto'),('combustivel','combustível','texto'),('potencia_hp','potência em hp','numero'),('velocidade_kmh','velocidade máxima em km/h','numero'),('aceleracao_0_100_s','tempo de aceleração em segundos','numero'),('assentos','quantidade de assentos','inteiro'),('torque_nm','torque em Nm','numero')]}
COLUNAS_CONSULTA=NUMERICAS+['cilindrada_cc','bateria_kwh',ALVO]; AGRUPAMENTOS=CATEGORICAS+['motor','veiculo']
def norm(s): return ''.join(c for c in unicodedata.normalize('NFKD',str(s)) if not unicodedata.combining(c)).strip().casefold()
CATEGORIAS={c:{norm(v):v for v in DF[c].dropna().unique()} for c in AGRUPAMENTOS}
ALIASES={'vw':'volkswagen','volks':'volkswagen','petrol':'gasolina','gasoline':'gasolina','electric':'eletrico','ev':'eletrico','hybrid':'hibrido','phev':'hibrido plug-in','hidrogenio':'hydrogen'}
for c in CATEGORICAS: ATRIBUTOS[c]['valores']=sorted(CATEGORIAS[c].values())
FAIXAS={c:(float(DF[c].min()),float(DF[c].max())) for c in NUMERICAS}
def categoria(c,v):
    s=norm(v); return CATEGORIAS[c].get(s,CATEGORIAS[c].get(ALIASES.get(s,'')))
def para_o_modelo(entrada): return pd.DataFrame([entrada],columns=NUMERICAS+CATEGORICAS)
def conferir_transformacao():
    problemas=[]
    for i in json.loads((BASE/'modelo/amostra_conferencia.json').read_text()):
        p=float(MODELO.predict(para_o_modelo(i['entrada']))[0]); e=i['previsao_no_treino']
        if not math.isclose(p,e,rel_tol=1e-6,abs_tol=1e-6): problemas.append({'esperado':e,'obtido':p})
    return {'ok':not problemas,'detalhes':problemas}
def faltando(e): return [c for c in ATRIBUTOS if e.get(c) in (None,'')]
def numero(v):
    if isinstance(v,bool): raise ValueError()
    if isinstance(v,(int,float)): x=float(v)
    else:
        s=str(v).strip(); m=re.fullmatch(r'([+-]?\d+(?:[.,]\d+)?)(?:\s*(hp|cv|km/h|nm|s|segundos|lugares|assentos))?',s,re.I)
        if not m: raise ValueError()
        x=float(m.group(1).replace(',','.'))
        if (m.group(2) or '').lower()=='cv': x*=0.98632
    if not math.isfinite(x): raise ValueError()
    return x
def preparar(e):
    p={}; erros=[]; alertas=[]
    for c in ATRIBUTOS:
        v=e.get(c)
        if v in (None,''): continue
        if c in CATEGORICAS:
            a=categoria(c,v)
            if a is None: erros.append(f'{c}: categoria não reconhecida; informe uma opção presente no dataset.')
            else: p[c]=a
        else:
            try: x=numero(v)
            except (ValueError,TypeError): erros.append(f'{ATRIBUTOS[c]["descricao"]}: valor inválido.'); continue
            if x<=0 or (c=='assentos' and not x.is_integer()) or (c=='velocidade_kmh' and x>1000) or (c=='aceleracao_0_100_s' and x<0.1) or (c=='assentos' and x>100) or (c in ['potencia_hp','torque_nm'] and x>100000): erros.append(f'{ATRIBUTOS[c]["descricao"]}: valor fisicamente impossível ou incompatível com automóveis.'); continue
            p[c]=int(x) if c=='assentos' else x
            lo,hi=FAIXAS[c]
            if not lo<=x<=hi: alertas.append(f'{c}={x:g} fora da faixa observada ({lo:g} a {hi:g}); extrapolação não confiável.')
    return p,erros,alertas
def prever(e):
    p=round(float(MODELO.predict(para_o_modelo(e))[0]),2); q=METRICAS['erro_abs_p90']
    return {'previsao':p,'unidade':'US$','mae':METRICAS['mae_teste'],'r2':METRICAS['r2_teste'],'faixa_empirica':[round(max(0,p-q),2),round(p+q,2)],'erro_abs_p90':q}
def casos_semelhantes(e,previsao=None,quantidade=5):
    # Mesma transformação e distância euclidiana do modelo; inclui todas as linhas reais, não apenas treino.
    prep=MODELO.named_steps['preparar']; x=prep.transform(DF[NUMERICAS+CATEGORICAS]); alvo=prep.transform(para_o_modelo(e))[0]; dist=np.linalg.norm(x-alvo,axis=1)
    i=np.argsort(dist,kind='stable')[:quantidade]; d=DF.iloc[i]; reais=d[ALVO]; casos=json.loads(d[['veiculo']+CATEGORICAS+NUMERICAS+[ALVO]].assign(distancia=dist[i].round(4)).to_json(orient='records',force_ascii=False))
    return {'casos':casos,'media_real':round(float(reais.mean()),2),'faixa_real':[float(reais.min()),float(reais.max())],'dentro_da_faixa':bool(reais.min()<=previsao<=reais.max()) if previsao is not None else None,'observacao':'Comparação indicativa no mesmo dataset, não avaliação independente.'}
def consulta(q):
    col=q.get('coluna') or ALVO; grupo=q.get('agrupar_por') or ''; op=q.get('operacao') or 'resumo'; base=DF
    if col not in COLUNAS_CONSULTA or grupo not in ['']+AGRUPAMENTOS: return {'erro':'Consulta não reconhecida.'}
    for f in q.get('filtros',[])[:5]:
        if not isinstance(f,dict): continue
        c,v=f.get('campo'),f.get('valor'); cmp=f.get('comparacao','igual')
        if c in AGRUPAMENTOS:
            valores=v if isinstance(v,list) else str(v).split('|'); cats=[categoria(c,a) for a in valores]
            if not cats or any(a is None for a in cats): return {'erro':f'Categoria não encontrada em {c}.'}
            base=base[base[c].isin(cats)]
        elif c in COLUNAS_CONSULTA:
            try: n=numero(v)
            except (ValueError,TypeError): return {'erro':'Filtro numérico inválido.'}
            funcs={'igual':base[c].eq,'maior':base[c].gt,'menor':base[c].lt,'maior_igual':base[c].ge,'menor_igual':base[c].le}
            if cmp not in funcs: return {'erro':'Comparação inválida.'}
            base=base[funcs[cmp](n)]
        else: return {'erro':'Filtro fora do dataset.'}
    if base.empty: return {'erro':'Nenhum registro corresponde aos filtros.','registros':0}
    if op=='correlacao':
        r=base[COLUNAS_CONSULTA].corr()[ALVO].drop(ALVO).sort_values(key=abs,ascending=False); return {'registros':len(base),'correlacoes':{k:round(float(v),4) for k,v in r.dropna().items()},'observacao':'Correlação de Pearson, não causalidade.'}
    if op in ('maiores','menores') and not grupo:
        n=max(1,min(15,int(q.get('limite') or 5))); b=(base.nlargest(n,col) if op=='maiores' else base.nsmallest(n,col)); return {'coluna':col,'registros':len(base),'itens':json.loads(b[['veiculo','fabricante','combustivel',col] if col not in ['fabricante','combustivel'] else ['veiculo',col]].to_json(orient='records',force_ascii=False))}
    agg=['count','mean','median','min','max','sum','std']
    if grupo:
        tab=base.groupby(grupo)[col].agg(agg).reset_index(); ordem={'contagem':'count','maximo':'max','minimo':'min','mediana':'median','soma':'sum'}.get(op,'mean'); tab=tab.sort_values(ordem,ascending=op in ('menores','minimo')).round(2); return {'coluna':col,'agrupamento':grupo,'registros':len(base),'por_grupo':json.loads(tab.head(max(1,min(15,int(q.get('limite') or 10)))).to_json(orient='records',force_ascii=False))}
    s=base[col].agg(agg).round(2); return {'coluna':col,'registros':len(base),'resumo':{k:None if pd.isna(v) else float(v) for k,v in s.items()}}
def estatisticas(coluna,agrupar_por=''): return consulta({'coluna':coluna,'agrupar_por':agrupar_por})
def fatos_do_dataset():
    fatos=[f'A base limpa contém {len(DF)} veículos. Preço anunciado em dólares dos EUA (US$).',f'KNN: R² de teste {METRICAS["r2_teste"]:.6f}; MAE US$ {METRICAS["mae_teste"]:.2f}; RMSE US$ {METRICAS["rmse_teste"]:.2f}.']
    for c in COLUNAS_CONSULTA:
        s=DF[c]; fatos.append(f'{c}: média {s.mean():.2f}; mediana {s.median():.2f}; mínimo {s.min():.2f}; máximo {s.max():.2f}; contagem válida {s.count()}.')
    for c in CATEGORICAS:
        for v,g in DF.groupby(c): fatos.append(f'{c} {v}: {len(g)} registros; preço médio US$ {g[ALVO].mean():.2f}; mediana US$ {g[ALVO].median():.2f}.')
    for k,v in consulta({'operacao':'correlacao'})['correlacoes'].items(): fatos.append(f'Correlação de Pearson entre {k} e preço: {v:.4f}. Associação não implica causa.')
    return fatos
if not conferir_transformacao()['ok']: raise RuntimeError('Ponte do modelo não confere')
