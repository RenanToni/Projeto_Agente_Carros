"""Limpeza deterministica do dataset Cars Datasets (2025).

A limpeza de texto independe de estatisticas do conjunto completo.
Imputacao, padronizacao e encoding DEVEM permanecer no Pipeline de treino.
"""
from __future__ import annotations
import re
import unicodedata
import numpy as np
import pandas as pd

COLUNAS = [
    'Company Names', 'Cars Names', 'Engines', 'CC/Battery Capacity',
    'HorsePower', 'Total Speed', 'Performance(0 - 100 )KM/H',
    'Cars Prices', 'Fuel Types', 'Seats', 'Torque'
]
CATEGORICAS = ['fabricante', 'motor', 'combustivel']
NUMERICAS = ['cilindrada_cc','bateria_kwh','potencia_hp',
            'velocidade_kmh','aceleracao_0_100_s','assentos','torque_nm']
ATRIBUTOS = CATEGORICAS + NUMERICAS
ALVO = 'preco_usd'
PADRAO_NUMERO = re.compile(r'(?<!\w)\d[\d,]*(?:\.\d+)?')


def _texto(valor):
    if pd.isna(valor): return ''
    return str(valor).strip()


def _valores_numericos(valor):
    """Extrai numeros com virgulas de milhar (padrao no CSV original)."""
    txt = _texto(valor)
    if not txt or txt.lower() in {'n/a', 'na', 'none', 'null', '-', '?'}:
        return []
    retorno = []
    for s in PADRAO_NUMERO.findall(txt):
        try: retorno.append(float(s.replace(',', '')))
        except ValueError: pass
    return retorno


def numero_central(valor):
    """Usa ponto medio das faixas; caso contrario, primeiro numero."""
    txt = _texto(valor)
    vals = _valores_numericos(txt)
    if not vals: return np.nan
    tem_faixa = bool(re.search(r'\d\s*(?:-|–|—|\bto\b|\ba\b)\s*[$€£]?\s*\d', txt, re.I))
    if tem_faixa and len(vals) >= 2:
        return (vals[0] + vals[1]) / 2
    return vals[0]


def valor_preco(valor):
    txt = _texto(valor)
    if not txt or ('€' in txt or '£' in txt or '₹' in txt):
        # Evita assumir que outra moeda e dolar; nao faz conversoes implicitas.
        return np.nan
    v = numero_central(txt)
    return v if np.isfinite(v) and v > 0 else np.nan


def valor_assentos(valor):
    txt = _texto(valor)
    if re.fullmatch(r'\s*\d+\s*\+\s*\d+\s*', txt):
        return float(sum(int(x) for x in re.findall(r'\d+', txt)))
    v = numero_central(txt)
    if np.isfinite(v) and 1 <= v <= 30 and float(v).is_integer():
        return v
    return np.nan


def volume_ou_bateria(valor):
    txt = _texto(valor).lower()
    v = numero_central(txt)
    if not np.isfinite(v): return np.nan, np.nan
    if re.search(r'kwh|kw-h|battery|bateria', txt):
        return np.nan, v
    if re.search(r'\bcc\b|cm3|cm³', txt):
        return v, np.nan
    if re.search(r'\bl\b|lit(?:er|re|ro)', txt):
        return v * 1000, np.nan
    return np.nan, np.nan


def normalizar_categoria(valor):
    v = _texto(valor).upper()
    return re.sub(r'\s+', ' ', v) if v and v not in {'N/A','NA','NULL','NONE','-'} else np.nan


def normalizar_combustivel(valor):
    v = normalizar_categoria(valor)
    if not isinstance(v, str): return np.nan
    if 'HYBR' in v or 'HYRBR' in v or 'HIBR' in v:
        if 'PLUG' in v or 'PHEV' in v: return 'HIBRIDO PLUG-IN'
        return 'HIBRIDO'
    if 'ELECT' in v or 'EV' == v: return 'ELETRICO'
    if 'DIESEL' in v and ('PETROL' in v or 'GAS' in v): return 'MISTO (DIESEL/GASOLINA)'
    if 'DIESEL' in v: return 'DIESEL'
    if 'PETROL' in v or 'GASOLINE' in v: return 'GASOLINA'
    return v


def preparar_dados(bruto: pd.DataFrame):
    faltantes = set(COLUNAS) - set(bruto.columns)
    if faltantes:
        raise ValueError(f'Colunas ausentes no CSV: {sorted(faltantes)}; encontradas: {bruto.columns.tolist()}')
    inicial = len(bruto)
    dados = bruto[COLUNAS].copy().drop_duplicates()
    dados['fabricante'] = dados['Company Names'].map(normalizar_categoria)
    dados['motor'] = dados['Engines'].map(normalizar_categoria)
    dados['combustivel'] = dados['Fuel Types'].map(normalizar_combustivel)
    vol_bat = dados['CC/Battery Capacity'].apply(volume_ou_bateria)
    dados['cilindrada_cc'] = vol_bat.map(lambda pair: pair[0])
    dados['bateria_kwh'] = vol_bat.map(lambda pair: pair[1])
    dados['potencia_hp'] = dados['HorsePower'].map(numero_central)
    dados['velocidade_kmh'] = dados['Total Speed'].map(numero_central)
    dados['aceleracao_0_100_s'] = dados['Performance(0 - 100 )KM/H'].map(numero_central)
    dados['assentos'] = dados['Seats'].map(valor_assentos)
    dados['torque_nm'] = dados['Torque'].map(numero_central)
    dados[ALVO] = dados['Cars Prices'].map(valor_preco)
    # Valores absurdos ou negativos sao tratados como ausentes nos atributos.
    limites = {'cilindrada_cc':(100, 15000), 'bateria_kwh':(1, 300),
               'potencia_hp':(1, 3000), 'velocidade_kmh':(20, 600),
               'aceleracao_0_100_s':(1, 60), 'assentos':(1,30),
               'torque_nm':(1, 8000)}
    for col, (mi, ma) in limites.items():
        dados[col] = pd.to_numeric(dados[col], errors='coerce')
        dados.loc[~dados[col].between(mi, ma), col] = np.nan
    removidas_por_preco = int(dados[ALVO].isna().sum())
    dados = dados.dropna(subset=[ALVO]).reset_index(drop=True)
    auditoria = {
        'linhas_originais':int(inicial), 'duplicadas_removidas':int(inicial - len(bruto[COLUNAS].drop_duplicates())),
        'sem_preco_valido': removidas_por_preco, 'linhas_modelaveis':int(len(dados)),
        'colunas_originais':len(COLUNAS), 'atributos_utilizados':len(ATRIBUTOS),
        'faixas_preco_original':int(bruto['Cars Prices'].astype(str).str.contains(r'\d\s*[-–]\s*\$?\s*\d',regex=True).sum())
    }
    return dados, auditoria
