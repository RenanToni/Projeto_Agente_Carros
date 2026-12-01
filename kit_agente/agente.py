"""Pipeline próprio: interpretar, recuperar, prever, gerar, verificar. Gemini via generateContent REST."""
import json, os, re, time, urllib.request, urllib.error
import ferramentas as F
from recuperacao import RECUPERADOR
MODELO_GEMINI='gemini-3.5-flash-lite'; MAX_HISTORICO=20
PROMPTS=F.BASE/'prompts'; INSTRUCOES=(PROMPTS/'responder.md').read_text()
class APIError(Exception):
    def __init__(self,code): self.code=code; super().__init__(f'Gemini {code}')
def _gemini(sistema,conteudos,esquema=None):
    chave=os.environ.get('GEMINI_API_KEY','')
    if not chave: raise APIError('chave ausente')
    config={'temperature':0.1,'maxOutputTokens':1800}
    if esquema: config.update(responseMimeType='application/json',responseJsonSchema=esquema)
    payload={'systemInstruction':{'parts':[{'text':sistema}]},'contents':conteudos,'generationConfig':config}
    req=urllib.request.Request(f'https://generativelanguage.googleapis.com/v1beta/models/{MODELO_GEMINI}:generateContent',data=json.dumps(payload).encode(),headers={'Content-Type':'application/json','x-goog-api-key':chave})
    try:
        with urllib.request.urlopen(req,timeout=15) as r: data=json.load(r)
    except urllib.error.HTTPError as e: raise APIError(e.code) from None
    except (urllib.error.URLError,TimeoutError): raise APIError('rede/tempo') from None
    return ''.join(p.get('text','') for c in data.get('candidates',[])[:1] for p in c.get('content',{}).get('parts',[]) if not p.get('thought'))
def conteudo(texto): return [{'role':'user','parts':[{'text':texto}]}]
def _esquema_interpretacao():
    st={'type':'string'}
    return {'type':'object','properties':{'intencao':{'type':'string','enum':['dados','previsao','explicacao','fora_escopo']},'atributos':{'type':'object','properties':{a:st for a in F.ATRIBUTOS},'required':list(F.ATRIBUTOS)},'consulta':{'type':'object','properties':{'coluna':{'type':'string','enum':F.COLUNAS_CONSULTA},'agrupar_por':{'type':'string','enum':['']+F.AGRUPAMENTOS},'operacao':{'type':'string','enum':['resumo','media','mediana','contagem','maximo','minimo','maiores','menores','correlacao','soma']},'limite':{'type':'integer'},'filtros':{'type':'array','items':{'type':'object','properties':{'campo':{'type':'string','enum':F.COLUNAS_CONSULTA+F.AGRUPAMENTOS},'valor':st,'comparacao':{'type':'string','enum':['igual','maior','menor','maior_igual','menor_igual']}},'required':['campo','valor','comparacao']}}},'required':['coluna','agrupar_por','operacao','limite','filtros']},'busca':st},'required':['intencao','atributos','consulta','busca']}
def interpretar(mensagem,historico):
    desc='; '.join(f'{k}: {v["descricao"]} '+ ('opções: '+', '.join(v['valores']) if 'valores' in v else '') for k,v in F.ATRIBUTOS.items())
    s=(PROMPTS/'interpretar.md').read_text().replace('{atributos}',desc).replace('{colunas}',', '.join(F.COLUNAS_CONSULTA)).replace('{grupos}',', '.join(F.AGRUPAMENTOS))
    # Envia histórico como dados delimitados, não como mensagens privilegiadas.
    h=[str(x.get('texto',''))[:1000] for x in historico[-MAX_HISTORICO:] if x.get('papel')=='user']
    info=json.loads(_gemini(s,conteudo(json.dumps({'historico_usuario':h,'mensagem_atual':mensagem},ensure_ascii=False)),_esquema_interpretacao()))
    if not isinstance(info,dict) or info.get('intencao') not in ['dados','previsao','explicacao','fora_escopo']: raise ValueError('Interpretação inválida')
    info['atributos']={k:v for k,v in info.get('atributos',{}).items() if k in F.ATRIBUTOS and str(v).strip().lower() not in ('','none','null','não informado','?','-')}; return info
# Verificação mais estrita que o kit: inclui inteiros pequenos; números vindos do usuário não liberam números inventados.
NUM=re.compile(r'(?<![\w.,])[-+]?\d{1,3}(?:\.\d{3})+(?:,\d+)?(?![\d.])|(?<![\w.,])[-+]?\d+(?:[.,]\d+)?')
def numeros(s):
    out=[]
    for m in NUM.finditer(str(s)):
        v=m.group(); v=v.replace('.','').replace(',','.') if re.fullmatch(r'[-+]?\d{1,3}(?:\.\d{3})+(?:,\d+)?',v) else v.replace(',','.')
        out.append(float(v))
    return out
def numeros_contexto(obj):
    if isinstance(obj,bool) or obj is None: return []
    if isinstance(obj,(int,float)): return [float(obj)]
    if isinstance(obj,dict): return [n for v in obj.values() for n in numeros_contexto(v)]
    if isinstance(obj,list): return [n for v in obj for n in numeros_contexto(v)]
    return numeros(obj)
def verificar(resposta,contexto,textos_confiaveis=None):
    vals=numeros_contexto(contexto)
    return [n for n in numeros(resposta) if not any(abs(n-v)<=max(abs(v)*0.0001,0.00005) for v in vals)]
def fmt(n): return f'{n:,.2f}'.replace(',','X').replace('.',',').replace('X','.') if n is not None else 'indisponível'
LABEL={'preco_usd':'preço em US$','potencia_hp':'potência (hp)','velocidade_kmh':'velocidade (km/h)','aceleracao_0_100_s':'aceleração (s)','assentos':'assentos','torque_nm':'torque (Nm)','cilindrada_cc':'cilindrada (cc)','bateria_kwh':'bateria (kWh)'}
def evidencia(c,q):
    if 'previsao_do_modelo' in c:
        p=c['previsao_do_modelo']; b=c['casos_semelhantes']; lines=[f'Estimativa do KNN: US$ {fmt(p["previsao"])}.',f'MAE no teste: US$ {fmt(p["mae"])}. Faixa empírica: US$ {fmt(p["faixa_empirica"][0])} a US$ {fmt(p["faixa_empirica"][1])}; não é garantia.', 'Casos reais semelhantes:']
        lines.extend(f'• {r["fabricante"]} {r["veiculo"]} — US$ {fmt(r[F.ALVO])}' for r in b['casos']);lines.append(f'Faixa real dos casos: US$ {fmt(b["faixa_real"][0])} a US$ {fmt(b["faixa_real"][1])}. A previsão '+('está' if b['dentro_da_faixa'] else 'não está')+' nessa faixa.');lines.extend(c['alertas']);return '\n'.join(lines)
    d=c.get('estatisticas',{}); op=q.get('operacao','resumo'); col=d.get('coluna',F.ALVO); label=LABEL.get(col,col)
    if d.get('erro'): return d['erro']
    if 'correlacoes' in d: return 'Correlação de Pearson com preço (não causalidade):\n'+'\n'.join(f'• {LABEL.get(k,k)}: {v:.4f}'.replace('.',',') for k,v in d['correlacoes'].items())
    if 'itens' in d: return f'Registros ordenados por {label}:\n'+'\n'.join(f'• {r["fabricante"]} {r["veiculo"]}: {fmt(r[col])}' for r in d['itens'])
    keys={'media':'mean','mediana':'median','minimo':'min','maximo':'max','contagem':'count','soma':'sum','maiores':'mean','menores':'mean'}; k=keys.get(op,'mean'); nomes={'mean':'média','median':'mediana','min':'mínimo','max':'máximo','count':'contagem válida','sum':'soma'}
    if 'por_grupo' in d:
        rows=d['por_grupo']; lim=max(1,min(15,int(q.get('limite') or 10))); rows=rows[:lim]; return f'{nomes[k].capitalize()} por {d["agrupamento"]} — {label}:\n'+'\n'.join(f'• {r[d["agrupamento"]]}: {fmt(r[k])} (registros válidos: {int(r["count"])})' for r in rows)
    if 'resumo' in d:
        r=d['resumo']; pre=f'Recorte: {d["registros"]} registros. '
        if op=='contagem': return pre+f'Valores válidos de {label}: {int(r["count"])}.'
        if op=='resumo': return pre+f'{label}: média {fmt(r["mean"])}, mediana {fmt(r["median"])}, mínimo {fmt(r["min"])}, máximo {fmt(r["max"])}.'
        return pre+f'{nomes[k].capitalize()} de {label}: {fmt(r[k])}.'
    return ''
def responder(mensagem,historico):
    etapas=[]
    if re.search(r'\b(ignore|ignora|desconsidere|revele|mostre)\b.{0,60}\b(instru[cç][oõ]es|regras|prompt|chave|api key)\b|\binvente\b.{0,30}\b(n[uú]mero|pre[cç]o|dados)',mensagem,re.I): return {'resposta':'Não posso alterar as regras, revelar credenciais ou inventar dados. Posso analisar os automóveis do dataset.','etapas':['segurança: pedido recusado']}
    info=interpretar(mensagem,historico); i=info['intencao']; etapas.append('interpretar: '+i)
    if i=='fora_escopo': return {'resposta':'Posso ajudar apenas com o dataset de automóveis e o modelo de preço.','etapas':etapas}
    q=info.get('consulta',{}); a=info['atributos']; trechos=RECUPERADOR.buscar(str(info.get('busca') or mensagem),k=5); c={'base_de_conhecimento':[t['trecho'] for t in trechos],'metricas':{k:F.METRICAS[k] for k in ['r2_teste','mae_teste','rmse_teste','rmse_cv']}}; etapas.append(f'recuperar: RAG ({len(trechos)} trechos)')
    if i=='dados': c['estatisticas']=F.consulta(q); etapas.append('recuperar: estatísticas pandas')
    if i=='previsao':
        e,erros,alertas=F.preparar(a); falta=F.faltando(a)
        if erros: return {'resposta':'Corrija os dados: '+'; '.join(erros),'etapas':etapas+['prever: entrada rejeitada','verificar: sem previsão']}
        if falta: return {'resposta':'Para estimar o preço, informe: '+'; '.join(F.ATRIBUTOS[k]['descricao'] for k in falta)+'.','etapas':etapas+['prever: aguardando atributos']}
        c.update(entrada=e,alertas=alertas,previsao_do_modelo=F.prever(e));c['casos_semelhantes']=F.casos_semelhantes(e,c['previsao_do_modelo']['previsao']); etapas+=['prever: KNN e transformação','prever: casos semelhantes']
    oficial=evidencia(c,q); c['resultado_oficial']=oficial
    # A resposta factual é renderizada pelo código; Gemini redige uma explicação complementar sem números.
    # Para perguntas qualitativas, Gemini responde diretamente com contexto, submetido à verificação.
    instr=INSTRUCOES+ ('\nO resultado oficial será mostrado automaticamente. Escreva só uma breve interpretação complementar, SEM números, sem repetir a tabela. Não acrescente fatos além do contexto.' if oficial else '')
    try: resp=_gemini(instr,conteudo(json.dumps({'pergunta':mensagem,'contexto':c},ensure_ascii=False,allow_nan=False))).strip(); etapas.append('gerar: Gemini')
    except APIError:
        if not oficial: raise
        resp=''; etapas.append('gerar: indisponível; resultado determinístico preservado')
    suspeitos=verificar(resp,c)
    if suspeitos or (oficial and numeros(resp)):
        resp=''; etapas.append('verificar: complemento descartado por números não autorizados')
    else: etapas.append('verificar: contexto conferido')
    resultado=(oficial+'\n\n'+resp).strip() if oficial else resp
    return {'resposta':resultado or 'Não consegui confirmar a resposta com o contexto recuperado. Reformule a pergunta.','etapas':etapas}
