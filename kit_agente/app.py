import os, time, logging
from collections import defaultdict,deque
from threading import Lock
from flask import Flask,jsonify,request,send_from_directory
from dotenv import load_dotenv
load_dotenv()
import agente
import ferramentas as F
app=Flask(__name__,static_folder='static'); app.config['MAX_CONTENT_LENGTH']=64*1024
acessos=defaultdict(deque); lock=Lock()
def limite(ip):
    now=time.monotonic()
    with lock:
        for k,maximo,janela in [('global',150,86400),(ip,40,600)]:
            fila=acessos[k]
            while fila and now-fila[0]>janela: fila.popleft()
            if len(fila)>=maximo:return True
        acessos['global'].append(now); acessos[ip].append(now);return False
@app.get('/')
def pagina():return send_from_directory(app.static_folder,'index.html')
@app.get('/saude')
def saude():return jsonify(ok=True,modelo=agente.MODELO_GEMINI,ponte=F.conferir_transformacao()['ok'],chave_configurada=bool(os.getenv('GEMINI_API_KEY')))
@app.post('/api/chat')
def chat():
    d=request.get_json(silent=True)
    if not isinstance(d,dict) or not isinstance(d.get('mensagem'),str) or not 0<len(d['mensagem'].strip())<=1000:return jsonify(erro='Mensagem inválida ou longa demais.'),400
    if limite(request.remote_addr or '?'):return jsonify(erro='Limite de mensagens atingido.'),429
    h=d.get('historico',[]); h=[x for x in h[-20:] if isinstance(x,dict)] if isinstance(h,list) else []
    try:
        r=agente.responder(d['mensagem'],h);app.logger.info('etapas=%s',r['etapas']);return jsonify(r)
    except agente.APIError as e:return jsonify(erro=f'Gemini indisponível ({e.code}). Verifique a chave e a cota gratuita.'),503
    except Exception:app.logger.exception('Falha interna');return jsonify(erro='Não foi possível processar a pergunta. Reformule.'),500
if __name__=='__main__':app.run(host='0.0.0.0',port=int(os.getenv('PORT',5000)))
