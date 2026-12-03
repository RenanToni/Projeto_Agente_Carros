"""Compara cinco perguntas idênticas com Gemini puro e agente completo; grava as respostas reais."""
import json,time
from dotenv import load_dotenv
load_dotenv()
import agente as A
import ferramentas as F
PERGUNTAS=['Qual é o preço médio dos carros do dataset?', 'Qual combustível tem maior preço médio?', 'Estime o preço de um Volkswagen a gasolina com 150 hp, 210 km/h, aceleração de 8,5 s, 5 assentos e 250 Nm.', 'Qual atributo tem maior correlação com preço?', 'Quais são o R², o MAE e as limitações do modelo?']
def run():
    saida=[]
    for p in PERGUNTAS:
        item={'pergunta':p}
        try:item['sem_rag']=A._gemini('Você é um assistente acadêmico sobre Cars Datasets 2025. Responda em português e admita quando não tiver dados.',A.conteudo(p));item['com_rag']=A.responder(p,[])
        except Exception as e:item['erro']=str(e)
        item['avaliacao']='revisar contra gabarito; não inventar avaliação';saida.append(item);(F.BASE/'testes/comparacao_rag.json').write_text(json.dumps(saida,ensure_ascii=False,indent=2), encoding="utf-8");print(p,flush=True)
if __name__=='__main__':run()
