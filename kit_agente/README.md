# AutoSense AI — UNOESC | Trabalho Final
**Lucas Morozo e Renan Toniazzo** — Engenharia da Computação, 2026/2.

Agente conversacional sobre Cars Datasets (2025), com consultas ao CSV e previsão de preços anunciados em US$. Adaptação do kit do professor, com Gemini **gemini-3.5-flash-lite** (plano gratuito), RAG local e KNN. Não é cotação FIPE nem recomendação de compra.

## Publicar no Render (serviço que já está no ar)
1. Abra o repositório **do grupo** usado no Render. Faça backup/branch do kit antes de trocar os arquivos; não apague `.git` nem recrie o repositório. Copie os arquivos desta pasta para a raiz. Remova os antigos exemplos de aluguel (`treinar_exemplo.py`, `exemplo_classificacao/`, `exemplo_transformacao/`, `versao_streamlit/` e o conteúdo antigo de `conhecimento/`), se existirem. Não remova `modelo/`, `dados/`, `prompts/`, `static/` desta versão. Garanta que o arquivo de modelo `.joblib` está no GitHub, não ignorado.
2. Cada integrante revise o código, faça alterações reais e registre commits próprios antes do prazo. Não simulem histórico. Se o feedback do trabalho anterior apontar correções adicionais, apliquem antes da entrega.
3. No Render, use o Web Service existente, branch `main` (ou a branch já ligada ao serviço), Root Directory vazio se os arquivos estiverem na raiz, Python 3.13.5, Free. Build Command: `pip install -r requirements.txt`. Start Command: `gunicorn app:app --workers 1 --threads 4 --timeout 60`. Health Check Path: `/saude`. Configure `PYTHON_VERSION=3.13.5` e preserve `GEMINI_API_KEY` no painel. Nunca copie a chave para GitHub. Não habilite faturamento.
4. Manual Deploy > Deploy latest commit (ou auto deploy). Acesse `/saude` e confirme `ok=true`, `ponte=true`, `chave_configurada=true`. Abra `/` e teste chat real; o status de saúde não testa a API. Caso o serviço do kit esteja em outro repositório, faça as mudanças nele, não necessariamente no antigo autosense-ai.
5. Preencha `links.txt` com URL real do app, URL do GitHub, `git rev-parse HEAD` (hash do commit efetivamente publicado, conferido no Render) e informação sobre chave reserva, sem valor da chave. Entregue até 02/12 às 23h59. Depois, congele a branch publicada e o deploy até a arguição; mantenha o app até 10/12.

## Executar localmente (PowerShell/terminal)
```sh
python -m venv .venv
# Windows: .venv\Scripts\Activate.ps1
# Linux/macOS: source .venv/bin/activate
python -m pip install -r requirements.txt
python conferir.py
python testar_sem_api.py
python app.py
```
Copie `.env.example` para `.env` e configure a chave em ambiente local, sem versioná-la. Abra http://localhost:5000. O modelo está treinado, não é necessário executar `treinar.py` no Render. Para reproduzir: `python treinar.py` (usa o CSV original). Python e versões da biblioteca devem coincidir com as do modelo salvo. `modelo/amostra_conferencia.json` é gerada no treino e conferida ao iniciar.

## Fluxo do pipeline
1. `agente.interpretar`: chamada direta REST `models/{modelo}:generateContent`, com esquema JSON, sem function calling nem API de agentes; histórico do usuário delimitado.
2. `recuperacao.py`: TF-IDF de palavras (unigramas/bigramas) e caracteres, combinação de similaridades de cosseno, expansão de termos do domínio; trechos do Markdown e fatos calculados no CSV. `ferramentas.consulta`: Pandas para contagem, média, mediana, extremos, soma, correlação, filtros, ranking e comparação de grupos.
3. `ferramentas.preparar`: pede atributos ausentes, valida tipos/unidades, rejeita entradas impossíveis e avisa quando valores extrapolam a faixa do CSV. `para_o_modelo` monta DataFrame; Pipeline salvo executa a mesma imputação, padronização, one-hot e escala inversa do alvo. `prever` roda KNN e `casos_semelhantes` usa distância euclidiana no espaço transformado para buscar exemplos da base. A faixa empírica usa P90 dos erros absolutos de teste, não intervalo de confiança.
4. `agente._gemini`: redação com contexto recuperado; os números essenciais de consultas e previsões são formatados pelo código, e o Gemini redige complemento qualitativo.
5. `agente.verificar`: compara valores do texto gerado com números do contexto; não autoriza números apenas porque o usuário os mencionou. Complemento numérico é descartado quando há resultado determinístico. Para explicações sem resultado tabular, números suspeitos também bloqueiam o texto. Verificador não prova coerência semântica; saída factual determinística reduz essa limitação.

## Dataset e modelo
Fonte: https://www.kaggle.com/datasets/abdulmalik1518/cars-datasets-2025. CSV original recuperado da entrega anterior (1218 linhas); limpeza original, 1212 registros. O nome do carro não é preditor. Mantivemos sete atributos: fabricante, combustível, potência hp, velocidade km/h, aceleração em segundos, assentos e torque Nm. Excluímos motor (alta cardinalidade), cilindrada e bateria (ausências estruturais), para reduzir atrito no chat. Todos os atributos originais limpos permanecem disponíveis para consulta. KNN com divisão 80/20, seed 42, busca de hiperparâmetros por RMSE em CV de cinco dobras. Métricas novas: R² 0,919820, MAE US$ 31.740,42, RMSE US$ 94.119,88, RMSE CV US$ 414.530,55. O conjunto de teste é o mesmo do estudo anterior; a comparação é descritiva e não prova generalização. Preços são anunciados, assimétricos e com extremos. A faixa de erro não garante cobertura em casos novos.

## O que mudamos em relação ao kit
- Dataset automotivo, sete preditores e Pipeline KNN treinado no dataset anterior.
- Busca híbrida local: TF-IDF de palavras e caracteres, expansão de termos automotivos; fatos por categoria em trechos separados.
- Consultas com filtros, ordenação, comparação de grupos e correlação de Pearson; tabelas e resultados principais gerados por código.
- Casos similares no mesmo espaço transformado do KNN; alerta de extrapolação e comparação com faixa real; faixa de erro empírico baseada em resíduos de teste.
- Verificação numérica mais restritiva, inclusive números pequenos; descarte de complemento suspeito; não confia em números fornecidos em mensagens para validar geração.
- Interface responsiva, perguntas rápidas, histórico da sessão, etapas de execução e nova conversa. Limite por IP e global, tamanho de mensagens e bloqueio básico de injeção de prompt. Chave só no servidor.
- Scripts de teste local (fixtures explicitamente identificadas), teste real e comparação com/sem RAG.

## Testes e comparação (antes da entrega)
`python testar_sem_api.py`: 14 testes locais com interpretação e redação simuladas por fixtures. Não comprovam API ou compreensão real. Resultados em `testes/resultados_locais.json`.
`python testar_online.py`: 12 perguntas reais, registra em `testes/resultados_online.json`. Verifique números em `conferir.py`, respostas e etapas, tempo inferior a 60 s, e corrija falhas. Complete a avaliação humana.
`python comparar_sem_rag.py`: cinco perguntas iguais ao Gemini puro e ao agente completo, grava `testes/comparacao_rag.json`. Compare com gabarito e registre diferenças reais no relatório; não invente respostas. Os scripts gastam chamadas da cota gratuita; execute com a chave válida sem ativar faturamento.

## Limitações e segurança
Sem ano, quilometragem e contexto local de venda, os preços não correspondem ao mercado brasileiro atual. R² não é acurácia; CV mostra grande variabilidade. O KNN não extrapola de forma confiável; a faixa empírica não é intervalo probabilístico. Histórico no navegador, sem persistência de usuários. Resistência a injeção é parcial, não garantia absoluta; não há acesso a chaves ou execução de instruções arbitrárias pelo modelo. A chave e o feedback do professor não estavam disponíveis durante a geração deste pacote; teste de integração, confirmação do deploy e revisão dos integrantes são pendências.

## Arquivos
`app.py` Flask; `agente.py` pipeline; `ferramentas.py` dados/modelo; `recuperacao.py` RAG; `preprocessamento.py` limpeza original; `treinar.py` reprodução; `dados/` CSV original e legível; `modelo/` joblib, métricas, conferência; `prompts/`; `conhecimento/`; `static/`; `testes/`; `links.txt` modelo; `trabalho_anterior.ipynb` referência executada; `render.yaml` configuração opcional para novo serviço.
