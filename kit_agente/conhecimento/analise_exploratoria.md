# Objetivo e origem
Cars Datasets (2025), Kaggle, Abdul Malik. O alvo preco_usd é preço anunciado em dólares, não preço FIPE ou cotação atual. Faixas de preço foram convertidas para o ponto médio. Não há ano, quilometragem, país da transação ou condição do veículo na base.

# Tratamento e atributos
A base legível conserva fabricante, combustível, nome, motor, potência em hp, torque em Nm, velocidade máxima em km/h, tempo de aceleração de zero a cem em segundos, assentos, cilindrada em cc e capacidade de bateria em kWh. Valores ausentes ficam vazios no CSV; não representam zero. O modelo usa fabricante, combustível, potência, torque, velocidade, aceleração e assentos. Motor, cilindrada e bateria foram excluídos do modelo para simplificar a conversa e evitar atributos esparsos; continuam disponíveis para análise. Imputação, codificação e escala são ajustadas apenas no treino.

# Análise exploratória
A distribuição do preço é assimétrica à direita, com carros de luxo extremos. A mediana é mais representativa do preço típico do que a média. A potência tem associação positiva com preço, mas não determina o preço sozinha. Correlação não implica causalidade. Compare contagens por grupo antes de interpretar médias.

# KNN e limites
KNN usa vizinhos no espaço transformado: numéricas imputadas e padronizadas, categóricas codificadas por one-hot. A previsão é uma estimativa, não garantia. R² mede ajuste no conjunto de teste, não porcentagem de acertos. MAE é o erro absoluto médio em dólares. A faixa empírica usa o percentil do erro absoluto de teste, não é intervalo probabilístico garantido. O RMSE de validação cruzada é muito maior que o de teste; os extremos e a variabilidade exigem cautela. Os casos semelhantes vêm da mesma base, logo não são validação independente.
