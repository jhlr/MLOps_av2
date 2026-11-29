# MLOps AV2 — Monitoramento de SLA, Latência e Data/Model Drift

Entregáveis da AV2 (Parte 2) de MLOps para o serviço de leitura de medidores de energia (**Leiturista**), servido via **BentoML** no endpoint `POST /predict`.

> **Estado dos resultados.** Os números abaixo vêm dos arquivos em `reports/`, não de uma execução nova. Os JSONs foram gerados por versões anteriores dos scripts. Para regenerá-los, rode os scripts com o servidor no ar (seção 3). Os valores de drift na saída (confiança) não reproduzem a partir das amostras salvas; veja a seção 3.2.

---

## 1. Estrutura

```text
MLOps_av2/
├── app/mlops_app.py              # Dashboard Streamlit (lê reports/; aba de carga ao vivo)
├── scripts/
│   ├── _common.py                # Utilitários compartilhados (amostragem, vazamento, envio)
│   ├── benchmark_endpoint.py     # Latência: percentis, boxplot, violin
│   └── drift_monitoring.py       # Drift: KS (entrada e confiança) e PSI (funcao)
├── src/leiturista/
│   └── service.py                # Serviço BentoML (importa .inference, ausente neste repo)
├── reports/                      # Saídas salvas (JSON, PNG, HTML)
├── requirements.txt
└── README.md
```

Os dados de imagem ficam em `data/FotosNeoenergia/` e não são versionados (`.gitignore`).

---

## 2. Latência (SLA)

Arquivo: `reports/benchmark_latencia.json` (**n = 50**, 0 erros, 5 de warm-up).

| Estatística | Valor |
|---|---|
| Mínimo | 909,2 ms |
| P25 | 1.235,0 ms |
| Mediana (P50) | 1.886,1 ms |
| Média | 3.066,4 ms |
| P75 | 4.085,8 ms |
| P90 | 6.898,7 ms |
| P95 | 8.558,8 ms |
| P99 | 10.315,5 ms (instável com n = 50) |
| Máximo | 10.715,7 ms |

A distribuição tem cauda longa à direita. O P95 (8,56 s) está muito acima de um alvo de 400 ms e acima de 1 s. Para um SLA mais restrito, seria preciso quantizar os modelos ONNX, fazer batching ou rodar o TrOCR em GPU. Essas são hipóteses de otimização, não resultados medidos neste repo.

Limitações:
- Medição sequencial, um cliente: mede latência, não throughput.
- Com n = 50, o P99 é estimativa instável. O script agora grava um aviso quando n < 100.

---

## 3. Drift (entrada e saída)

Referência: fotos de 21/05 e 22/05/2026. Produção: fotos de 03/07/2026. n = 100 por grupo. Os diretórios são disjuntos, e o script confere por hash de conteúdo que nenhuma imagem aparece nos dois conjuntos.

### 3.1 Resultados salvos

| Variável | Teste | Valor | p-valor | Leitura correta |
|---|---|---|---|---|
| Brilho médio (entrada) | KS | 0,120 | 0,47 | Acima do limiar heurístico de 0,10, **não significativo** |
| Desvio padrão de pixel (entrada) | KS | 0,110 | 0,58 | Idem, **não significativo** |
| Confiança OCR (saída), valor salvo | KS | 0,030 | 1,00 | Ver 3.2 |
| Função predita (saída) | PSI | 0,0020 | — | Estável (< 0,10) |

Com n = 100 por grupo, o valor crítico do KS a α = 0,05 é ≈ 0,19. Os alertas de entrada são **heurísticos**: o KS passa de 0,10, mas o teste não rejeita a hipótese de mesma distribuição. Não há evidência de mudança significativa na entrada.

Decomposição do PSI (`funcao`): leitura_normal 45% → 47%; leitura_incerta 38% → 36%; sem_leitura_detectada 17% → 17%.

### 3.2 Inconsistência a resolver

Recalculando o KS da confiança a partir das 200 amostras salvas em `dados_amostrais` (mesma função `ks_2samp`), obtém-se **KS = 0,14, p = 0,28**. O JSON registra 0,03 com p = 1,00. Ou o JSON foi gerado de outra execução, ou o cálculo divergiu. Não há como saber sem reexecutar.

Além disso, a confiança tem muitos zeros (16 em referência, 14 em produção), que representam "sem leitura". Esses zeros pesam no KS. Por isso a confiança precisa ser lida junto com a taxa de sem-leitura.

O PSI não pode ser recalculado a partir do JSON salvo, porque as predições categóricas não foram gravadas. A versão atual do script grava `funcao_ref` e `funcao_prod`.

### 3.3 O que estes testes não provam

- **Drift na saída mede estabilidade, não acurácia.** Sem rótulos verdadeiros, o PSI estável não prova que as leituras estão certas. Um modelo pode ficar confiantemente errado.
- **Causa não verificada.** O repositório não tem metadados de horário, clima ou câmera. Explicações como "sol forte em Julho" são hipóteses a testar, não conclusões.
- **Treino não auditado.** Se os modelos de OCR foram ajustados com fotos de maio, a referência está contaminada e o baseline é otimista. Não há código de treino neste repo para confirmar a separação.

---

### 3.4 Escolha da referência

A especificação da AV2 diz que, para um modelo treinado, a referência deve ser o conjunto de treino, e que, para um modelo pronto, deve ser um conjunto curado de entradas ideais.

O projeto usa fine-tuning do TrOCR no UFPR-AMR (`src/leiturista/paths.py`). Mesmo assim, a referência aqui são as fotos de campo de maio/2026, que o script descreve como "condições mais controladas". **Isso é um desvio da regra do treino.** Ele só se sustenta se as fotos de maio não fizerem parte do treino nem da validação, o que o repo não comprova. Até a equipe confirmar essa separação, a referência deve ser tratada como **curado de campo**, e não como conjunto de treino.

---

## 4. Manual de uso

### Pré-requisitos

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### Servidor BentoML

```bash
PYTHONPATH=src bentoml serve leiturista.service:LeituristaService --port 3000
```

> Instale o pacote com os extras de inferência antes: `pip install -e ".[inference]"`. Os pesos do TrOCR precisam estar em `models/` (gitignored); sem eles o serviço sai com mensagem clara. Os scripts de benchmark e drift dependem do servidor.

### Benchmark de latência

```bash
python scripts/benchmark_endpoint.py --n 150 --port 3000 --warm 5
```

Gera `reports/benchmark_latencia.{json,png,html}`. `--n` deve ser ≥ 100 (exigência da AV2) e o script aborta se restarem menos de 100 requisições válidas.

### Monitoramento de drift

```bash
python scripts/drift_monitoring.py --n 100 --port 3000
```

Gera `reports/drift_resultados.json` (com `dados_amostrais`), três PNGs e `drift_completo.html`. O script aborta se a taxa de erro de inferência passar de 5% em qualquer conjunto, para não publicar drift causado por falha do serviço. Erros ficam fora dos cálculos de KS e PSI de saída e são contados em `erros_referencia` e `erros_producao`.

### Dashboard

```bash
streamlit run app/mlops_app.py --server.port 8503
```

Lê `reports/` e não precisa do servidor. A aba "Disparo de Carga ao Vivo" exige o servidor e sobrescreve `reports/benchmark_latencia.json`.

---

## 5. Pendências

1. Reexecutar `drift_monitoring.py` e `benchmark_endpoint.py` e commitar os novos `reports/`. Os atuais refletem versões antigas dos scripts.
3. Rotular uma amostra de produção para medir acurácia real, não só estabilidade.
4. Documentar a separação de treino, validação e referência, e confirmar que a referência não foi usada para treinar os modelos.
5. Fixar versões em `requirements.txt` (hoje são só limites inferiores).

---

## 6. Referências

- Beyer, B., Jones, C., Petoff, J., & Murphy, N. R. (eds.) (2016). *Site Reliability Engineering: How Google Runs Production Systems*. O'Reilly. (SLOs e percentis de latência.)
- Gama, J., Žliobaitė, I., Bifet, A., Pechenizkiy, M., & Bouchachia, A. (2014). A survey on concept drift adaptation. *ACM Computing Surveys*, 46(4), 44:1–44:37.
- Hyndman, R. J., & Fan, Y. (1996). Sample quantiles in statistical packages. *The American Statistician*, 50(4), 361–365. (Definição de quantis usada pelo NumPy por padrão.)
- Massey, F. J. (1951). The Kolmogorov-Smirnov test for goodness of fit. *Journal of the American Statistical Association*, 46(253), 68–78.
- Siddiqi, N. (2006). *Credit Risk Scorecards: Developing and Implementing Intelligent Credit Scoring*. Wiley. (Uso do PSI para estabilidade de populações.)
- Tukey, J. W. (1977). *Exploratory Data Analysis*. Addison-Wesley. (Boxplot.)
