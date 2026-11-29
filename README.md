# MLOps AV2 — Monitoramento de SLA, Latência e Data/Model Drift

Entregáveis da AV2 (Parte 2) de MLOps para o serviço de leitura de medidores de energia (**Leiturista**), servido via **BentoML** no endpoint `POST /predict`.

> **Estado dos resultados.** Os números abaixo vêm da execução mais recente dos scripts (benchmark com n = 100, drift com n = 100) contra o pacote `leiturista` local, em uma única máquina. Essa execução é mais lenta que a anterior e não está validada contra outros ambientes. A latência alta precisa ser investigada antes de ser usada como SLA. Os valores de drift na saída (confiança) mudaram entre execuções; veja a seção 3.2.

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

Arquivo: `reports/benchmark_latencia.json` (**n = 100 válidas**, 0 erros de medição, 0 de warm-up, 5 de warm-up descartadas). Execução com a máquina sob carga entre 9 e 13 em 8 núcleos.

| Estatística | Valor |
|---|---|
| Mínimo | 634,3 ms |
| P25 | 1.451,9 ms |
| Mediana (P50) | 3.386,1 ms |
| Média | 7.428,3 ms |
| P75 | 12.461,6 ms |
| P90 | 18.668,4 ms |
| P95 | 20.736,0 ms |
| P99 | 35.122,5 ms |
| Máximo | 38.901,1 ms |

A distribuição tem cauda longa à direita. O P95 (20,7 s) está cerca de 50 vezes acima de um alvo de 400 ms e 20 vezes acima de 1 s. As execuções anteriores (n = 50 e n = 150) deram P95 entre 8,6 s e 27,6 s, então a latência alta é recorrente. A causa não foi isolada: o servidor registra o mesmo tempo, então o gargalo está dentro do endpoint, não na rede. A carga da máquina pode inflar o número, mas isso não foi medido em condição ociosa. **Não use este número como SLA antes de isolar a causa.**

Limitações:
- Medição sequencial, um cliente: mede latência, não throughput.
- Os erros de medição das execuções anteriores foram timeouts de 60 s do servidor (504), registrados no log do BentoML.

---

## 3. Drift (entrada e saída)

Referência: fotos de 21/05 e 22/05/2026. Produção: fotos de 03/07/2026. n = 100 por grupo. Os diretórios são disjuntos, e o script confere por hash de conteúdo que nenhuma imagem aparece nos dois conjuntos.

### 3.1 Resultados salvos

Execução atual: 100 referências e 100 produções, 0 erros de inferência em ambos os conjuntos.

| Variável | Teste | Valor | p-valor | Leitura correta |
|---|---|---|---|---|
| Brilho médio (entrada) | KS | 0,120 | 0,47 | Acima do limiar heurístico de 0,10, **não significativo** |
| Desvio padrão de pixel (entrada) | KS | 0,110 | 0,58 | Idem, **não significativo** |
| Confiança OCR (saída) | KS | 0,050 | 1,00 | Rotulado "drift leve" pelo limiar heurístico; p ≈ 1, sem evidência de mudança |
| Função predita (saída) | PSI | 0,0041 | — | Estável (< 0,10) |

Com n = 100 por grupo, o valor crítico do KS a α = 0,05 é ≈ 0,19. Os alertas de entrada são **heurísticos**: o KS passa de 0,10, mas o teste não rejeita a hipótese de mesma distribuição.

Decomposição do PSI (`funcao`): leitura_normal 50% → 52%; leitura_incerta 11% → 12%; sem_leitura_detectada 39% → 36%.

### 3.2 Inconsistência a resolver

Na execução anterior, o KS da confiança registrado (0,03) não batia com o recalculado a partir das amostras (0,14). Na execução atual, o registrado é 0,05 com p = 0,9997. Os valores variam entre execuções com os mesmos conjuntos de imagens, e a causa não foi isolada. A regeneração atual salva `dados_amostrais` no mesmo arquivo que as estatísticas, então é possível recalcular e conferir.

Além disso, a confiança tem muitos zeros (16 em referência, 14 em produção), que representam "sem leitura". Esses zeros pesam no KS. Por isso a confiança precisa ser lida junto com a taxa de sem-leitura.

O PSI não pode ser recalculado a partir do JSON salvo, porque as predições categóricas não foram gravadas. A versão atual do script grava `funcao_ref` e `funcao_prod`.

### 3.3 O que estes testes não provam

- **Drift na saída mede estabilidade, não acurácia.** Sem rótulos verdadeiros, o PSI estável não prova que as leituras estão certas. Um modelo pode ficar confiantemente errado.
- **Causa não verificada.** O repositório não tem metadados de horário, clima ou câmera. Explicações como "sol forte em Julho" são hipóteses a testar, não conclusões.
- **Treino não auditado.** Se os modelos de OCR foram ajustados com fotos de maio, a referência está contaminada e o baseline é otimista. Não há código de treino neste repo para confirmar a separação.

---

### 3.4 Escolha da referência

A especificação da AV2 diz que, para um modelo treinado, a referência deve ser o conjunto de treino, e que, para um modelo pronto, deve ser um conjunto curado de entradas ideais.

O modelo de reconhecimento do Leiturista (CRNN, `lab-02/ARQUITETURA.md`, seção 11) foi treinado com os lotes de maio, e a validação usou o lote `220526_0408`:

- **Treino:** `200526_0352` e `210526_0335` (547 recortes).
- **Validação:** `220526_0408` (264 recortes). Limiares e temperatura foram escolhidos só nesse conjunto.
- **Teste:** `030726_0121` (280 recortes). É o lote de julho.

Por isso, a referência usada aqui (maio) **é o conjunto de treino e validação**, o que segue a regra da spec para modelo treinado. Ao mesmo tempo, o conjunto de **produção** usado nesta análise (`030726_0121`) é o **teste held-out** do modelo. Ou seja, o "monitoramento de produção" reutiliza dados de avaliação, e não dados novos de campo. Qualquer conclusão do tipo "o modelo está estável em produção" é uma comparação treino × teste, não uma observação de produção real.

Nota de vazamento: a partição por lote no `lab-02` tem interseção zero entre treino, validação e teste. Mesmo assim, o lote de teste foi usado como "produção" nesta análise, e isso precisa ser declarado ao avaliar a spec.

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
python scripts/benchmark_endpoint.py --n 100 --port 3000 --warm 5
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

1. Investigar a latência alta (P95 de 27,6 s) e os 2 erros de medição antes de usar o benchmark como SLA.
2. Verificar se a variação do KS da confiança entre execuções vem do próprio endpoint (não determinístico) ou de dados.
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
