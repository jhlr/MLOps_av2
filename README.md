# MLOps AV2 — Monitoramento de SLA, Latência e Data/Model Drift

Este repositório reúne os entregáveis da **AV2 (Parte 2) de MLOps** aplicados ao serviço de leitura automática de medidores de energia elétrica (**Leiturista**), servido via **BentoML** pelo endpoint `/predict`.

---

## 📁 Estrutura do Repositório

```text
MLOps_av2/
├── app/
│   └── mlops_app.py              # Dashboard interativo em Streamlit (Entregável Extra)
├── scripts/
│   ├── benchmark_endpoint.py     # Script CLI: 150 requisições, percentis, Boxplot e Violin Plot
│   └── drift_monitoring.py       # Script CLI: KS (variáveis contínuas) e PSI (variável categórica)
├── src/leiturista/
│   └── service.py                # Definição do serviço BentoML e endpoint /predict
├── reports/                      # Resultados reais gerados (JSON, PNG e HTML interativo)
│   ├── benchmark_latencia.json
│   ├── benchmark_latencia.png
│   ├── benchmark_latencia.html
│   ├── drift_resultados.json
│   ├── drift_entrada_brilho.png
│   ├── drift_saida_confianca.png
│   ├── drift_saida_funcao.png
│   └── drift_completo.html
├── requirements.txt
└── README.md
```

---

## 📋 Relatório Técnico — O que foi feito e Resultados

### 1. Endpoint Avaliado e Benchmark de Latência (SLA)
O serviço avaliado é o endpoint HTTP `POST /predict` definido em `src/leiturista/service.py` (BentoML), que recebe uma foto de medidor de energia elétrica e retorna:
- `numero_medidor`: identificação da carcaça/placa;
- `consumo`: leitura numérica do visor;
- `confianca`: confiança probabilística da extração (`0.0` a `1.0`);
- `funcao`: classificação operacional (`leitura_normal`, `leitura_incerta`, `sem_leitura_detectada`).

Foram disparadas **150 requisições válidas** (após 5 requisições de *warm-up* descartadas para isolar o *cold-start* dos modelos ONNX/TrOCR), obtendo **0 erros**:

| Estatística Não-Paramétrica | Valor Medido | Interpretação DevOps / SRE |
|---|---|---|
| **Mínimo** | `645.7 ms` | Melhor caso (fotos limpas e recortes rápidos) |
| **P25** | `1.024,2 ms` | 25% das requisições respondem em ~1s |
| **Mediana (P50)** | `1.603,8 ms` | Latência típica observada em campo |
| **Média** | `2.418,5 ms` | Puxada para cima pela cauda longa |
| **P75** | `3.099,5 ms` | Terceiro quartil (IQR = `2.075,3 ms`) |
| **P90** | `4.836,1 ms` | Limiar de alerta preventivo de SLA |
| **P95 (Base SLA)** | `7.066,8 ms` | 95% das requisições respondem abaixo de 7.07s |
| **P99** | `9.502,4 ms` | Pior 1% (imagens com reflexo severo / múltiplas caixas) |
| **Máximo** | `9.735,0 ms` | Pico máximo registrado |

#### Análise dos Resultados de Latência
A distribuição apresenta **assimetria positiva acentuada (cauda longa à direita)**, visível no Boxplot e no Gráfico de Violino (`reports/benchmark_latencia.png`). Isso ocorre porque o pipeline executa etapas sequenciais (detector PP-OCR DBNet em DirectML + reconhecimento TrOCR/CRNN em CPU no ambiente local), fazendo com que fotos complexas ou com múltiplos textos levem significativamente mais tempo. Por esse motivo, a média (`2.42s`) mascara a experiência real dos piores casos, justificando o uso do **P95 (`7.07s`)** como referência de contrato (SLA). Para atender a um SLA mais restrito (como `< 400ms`), seria necessária quantização ONNX INT8, *batching* e execução integral do TrOCR em GPU.

---

### 2. Conjuntos de Dados: Referência vs. Produção
Foram submetidas **100 imagens válidas** de cada conjunto ao endpoint `/predict`:
- **Conjunto de Referência (100 amostras):** Fotos de campo da campanha de **Maio/2026** (`PSP_EXTRATLEITIMPL_210526` e `220526`), tiradas no início da quadra chuvosa em Pernambuco, com iluminação difusa e mais uniforme.
- **Conjunto de Produção (100 amostras):** Fotos da campanha de **Julho/2026** (`PSP_EXTRATLEITIMPL_030726`), representando o ambiente real mais recente com variação climática (sol forte, reflexos especulares nos visores de policarbonato e sombras contrastadas).

---

### 3. Monitoramento de Drift — Kolmogorov-Smirnov (KS) e PSI

#### Variáveis Selecionadas
- **Entrada (Contínuas $\rightarrow$ Teste KS):**
  1. **Brilho Médio dos Pixels** (`0` a `255`): média aritmética da luminância em escala de cinza.
  2. **Textura / Contraste (Desvio Padrão dos Pixels)**: dispersão dos tons de cinza na imagem.
- **Saída:**
  1. **Confiança OCR** (`0.0` a `1.0`, Contínua $\rightarrow$ **Teste KS**): score de certeza da extração numérica.
  2. **Função Predita** (`leitura_normal`, `leitura_incerta`, `sem_leitura_detectada`, Categórica $\rightarrow$ **PSI**).

#### Resultados Obtidos

| Variável | Tipo | Métrica | Valor | Diagnóstico |
|---|---|---|---|---|
| **Brilho Médio (Entrada)** | Contínua | KS | `0.120` ($p = 0.4695$) | ⚠️ **Drift significativo** ($> 0.10$) |
| **Desvio Padrão / Contraste (Entrada)** | Contínua | KS | `0.110` ($p = 0.5830$) | ⚠️ **Drift significativo** ($> 0.10$) |
| **Confiança OCR (Saída)** | Contínua | KS | `0.030` ($p = 1.0000$) | ✅ **Sem drift** |
| **Função Predita (Saída)** | Categórica | PSI | `0.0020` | ✅ **População estável** ($< 0.10$) |

**Decomposição do PSI por Categoria (`funcao`):**
- `leitura_normal`: Referência `45.0%` $\rightarrow$ Produção `47.0%` ($\Delta\text{PSI} = +0.0009$)
- `leitura_incerta`: Referência `38.0%` $\rightarrow$ Produção `36.0%` ($\Delta\text{PSI} = +0.0011$)
- `sem_leitura_detectada`: Referência `17.0%` $\rightarrow$ Produção `17.0%` ($\Delta\text{PSI} = 0.0000$)

#### Interpretação Consolidada
Houve **Data Drift detectável na entrada** ($KS = 0.12$ no brilho e $0.11$ no contraste), explicado pela mudança climática entre Maio (dias nublados/chuvosos) e Julho (sol forte gerando reflexos nos visores). Contudo, **não houve Model Drift na saída**: tanto a confiança ($KS = 0.03$) quanto as decisões operacionais ($PSI = 0.002$) permaneceram estáveis, comprovando que os filtros e o pré-processamento do pipeline absorvem a variação óptica sem necessidade de retreinamento imediato.

---

## 🛠️ Manual Detalhado de Uso

### Pré-requisitos
Instale as dependências em um ambiente virtual Python:
```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# Linux/macOS:
source .venv/bin/activate

pip install -r requirements.txt
```

### 1. Subir o Servidor BentoML (Opcional para rodar novas cargas)
> **Nota:** Os resultados já executados estão salvos em `reports/` e podem ser visualizados diretamente no dashboard Streamlit sem precisar do servidor ativo. Para executar novos benchmarks/drifts ao vivo, inicie o servidor BentoML:
```bash
bentoml serve src.leiturista.service:LeituristaService --port 3000
```

### 2. Executar o Dashboard Interativo em Streamlit (Entregável Extra)
O dashboard consolida o **Relatório Executivo**, os gráficos interativos de **Latência (Boxplot canônico, Violino e CDF)**, os **Histogramas e Barras de Drift (KS e PSI)** e uma aba para **Disparo de Carga ao Vivo**:
```bash
streamlit run app/mlops_app.py --server.port 8503
```
Acesse no navegador: `http://localhost:8503`

### 3. Executar os Scripts via Linha de Comando (CLI)

#### Benchmark de Latência (`scripts/benchmark_endpoint.py`)
Envia `N` requisições ao endpoint `/predict` (após `--warm` requisições de aquecimento) e gera JSON, PNG e HTML interativo em `reports/`:
```bash
python scripts/benchmark_endpoint.py --n 150 --port 3000 --warm 5
```
Parâmetros disponíveis:
- `--n`: quantidade de requisições medidas (padrão: `150`, mínimo recomendado: `100`);
- `--warm`: requisições iniciais descartadas para aquecimento (padrão: `5`);
- `--host` / `--port`: endereço do servidor BentoML (padrão: `127.0.0.1:3000`).

#### Monitoramento de Drift (`scripts/drift_monitoring.py`)
Coleta `N` imagens de referência e `N` de produção, envia ao endpoint `/predict`, calcula KS e PSI e salva gráficos e métricas em `reports/`:
```bash
python scripts/drift_monitoring.py --n 100 --port 3000
```
Parâmetros disponíveis:
- `--n`: quantidade de amostras por conjunto (padrão: `100`);
- `--host` / `--port`: endereço do servidor BentoML (padrão: `127.0.0.1:3000`).
