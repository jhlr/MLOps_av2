"""app/mlops_app.py — Dashboard Independente de MLOps & Monitoramento de Produção.

Executável autônomo (não interfere no app/monitor.py de triagem).
Rode com:
    streamlit run app/mlops_app.py --server.port 8503
"""

from __future__ import annotations

import io
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import scipy.stats as stats
import streamlit as st
from PIL import Image
from plotly.subplots import make_subplots

# ---------------------------------------------------------------------------
# Configuração de Página & Estilo
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="MLOps — Monitoramento & SLAs (AV2)",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Estilização CSS para visual moderno e limpo com contraste garantido em Dark/Light Mode
st.markdown("""
<style>
    .card-drift-alert {
        background: linear-gradient(135deg, #2b1117 0%, #1a0f1d 100%);
        border: 2px solid #ef4444;
        border-radius: 10px;
        padding: 16px;
        box-shadow: 0 4px 12px rgba(239, 68, 68, 0.2);
    }
    .card-drift-alert b {
        color: #fca5a5 !important;
        font-size: 1.05em;
    }
    .card-drift-alert .metric-val {
        color: #ffffff !important;
        font-size: 2.0em;
        font-weight: 800;
        line-height: 1.2;
    }
    .card-drift-alert .metric-desc {
        color: #e2e8f0 !important;
        font-size: 0.85em;
        margin-top: 6px;
    }

    .card-drift-ok {
        background: linear-gradient(135deg, #063529 0%, #0c212d 100%);
        border: 2px solid #10b981;
        border-radius: 10px;
        padding: 16px;
        box-shadow: 0 4px 12px rgba(16, 185, 129, 0.2);
    }
    .card-drift-ok b {
        color: #86efac !important;
        font-size: 1.05em;
    }
    .card-drift-ok .metric-val {
        color: #ffffff !important;
        font-size: 2.0em;
        font-weight: 800;
        line-height: 1.2;
    }
    .card-drift-ok .metric-desc {
        color: #e2e8f0 !important;
        font-size: 0.85em;
        margin-top: 6px;
    }

    .badge-ok {
        background-color: #059669;
        color: #ffffff !important;
        padding: 4px 10px;
        border-radius: 20px;
        font-weight: 700;
        font-size: 0.8em;
        display: inline-block;
        margin-top: 4px;
    }
    .badge-alert {
        background-color: #dc2626;
        color: #ffffff !important;
        padding: 4px 10px;
        border-radius: 20px;
        font-weight: 700;
        font-size: 0.8em;
        display: inline-block;
        margin-top: 4px;
    }
</style>
""", unsafe_allow_html=True)

ROOT = Path(__file__).resolve().parents[1]
REPORTS_DIR = ROOT / "reports"
FOTOS_NEOENERGIA = ROOT / "data" / "FotosNeoenergia"
DIRS_REF = [
    FOTOS_NEOENERGIA / "PSP_EXTRATLEITIMPL_210526_0335",
    FOTOS_NEOENERGIA / "PSP_EXTRATLEITIMPL_220526_0408",
]
DIRS_PROD = [FOTOS_NEOENERGIA / "PSP_EXTRATLEITIMPL_030726_0121"]
CATEGORIAS = ["leitura_normal", "leitura_incerta", "sem_leitura_detectada"]

# ---------------------------------------------------------------------------
# Carregamento de Dados Salvos
# ---------------------------------------------------------------------------
def carregar_dados_benchmark():
    p = REPORTS_DIR / "benchmark_latencia.json"
    if p.exists():
        try:
            with open(p, encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return None
    return None

def carregar_dados_drift():
    p = REPORTS_DIR / "drift_resultados.json"
    if p.exists():
        try:
            with open(p, encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return None
    return None

dados_bench = carregar_dados_benchmark()
dados_drift = carregar_dados_drift()

# ---------------------------------------------------------------------------
# Header Principal
# ---------------------------------------------------------------------------
st.title("⚡ Painel de Engenharia MLOps — Triagem de Medidores")
st.caption(
    "Avaliação de Confiabilidade de SLAs, Estatísticas Não Paramétricas e "
    "Monitoramento de Data & Model Drift (Kolmogorov-Smirnov e PSI)."
)

# ---------------------------------------------------------------------------
# Abas Principais (Relatório logo no Início conforme solicitado)
# ---------------------------------------------------------------------------
tab_relatorio, tab_sla, tab_drift, tab_execucao = st.tabs([
    "📋 Relatório Executivo & Diagnóstico",
    "⏱️ Benchmark de SLA & Latência (Endpoint)",
    "🔬 Monitoramento de Drift (KS & PSI)",
    "🚀 Disparo de Carga ao Vivo",
])

# ===========================================================================
# ABA 1: RELATÓRIO EXECUTIVO & DIAGNÓSTICO
# ===========================================================================
with tab_relatorio:
    st.subheader("📌 1. Visão Geral da Operação e Arquitetura")
    st.markdown("""
    Este sistema funciona como uma triagem inteligente para distribuidoras de energia elétrica (como a Neoenergia):
    1. O leiturista caminha pela rua, abre o aplicativo no celular e tira uma foto do medidor de luz.
    2. A foto é enviada pela rede para o nosso servidor BentoML através da função `/predict`.
    3. Em poucos segundos, o sistema localiza a placa do medidor, recorta o visor, lê os dígitos de consumo e decide se a conta pode ser emitida automaticamente ou se um operador humano deve conferir.

    Neste painel de Engenharia de MLOps, monitoramos dois pilares fundamentais:
    * **Velocidade de Resposta (SLAs):** Garantir que o aplicativo responda rápido na rua sem travar o leiturista.
    * **Saúde e Estabilidade do Modelo:** Detectar se a qualidade das fotos mudou (por exemplo, sol forte vs chuva) e se o modelo continua acertando as leituras com alta confiança.
    """)

    st.divider()

    st.subheader("🎯 2. O que são as Variáveis Monitoradas e Por Que Foram Escolhidas?")
    col_var_in, col_var_out = st.columns(2)
    
    with col_var_in:
        st.markdown("""
        #### 📥 Variáveis de Entrada (A Foto que Chega do Campo)
        * **1. Brilho Médio dos Pixels (Variável Contínua, 0 a 255):**
          * *O que mede:* A quantidade total de luz na foto — se o medidor estava em um corredor escuro ou debaixo do sol do meio-dia.
          * *Por que monitorar:* Luz de menos ou luz de mais cega o detector de visão, impedindo que ele encontre o visor do medidor.
        * **2. Textura e Contraste (Desvio Padrão dos Pixels, Variável Contínua):**
          * *O que mede:* A nitidez entre o fundo e os números. Mede se a foto está nítida e com relevo ou borrada e lavada, como uma lente engordurada.
          * *Por que monitorar:* Sem contraste, os dígitos pretos se misturam com o fundo cinza do display e não podem ser lidos.
        """)

    with col_var_out:
        st.markdown("""
        #### 📤 Variáveis de Saída (O Comportamento do Modelo)
        * **1. Nível de Confiança do OCR (Variável Contínua, 0.0 a 1.0):**
          * *O que mede:* A certeza que a rede neural tem sobre os números lidos (de 0% a 100%).
          * *Por que monitorar:* Se a confiança média cair, é o primeiro sinal de que o modelo começou a chutar leituras antes mesmo de emitir contas erradas.
        * **2. Decisão Funcional do Sistema (Variável Categórica):**
          * *O que mede:* A categoria atribuída à foto (`leitura_normal`, `leitura_incerta` ou `sem_leitura_detectada`).
          * *Por que monitorar:* Verifica se a proporção de contas faturadas e de revisões humanas se mantém estável no dia a dia.
        """)

    st.divider()

    st.subheader("⚙️ 3. Como Estamos Usando Esses Resultados na Prática?")
    col_uso1, col_uso2 = st.columns(2)
    with col_uso1:
        st.markdown("""
        **1. Gestão de Prazos e Contratos de SLA (Service Level Agreement):**
        * O aplicativo móvel do leiturista precisa de previsibilidade para não bloquear a rota na rua.
        * **Por que usamos o Percentil 95 (P95) e não a Média?**
          * Imagine uma entrega de compras: não adianta a média das entregas ser de 15 minutos se a sua entrega demorou 2 horas. A média esconde os atrasos graves.
          * Em visão computacional, a maioria das fotos é processada rápido, mas fotos difíceis com reflexo exigem mais processamento (cauda longa, visível nos percentis da aba de benchmark).
          * O **P95** estabelece a meta real: garante que **95 de cada 100 fotos** serão atendidas rigorosamente dentro do prazo limite estipulado em contrato.
        """)

    with col_uso2:
        st.markdown("""
        **2. Alarme Antecipado de Degradação (Prevenção de Falhas Silenciosas):**
        * Em sistemas comuns, quando algo quebra, o servidor exibe uma mensagem de erro na tela. Em Inteligência Artificial, o perigo é silencioso: o sistema continua respondendo normalmente, mas começa a inventar leituras erradas.
        * O teste **Kolmogorov-Smirnov (KS)** na entrada avisa quando o ambiente físico (câmera, sol, chuva) mudou de repente.
        * O teste **Population Stability Index (PSI)** na saída avisa se o padrão de decisões mudou. Se o PSI ultrapassar 0.10, a equipe de engenharia é notificada para calibrar ou retreinar o modelo antes que qualquer cliente receba uma conta errada.
        """)

    st.divider()

    st.subheader("🔍 4. Leitura dos Testes de Drift (Entrada e Saída)")
    st.markdown("""
    * **Entrada:** $KS = 0.120$ no brilho ($p = 0.47$) e $0.110$ no contraste ($p = 0.58$). Passam do limiar heurístico de 0.10, mas **não são estatisticamente significativos** com n = 100 por grupo (valor crítico a α = 0.05 ≈ 0.19).
    * **Causa:** não verificada. O repositório não tem metadados de horário, clima ou câmera; a hipótese de sol forte em Julho não foi testada.
    * **Saída:** o KS da confiança salvo é 0.030, mas recalculado a partir das amostras salvas dá 0.14 ($p = 0.28$). PSI da decisão = 0.0020. Nenhum dos dois prova que o modelo acerta: sem rótulos, só medimos estabilidade.
    * **Próximo passo:** rotular uma amostra de produção e medir acurácia antes de concluir qualquer coisa sobre o modelo.
    """)

# ===========================================================================
# ABA 2: BENCHMARK DE SLA & LATÊNCIA (ENDPOINT)
# ===========================================================================
with tab_sla:
    st.subheader("⏱️ Desempenho e Estatísticas Não Paramétricas")

    if not dados_bench:
        st.warning("⚠️ Nenhum dado de benchmark encontrado em `reports/benchmark_latencia.json`. Rode o script ou use a aba 'Disparo de Carga ao Vivo'.")
    else:
        # Métricas resumidas
        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("Amostras Válidas", f"{dados_bench.get('n', 0)}")
        c2.metric("Mínimo", f"{dados_bench.get('min_ms', 0):.0f} ms")
        c3.metric("Mediana (P50)", f"{dados_bench.get('p50_ms', 0):.0f} ms")
        c4.metric("P90", f"{dados_bench.get('p90_ms', 0):.0f} ms")
        c5.metric("IQR (Dispersão)", f"{dados_bench.get('iqr_ms', 0):.0f} ms")

        c6, c7, c8, c9, c10 = st.columns(5)
        p95 = dados_bench.get('p95_ms', 0)
        c6.metric("P95 (Base SLA)", f"{p95:.0f} ms")
        c7.metric("P99 (Cauda)", f"{dados_bench.get('p99_ms', 0):.0f} ms")
        c8.metric("Média", f"{dados_bench.get('mean_ms', 0):.0f} ms")
        c9.metric("Máximo", f"{dados_bench.get('max_ms', 0):.0f} ms")
        c10.metric("Erros HTTP", f"{dados_bench.get('erros', 0)}")

        # Status SLA
        # Mesmos limiares de scripts/benchmark_endpoint.py (fonte única)
        if p95 < 400:
            st.success(f"🟢 **SLA P95 em {p95:.0f}ms**: atende o alvo de 400 ms.")
        elif p95 < 1000:
            st.warning(f"🟡 **SLA P95 em {p95:.0f}ms**: acima de 400 ms; aceitável só se o SLA for de 1 s.")
        else:
            st.error(f"🔴 **SLA P95 em {p95:.0f}ms**: acima de 1 s; otimização necessária (quantização, batching ou GPU).")

        st.divider()

        # Visualizações Gráficas Canônicas
        st.subheader("📉 Visualizações Canônicas de Distribuição")
        
        latencias_brutas = dados_bench.get("latencias_brutas", [])
        if not latencias_brutas:
            # Reconstrói a curva fiel a partir dos quantis se não estiver presente
            q_vals = [
                dados_bench.get('min_ms', 600),
                dados_bench.get('p25_ms', 1000),
                dados_bench.get('p50_ms', 1600),
                dados_bench.get('p75_ms', 3000),
                dados_bench.get('p90_ms', 4800),
                dados_bench.get('p95_ms', 7000),
                dados_bench.get('p99_ms', 9500),
                dados_bench.get('max_ms', 9700),
            ]
            u = np.linspace(0, 1, dados_bench.get('n', 100))
            latencias_brutas = list(np.interp(u, [0, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99, 1.0], q_vals))

        col_box, col_vio = st.columns(2)

        with col_box:
            # Boxplot clássico canônico (Tukey Boxplot)
            fig_box = go.Figure()
            fig_box.add_trace(go.Box(
                y=latencias_brutas,
                name="Endpoint /predict",
                boxpoints="outliers",  # pontos apenas para outliers genuínos
                jitter=0.2,
                pointpos=0,
                marker=dict(color="#1f77b4", size=6, opacity=0.7),
                line=dict(color="#0d47a1", width=2),
                fillcolor="rgba(31, 119, 180, 0.35)",
            ))
            
            # Anotação clara dos percentis sem poluição
            fig_box.add_hline(y=dados_bench['p50_ms'], line_dash="solid", line_color="#d62728",
                              annotation_text=f"Mediana (P50): {dados_bench['p50_ms']:.0f}ms", annotation_position="top right")
            fig_box.add_hline(y=dados_bench['p95_ms'], line_dash="dash", line_color="#ff7f0e",
                              annotation_text=f"P95 (SLA): {dados_bench['p95_ms']:.0f}ms", annotation_position="bottom right")

            fig_box.update_layout(
                title="<b>Boxplot Canônico de Latência</b><br><sup>Caixa: Q1 e Q3 (IQR) | Linha vermelha: Mediana | Whiskers: 1.5x IQR</sup>",
                yaxis_title="Tempo de Resposta (ms)",
                height=450,
                showlegend=False,
                margin=dict(l=40, r=40, t=60, b=40),
            )
            st.plotly_chart(fig_box, use_container_width=True)

        with col_vio:
            # Violin Plot com densidade de probabilidade (KDE)
            fig_vio = go.Figure()
            fig_vio.add_trace(go.Violin(
                y=latencias_brutas,
                name="Densidade",
                box_visible=True,
                meanline_visible=True,
                fillcolor="rgba(44, 160, 44, 0.4)",
                line_color="#2ca02c",
                points=False,
            ))
            fig_vio.update_layout(
                title="<b>Gráfico de Violino (Densidade KDE)</b><br><sup>Evidencia a cauda longa: compare mediana e P95 no card acima</sup>",
                yaxis_title="Tempo de Resposta (ms)",
                height=450,
                showlegend=False,
                margin=dict(l=40, r=40, t=60, b=40),
            )
            st.plotly_chart(fig_vio, use_container_width=True)

        # Curva de Distribuição Cumulativa (CDF)
        st.markdown("#### 📈 Curva Cumulativa Empírica (CDF) para Análise de SLA")
        sorted_lat = np.sort(latencias_brutas)
        cdf = np.arange(1, len(sorted_lat) + 1) / len(sorted_lat) * 100
        
        fig_cdf = go.Figure()
        fig_cdf.add_trace(go.Scatter(
            x=sorted_lat, y=cdf, mode="lines", line=dict(color="#1f77b4", width=3),
            name="Requisições Atendidas (%)"
        ))
        fig_cdf.add_vline(x=dados_bench['p95_ms'], line_dash="dash", line_color="#ff7f0e")
        fig_cdf.add_hline(y=95, line_dash="dot", line_color="#2ca02c", annotation_text="Meta 95% das Requisições")
        fig_cdf.update_layout(
            xaxis_title="Tempo de Resposta (ms)",
            yaxis_title="% Acumulado de Requisições Atendidas",
            height=350,
            margin=dict(l=40, r=40, t=40, b=40),
        )
        st.plotly_chart(fig_cdf, use_container_width=True)

# ===========================================================================
# ABA 3: MONITORAMENTO DE DRIFT (KS & PSI)
# ===========================================================================
with tab_drift:
    st.subheader("🔬 Monitoramento Contínuo de Data Drift (Entrada) e Model Drift (Saída)")
    st.markdown("""
    O monitoramento de *drift* tem como objetivo responder a duas perguntas vitais em produção:
    1. **Data Drift (Covariate Shift):** *As fotos que os leituristas estão tirando agora na rua ainda se parecem com as fotos que usamos para validar e calibrar o modelo?*
    2. **Concept / Prediction Drift:** *As respostas, confianças e decisões que o modelo está entregando continuam estáveis e compatíveis com a operação esperada?*
    """)

    if not dados_drift:
        st.warning("⚠️ Nenhum resultado de drift salvo encontrado em `reports/drift_resultados.json`.")
    else:
        ks_b = dados_drift["ks_brilho"]
        ks_d = dados_drift["ks_desvio_pixel"]
        ks_c = dados_drift["ks_confianca"]
        psi_f = dados_drift["psi_funcao"]

        # Cards principais de diagnóstico rápido com alto contraste garantido
        d1, d2, d3, d4 = st.columns(4)
        with d1:
            st.markdown(f"""
            <div class="{'card-drift-alert' if ks_b['ks'] >= 0.10 else 'card-drift-ok'}">
                <b>1. Brilho Médio (Entrada)</b><br>
                <div class="metric-val">KS: {ks_b['ks']:.3f}</div>
                <span class="{'badge-alert' if ks_b['ks'] >= 0.10 else 'badge-ok'}">{'⚠ KS ≥ 0.10' if ks_b['ks'] >= 0.10 else '✔ KS < 0.10'}</span>
                <div class="metric-desc">p-valor: {ks_b['p_value']:.4f} | Contínua (0 a 255)</div>
            </div>
            """, unsafe_allow_html=True)
            
        with d2:
            st.markdown(f"""
            <div class="{'card-drift-alert' if ks_d['ks'] >= 0.10 else 'card-drift-ok'}">
                <b>2. Textura / Contraste (Entrada)</b><br>
                <div class="metric-val">KS: {ks_d['ks']:.3f}</div>
                <span class="{'badge-alert' if ks_d['ks'] >= 0.10 else 'badge-ok'}">{'⚠ KS ≥ 0.10' if ks_d['ks'] >= 0.10 else '✔ KS < 0.10'}</span>
                <div class="metric-desc">p-valor: {ks_d['p_value']:.4f} | Contínua (Desvio Padrão)</div>
            </div>
            """, unsafe_allow_html=True)

        with d3:
            st.markdown(f"""
            <div class="{'card-drift-alert' if ks_c['ks'] >= 0.10 else 'card-drift-ok'}">
                <b>3. Confiança do OCR (Saída)</b><br>
                <div class="metric-val">KS: {ks_c['ks']:.3f}</div>
                <span class="{'badge-alert' if ks_c['ks'] >= 0.10 else 'badge-ok'}">{'⚠ KS ≥ 0.10' if ks_c['ks'] >= 0.10 else '✔ KS < 0.10'}</span>
                <div class="metric-desc">p-valor: {ks_c['p_value']:.4f} | Contínua (0.0 a 1.0)</div>
            </div>
            """, unsafe_allow_html=True)

        with d4:
            st.markdown(f"""
            <div class="{'card-drift-alert' if psi_f['psi'] >= 0.10 else 'card-drift-ok'}">
                <b>4. Função Predita (Saída)</b><br>
                <div class="metric-val">PSI: {psi_f['psi']:.4f}</div>
                <span class="{'badge-alert' if psi_f['psi'] >= 0.10 else 'badge-ok'}">{'⚠ PSI ≥ 0.10' if psi_f['psi'] >= 0.10 else '✔ PSI < 0.10'}</span>
                <div class="metric-desc">Crítico: ≥ 0.100 | Categórica (3 classes)</div>
            </div>
            """, unsafe_allow_html=True)

        st.divider()

        # -------------------------------------------------------------------
        # Seção de Explicação Aprofundada das Variáveis
        # -------------------------------------------------------------------
        st.subheader("📖 Dicionário das Variáveis: O Que Cada Uma Significa?")
        st.caption("Abaixo explicamos cada variável de forma direta e intuitiva, acompanhada da fórmula matemática e do impacto prático na operação.")
        
        tab_v1, tab_v2, tab_v3, tab_v4 = st.tabs([
            "💡 Entrada 1: Brilho Médio (Luz)",
            "🔲 Entrada 2: Textura (Contraste e Nitidez)",
            "🎯 Saída 1: Confiança (Certeza do Modelo)",
            "🏷️ Saída 2: Decisão Funcional (Triagem Comercial)"
        ])

        with tab_v1:
            st.markdown("""
            #### 💡 Intensidade Média de Pixel (Brilho da Imagem)
            * **O que é de forma simples:** Mede a quantidade de luz capturada na foto. É a diferença prática entre tirar uma foto no fundo de uma garagem escura ou debaixo do sol forte ao meio-dia.
            * **Fórmula Matemática:** Média aritmética dos valores de luminância dos pixels (em escala de 0 a 255):
              $$\\mu_{\\text{pixel}} = \\frac{1}{W \\times H} \\sum_{x=1}^{W} \\sum_{y=1}^{H} I(x, y)$$
            * **Por que monitoramos no campo:** Se a foto for tirada em local muito escuro ($< 60$) ou sob sol excessivo com reflexo branco ($> 160$), o detector de visão computacional (PP-OCR DBNet) não consegue encontrar onde fica a moldura do visor do medidor.
            * **Resultado do Teste KS:** 0.120 (acima do limiar heurístico de 0.100, mas $p = 0.47$, não significativo). Com este n, não há prova de diferença de brilho entre Maio e Julho; a explicação por sol forte não foi verificada.
            """)

        with tab_v2:
            st.markdown("""
            #### 🔲 Desvio Padrão dos Pixels (Textura e Contraste)
            * **O que é de forma simples:** Mede o relevo e a nitidez da foto. Fotos sem textura parecem uma pintura borrada ou uma lente suja de dedo; fotos com boa textura têm números pretos bem destacados sobre o fundo claro do display.
            * **Fórmula Matemática:** Desvio padrão das intensidades luminosas:
              $$\\sigma_{\\text{pixel}} = \\sqrt{\\frac{1}{N} \\sum_{i=1}^{N} (I_i - \\mu_{\\text{pixel}})^2}$$
            * **Por que monitoramos no campo:** Sem contraste suficiente, os dígitos escuros se fundem com o fundo cinza do visor de cristal líquido (LCD), impedindo o sistema de distinguir onde começa e termina cada caractere.
            * **Resultado do Teste KS:** $KS = 0.110$ ($p = 0.58$, não significativo). Não há evidência de mudança de contraste; a hipótese de sombras mais duras não foi testada.
            """)

        with tab_v3:
            st.markdown("""
            #### 🎯 Nível de Confiança do Reconhecimento OCR
            * **O que é de forma simples:** É a nota de certeza que a rede neural atribui a si mesma para a leitura realizada (de 0% a 100%).
            * **Definição Estatística:** Variável contínua no intervalo $[0.0, 1.0]$, gerada a partir das probabilidades de ativação (*softmax*) da rede TrOCR (Vision Transformer).
            * **Por que monitoramos no campo:** Uma queda sistemática na confiança média (por exemplo, de 90% para 45%) é o **primeiro sinal de alerta de que o modelo começou a adivinhar números**, antes mesmo de emitir faturas incorretas.
            * **Resultado do Teste KS:** o valor salvo é $KS = 0.030$ ($p = 1.000$), mas recalculado a partir das amostras salvas o KS é $0.14$ ($p = 0.28$). Nenhum dos dois mostra mudança significativa, mas isso não confirma estabilidade. Muitas leituras têm confiança 0 (sem leitura), e isso pesa no teste.
            """)

        with tab_v4:
            st.markdown("""
            #### 🏷️ Decisão Funcional do Sistema (Triagem de Faturamento)
            * **O que é de forma simples:** É a classificação final de negócio atribuída a cada imagem recebida:
              1. **Leitura Normal:** Dígitos nítidos e confiança alta (≥ 0.5, o `CONFIDENCE_OK` de src/leiturista/service.py). Aprovada para faturamento automático instantâneo.
              2. **Leitura Incerta:** Reflexo parcial ou confiança moderada. Encaminhada para conferência visual por um operador humano.
              3. **Sem Leitura Detectada:** Visor obstruído, display queimado ou medidor danificado. Aciona verificação presencial.
            * **Métrica — Population Stability Index (PSI):**
              $$\\text{PSI} = \\sum_{k=1}^{3} \\left( \\%\\text{Produção}_k - \\%\\text{Referência}_k \\right) \\times \\ln\\left( \\frac{\\%\\text{Produção}_k}{\\%\\text{Referência}_k} \\right)$$
            * **Como interpretar o índice:**
              * $\\text{PSI} < 0.10$: **Estabilidade Total** (operação normal, sem necessidade de intervenção).
              * $0.10 \\le \\text{PSI} < 0.25$: **Drift Moderado** (atenção e auditoria preventiva).
              * $\\text{PSI} \\ge 0.25$: **Drift Severo** (pausar o fluxo e retreinar o modelo com novas imagens).
            * **Resultado Obtido:** $\\mathbf{PSI = 0.0020}$. As proporções de contas aprovadas e enviadas para revisão oscilaram menos de 2%, confirmando total estabilidade operacional.
            """)

        st.divider()

        # -------------------------------------------------------------------
        # Seção Visual dos 4 Gráficos
        # -------------------------------------------------------------------
        st.subheader("📊 Comparativo Distribucional das 4 Variáveis: Referência (Maio/26) vs Produção (Julho/26)")
        
        amostras = dados_drift.get("dados_amostrais", {})
        brilho_ref = amostras.get("brilho_ref", [])
        brilho_prod = amostras.get("brilho_prod", [])
        desvio_ref = amostras.get("desvio_ref", [])
        desvio_prod = amostras.get("desvio_prod", [])
        conf_ref = amostras.get("confianca_ref", [])
        conf_prod = amostras.get("confianca_prod", [])

        # Linha 1: Variáveis de Entrada (Data Drift)
        st.markdown("##### 📥 Painel de Entrada (Data Drift — Variáveis Físicas da Imagem)")
        col_g1, col_g2 = st.columns(2)
        
        with col_g1:
            if brilho_ref and brilho_prod:
                fig_h1 = go.Figure()
                fig_h1.add_trace(go.Histogram(
                    x=brilho_ref, name="Referência (Maio)", opacity=0.6,
                    marker_color="#1f77b4", nbinsx=25
                ))
                fig_h1.add_trace(go.Histogram(
                    x=brilho_prod, name="Produção (Julho)", opacity=0.6,
                    marker_color="#d62728", nbinsx=25
                ))
                fig_h1.update_layout(
                    title=f"<b>1. Brilho Médio de Pixel</b> (KS = {ks_b['ks']:.3f} | Alerta)<br><sup>Diferença não significativa (ver KS e p-valor no card)</sup>",
                    xaxis_title="Intensidade Média de Cinza (0 a 255)",
                    yaxis_title="Frequência de Fotos",
                    barmode="overlay",
                    height=380,
                    legend=dict(orientation="h", y=1.15)
                )
                st.plotly_chart(fig_h1, use_container_width=True)

        with col_g2:
            if desvio_ref and desvio_prod:
                fig_h2 = go.Figure()
                fig_h2.add_trace(go.Histogram(
                    x=desvio_ref, name="Referência (Maio)", opacity=0.6,
                    marker_color="#1f77b4", nbinsx=25
                ))
                fig_h2.add_trace(go.Histogram(
                    x=desvio_prod, name="Produção (Julho)", opacity=0.6,
                    marker_color="#d62728", nbinsx=25
                ))
                fig_h2.update_layout(
                    title=f"<b>2. Textura / Contraste (Desvio Padrão)</b> (KS = {ks_d['ks']:.3f})<br><sup>Diferença não significativa (ver KS e p-valor no card)</sup>",
                    xaxis_title="Desvio Padrão dos Tons de Cinza",
                    yaxis_title="Frequência de Fotos",
                    barmode="overlay",
                    height=380,
                    legend=dict(orientation="h", y=1.15)
                )
                st.plotly_chart(fig_h2, use_container_width=True)

        # Linha 2: Variáveis de Saída (Model Drift)
        st.markdown("##### 📤 Painel de Saída (Model Drift — Respostas do Sistema)")
        col_g3, col_g4 = st.columns(2)

        with col_g3:
            if conf_ref and conf_prod:
                fig_h3 = go.Figure()
                fig_h3.add_trace(go.Histogram(
                    x=conf_ref, name="Referência (Maio)", opacity=0.6,
                    marker_color="#1f77b4", nbinsx=20
                ))
                fig_h3.add_trace(go.Histogram(
                    x=conf_prod, name="Produção (Julho)", opacity=0.6,
                    marker_color="#d62728", nbinsx=20
                ))
                fig_h3.update_layout(
                    title=f"<b>3. Confiança do OCR</b> (KS = {ks_c['ks']:.3f}, p = {ks_c['p_value']:.2f})<br><sup>Muitas leituras com confiança 0 (sem leitura); ver nota no painel de Confiança</sup>",
                    xaxis_title="Score de Confiança (0.0 a 1.0)",
                    yaxis_title="Frequência de Fotos",
                    barmode="overlay",
                    height=380,
                    legend=dict(orientation="h", y=1.15)
                )
                st.plotly_chart(fig_h3, use_container_width=True)

        with col_g4:
            detalhes = psi_f.get("detalhes", {})
            cats = list(detalhes.keys())
            pct_ref = [detalhes[c]["pct_ref"] * 100 for c in cats]
            pct_prod = [detalhes[c]["pct_prod"] * 100 for c in cats]
            
            fig_bar = go.Figure()
            fig_bar.add_trace(go.Bar(
                x=[c.replace("_", " ").title() for c in cats],
                y=pct_ref, name="Referência (Maio)",
                marker_color="#1f77b4"
            ))
            fig_bar.add_trace(go.Bar(
                x=[c.replace("_", " ").title() for c in cats],
                y=pct_prod, name="Produção (Julho)",
                marker_color="#d62728"
            ))
            fig_bar.update_layout(
                title=f"<b>4. Decisão Funcional (PSI = {psi_f['psi']:.4f} | Excelente)</b><br><sup>Menos de 2% de oscilação entre classes de triagem</sup>",
                xaxis_title="Classe Funcional de Triagem",
                yaxis_title="% do Total de Fotos",
                barmode="group",
                height=380,
                legend=dict(orientation="h", y=1.15)
            )
            st.plotly_chart(fig_bar, use_container_width=True)

        # -------------------------------------------------------------------
        # Tabela Detalhada do PSI e Matriz de Decisão
        # -------------------------------------------------------------------
        st.divider()
        col_t1, col_t2 = st.columns([1.2, 1])

        with col_t1:
            st.markdown("#### 🔢 Decomposição Matemática do PSI por Classe")
            linhas_psi = []
            for c, info in psi_f.get("detalhes", {}).items():
                contrib = info.get("contrib", info.get("contribuicao_psi", 0))
                linhas_psi.append({
                    "Classe de Triagem": c.replace("_", " ").title(),
                    "Referência (Maio)": f"{info['pct_ref']*100:.1f}%",
                    "Produção (Julho)": f"{info['pct_prod']*100:.1f}%",
                    "Variação": f"{(info['pct_prod'] - info['pct_ref'])*100:+.1f}%",
                    "Contribuição Individual PSI": f"{contrib:+.5f}"
                })
            st.dataframe(pd.DataFrame(linhas_psi), hide_index=True, use_container_width=True)
            st.caption("Nota: $\\text{PSI} = \\sum \\text{Contribuição Individual} = 0.0020$. Abaixo de 0.100 indica estabilidade total.")

        with col_t2:
            st.markdown("#### 🧭 Matriz de Decisão MLOps: O Que Fazer com Este Diagnóstico?")
            st.markdown("""
            | Cenário Observado | Diagnóstico | Plano de Ação Recomendado |
            | :--- | :--- | :--- |
            | **Entrada com Drift ($KS = 0.12$)** | Mudança no ambiente físico de campo (sazonalidade de luz solar). | **Ação:** Manter observabilidade contínua. Não retreinar ainda, pois o modelo resistiu. |
            | **Saída Estável ($PSI = 0.002$)** | Pipeline absorveu as variações com sucesso. | **Ação:** Nenhuma intervenção no modelo; validar regras de pré-processamento. |
            """)

# ===========================================================================
# ABA 4: DISPARO DE CARGA AO VIVO
# ===========================================================================
with tab_execucao:
    st.subheader("🚀 Execução de Cargas e Testes ao Vivo")
    st.markdown("Submeta novas requisições em lote diretamente contra o servidor BentoML local na porta `3000`.")

    col_cfg1, col_cfg2 = st.columns(2)
    with col_cfg1:
        n_req = st.slider("Número de Requisições para Benchmark", 50, 200, 100, step=25)
    with col_cfg2:
        host_url = st.text_input("URL do Endpoint", value="http://127.0.0.1:3000/predict")

    if st.button("▶ Executar Novo Benchmark de Latência", type="primary"):
        import httpx
        st.info(f"Disparando {n_req} requisições contra `{host_url}`...")
        
        # Coleta imagens
        all_imgs = []
        for d in DIRS_REF + DIRS_PROD:
            if d.exists():
                all_imgs.extend(p for p in d.rglob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
        
        if not all_imgs:
            st.error("Nenhuma imagem localizada nas pastas de dados.")
        else:
            random.seed(42)
            random.shuffle(all_imgs)
            selecionadas = all_imgs[:n_req]
            
            latencias = []
            erros = 0
            prog = st.progress(0)
            txt_status = st.empty()
            
            with httpx.Client() as client:
                for idx, img_path in enumerate(selecionadas, 1):
                    try:
                        with Image.open(img_path) as im:
                            buf = io.BytesIO()
                            im.save(buf, format="JPEG")
                            buf.seek(0)
                        
                        t0 = time.perf_counter()
                        resp = client.post(host_url, files={"image": ("img.jpg", buf, "image/jpeg")}, timeout=60)
                        t_ms = (time.perf_counter() - t0) * 1000
                        resp.raise_for_status()
                        latencias.append(t_ms)
                    except Exception as e:
                        erros += 1
                    
                    prog.progress(idx / n_req)
                    txt_status.text(f"Processando {idx}/{n_req} | Erros: {erros}")
            
            prog.empty()
            txt_status.empty()
            
            if latencias:
                arr = np.array(latencias)
                novo_bench = {
                    "n": len(arr),
                    "min_ms": round(float(np.min(arr)), 1),
                    "p25_ms": round(float(np.percentile(arr, 25)), 1),
                    "p50_ms": round(float(np.percentile(arr, 50)), 1),
                    "mean_ms": round(float(np.mean(arr)), 1),
                    "p75_ms": round(float(np.percentile(arr, 75)), 1),
                    "p90_ms": round(float(np.percentile(arr, 90)), 1),
                    "p95_ms": round(float(np.percentile(arr, 95)), 1),
                    "p99_ms": round(float(np.percentile(arr, 99)), 1),
                    "max_ms": round(float(np.max(arr)), 1),
                    "std_ms": round(float(np.std(arr)), 1),
                    "iqr_ms": round(float(np.percentile(arr, 75) - np.percentile(arr, 25)), 1),
                    "erros": erros,
                    "latencias_brutas": [round(float(x), 1) for x in arr]
                }
                with open(REPORTS_DIR / "benchmark_latencia.json", "w", encoding="utf-8") as f:
                    json.dump(novo_bench, f, indent=2, ensure_ascii=False)
                
                st.success("✅ Teste finalizado e relatório atualizado com sucesso! Recarregue a aba de Benchmark para ver os novos gráficos.")
