"""Teoria das Filas: laboratório interativo (versão Streamlit)."""
import heapq
import math

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(page_title="Teoria das Filas", layout="wide")

MODELS = {"M/M/1": "mm1", "M/M/c": "mmc", "M/M/1/K": "mm1k", "M/G/1": "mg1"}
BLUE, RED, GREEN = "#4c72b0", "#c44e52", "#55a868"


# ----------------------------------------------------------------- teoria
def mmc_pmf(a, servers, n_max):
    """Distribuição estacionária de uma fila M/M/c, truncada em n_max."""
    rho = a / servers
    head = [a**n / math.factorial(n) for n in range(servers)]
    tail = a**servers / (math.factorial(servers) * (1 - rho))
    p0 = 1 / (sum(head) + tail)
    n = np.arange(n_max + 1)
    pn = np.where(
        n < servers,
        p0 * a**n / np.array([math.factorial(min(i, servers)) for i in n]),
        p0 * a**n / (math.factorial(servers) * servers ** (n - servers).clip(0)),
    )
    return pn, tail * p0


def theory(model, lam, mu, servers=1, capacity=None, cv=1.0, n_max=30):
    """Medidas em regime estacionário (tempos em horas). None se o sistema é instável."""
    if model == "mm1k":
        ratio = lam / mu
        pn = ratio ** np.arange(capacity + 1)
        pn = pn / pn.sum()
        lam_ef = lam * (1 - pn[-1])
        big_l = float(np.arange(capacity + 1) @ pn)
        lq = big_l - (1 - pn[0])
        p_wait = (1 - pn[0] - pn[-1]) / (1 - pn[-1]) if capacity > 1 else 0.0
        return {"rho": lam_ef / mu, "L": big_l, "Lq": lq, "W": big_l / lam_ef,
                "Wq": lq / lam_ef, "p_wait": p_wait, "p_block": pn[-1], "pn": pn}

    servers = servers if model == "mmc" else 1
    rho = lam / (servers * mu)
    if rho >= 1:
        return None

    if model == "mg1":
        wq = rho / (1 - rho) * (1 + cv**2) / 2 / mu
        pn, p_wait = None, rho
    else:
        pn, p_wait = mmc_pmf(lam / mu, servers, n_max)
        wq = p_wait * rho / (1 - rho) / lam

    w = wq + 1 / mu
    return {"rho": rho, "L": lam * w, "Lq": lam * wq, "W": w, "Wq": wq,
            "p_wait": p_wait, "p_block": 0.0, "pn": pn}


# ------------------------------------------------------------- simulação
def sample_services(model, mu, cv, size, rng):
    if model != "mg1":
        return rng.exponential(1 / mu, size)
    if cv == 0:
        return np.full(size, 1 / mu)
    return rng.gamma(1 / cv**2, cv**2 / mu, size)  # média 1/mu, coef. de variação cv


def simulate(model, lam, mu, servers, capacity, cv, n_customers, seed):
    """Fila FIFO com chegadas de Poisson. Devolve esperas e a trajetória N(t)."""
    rng = np.random.default_rng(seed)
    arrivals = np.cumsum(rng.exponential(1 / lam, n_customers))
    services = sample_services(model, mu, cv, n_customers, rng)
    servers = servers if model == "mmc" else 1
    capacity = capacity if model == "mm1k" else None

    free_at = [0.0] * servers
    in_system = []  # instantes de saída dos clientes presentes no sistema
    waits = np.full(n_customers, np.nan)
    departures = np.full(n_customers, np.nan)
    for i, (t, s) in enumerate(zip(arrivals.tolist(), services.tolist())):
        while in_system and in_system[0] <= t:
            heapq.heappop(in_system)
        if capacity is not None and len(in_system) >= capacity:
            continue  # bloqueado: o cliente vai embora
        start = max(t, heapq.heappop(free_at))
        heapq.heappush(free_at, start + s)
        heapq.heappush(in_system, start + s)
        waits[i], departures[i] = start - t, start + s

    accepted = ~np.isnan(waits)
    times = np.concatenate([arrivals[accepted], departures[accepted]])
    steps = np.concatenate([np.ones(accepted.sum()), -np.ones(accepted.sum())])
    order = np.argsort(times, kind="stable")
    times, n_system = times[order], np.cumsum(steps[order]).astype(int)

    # descarta os primeiros 10% dos clientes (aquecimento); para na última chegada
    t0, t1 = arrivals[n_customers // 10], arrivals[-1]
    clipped = np.clip(np.concatenate([[0.0], times]), t0, t1)
    pmf = np.bincount(np.concatenate([[0], n_system]), weights=np.append(np.diff(clipped), 0.0))
    pmf = pmf / (t1 - t0)
    states = np.arange(pmf.size)

    after = arrivals >= t0
    kept = after & accepted
    return {
        "times": times, "n_system": n_system, "pmf": pmf,
        "rho": float(np.minimum(states, servers) @ pmf) / servers,
        "L": float(states @ pmf),
        "Lq": float(np.maximum(states - servers, 0) @ pmf),
        "W": float(np.mean(waits[kept] + services[kept])),
        "Wq": float(np.mean(waits[kept])),
        "p_wait": float(np.mean(waits[kept] > 1e-12)),
        "p_block": float(1 - accepted[after].mean()),
    }


def fmt(value, scale=1.0, digits=2, suffix=""):
    if value is None or not np.isfinite(value):
        return "não se aplica"
    return f"{value * scale:,.{digits}f}{suffix}".replace(",", "X").replace(".", ",").replace("X", ".")


LAYOUT = dict(template="plotly_white", margin=dict(l=50, r=20, t=30, b=50), height=380,
              legend=dict(orientation="h", y=1.12, x=0), hovermode="x unified")


def plot_trajectory(s, t, lam):
    # sistema estável: primeiras ~400 chegadas; instável: tudo, para ver a fila crescer
    horizon = s["times"][-1] if t is None else 400 / lam
    shown = s["times"] <= horizon
    x, y = s["times"][shown], s["n_system"][shown]
    if x.size > 6000:  # amostra para manter o gráfico leve
        idx = np.linspace(0, x.size - 1, 6000).astype(int)
        x, y = x[idx], y[idx]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=x, y=y, mode="lines", line=dict(shape="hv", width=1.2, color=BLUE),
                             name="N(t) simulado", hovertemplate="t = %{x:.2f} h<br>N = %{y}<extra></extra>"))
    if t is not None:
        fig.add_hline(y=t["L"], line=dict(color="black", dash="dash"),
                      annotation_text=f"L teórico = {fmt(t['L'])}", annotation_position="top left")
    fig.update_layout(**LAYOUT, xaxis_title="tempo (h)", yaxis_title="N(t)")
    return fig


def plot_distribution(s, t, model, capacity):
    n_max = 25 if model != "mm1k" else capacity
    n = np.arange(n_max + 1)
    sim_pmf = np.zeros(n_max + 1)
    m = min(s["pmf"].size, n_max + 1)
    sim_pmf[:m] = s["pmf"][:m]
    fig = go.Figure()
    fig.add_trace(go.Bar(x=n, y=sim_pmf, name="simulação", marker_color="#c5d3e8",
                         hovertemplate="n = %{x}<br>P = %{y:.4f}<extra>simulação</extra>"))
    if t is not None and t["pn"] is not None:
        fig.add_trace(go.Scatter(x=n, y=t["pn"][: n_max + 1], mode="lines+markers", name="teoria",
                                 line=dict(color="black"), marker=dict(size=6),
                                 hovertemplate="n = %{x}<br>P = %{y:.4f}<extra>teoria</extra>"))
    fig.update_layout(**LAYOUT, xaxis_title="n", yaxis_title="probabilidade")
    return fig


def plot_curve(model, lam, mu, servers, capacity, cv, t):
    servers = servers if model == "mmc" else 1
    upper = 2 * mu if model == "mm1k" else 0.985 * servers * mu
    lams = np.linspace(0.02 * upper, upper, 200)
    wq = [theory(model, x, mu, servers, capacity, cv)["Wq"] * 60 for x in lams]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=lams, y=wq, mode="lines", name="Wq teórico", line=dict(color=BLUE),
                             hovertemplate="λ = %{x:.1f}/h<br>Wq = %{y:.2f} min<extra></extra>"))
    if t is not None:
        fig.add_trace(go.Scatter(x=[lam], y=[t["Wq"] * 60], mode="markers", name="cenário atual",
                                 marker=dict(color=RED, size=12),
                                 hovertemplate="λ = %{x:.1f}/h<br>Wq = %{y:.2f} min<extra></extra>"))
    if model != "mm1k":
        fig.add_vline(x=servers * mu, line=dict(color="grey", dash="dot"),
                      annotation_text="λ = cμ", annotation_position="top left")
    fig.update_layout(**LAYOUT, xaxis_title="λ (clientes/h)", yaxis_title="Wq (min)")
    return fig


def comparison_table(t, s):
    rows = [("Utilização ρ", "rho", 100, "%"), ("L (clientes)", "L", 1, ""),
            ("Lq (clientes)", "Lq", 1, ""), ("W (min)", "W", 60, ""),
            ("Wq (min)", "Wq", 60, ""), ("P(esperar)", "p_wait", 100, "%"),
            ("P(bloqueio)", "p_block", 100, "%")]
    return pd.DataFrame({
        "Medida": [r[0] for r in rows],
        "Teoria": [fmt(t[k] if t else None, sc, 2, sf) for _, k, sc, sf in rows],
        "Simulação": [fmt(s[k], sc, 2, sf) for _, k, sc, sf in rows],
    })


def plot_compare(cv):
    rho = np.linspace(0.05, 0.95, 200)
    fig = go.Figure()
    for servers, dash in [(1, "solid"), (2, "dash"), (4, "dot")]:
        values = [theory("mmc", r * servers, 1.0, servers)["Wq"] for r in rho]
        fig.add_trace(go.Scatter(x=rho, y=values, mode="lines", name=f"M/M/{servers}",
                                 line=dict(color=BLUE, dash=dash)))
    fig.add_trace(go.Scatter(x=rho, y=[theory("mg1", r, 1.0, cv=cv)["Wq"] for r in rho], mode="lines",
                             name=f"M/G/1 com CV = {fmt(cv, digits=1)}", line=dict(color=RED)))
    fig.add_trace(go.Scatter(x=rho, y=[theory("mg1", r, 1.0, cv=0)["Wq"] for r in rho], mode="lines",
                             name="M/D/1 (serviço constante)", line=dict(color=GREEN)))
    fig.update_layout(**{**LAYOUT, "height": 460}, xaxis_title="utilização por servidor ρ",
                      yaxis_title="Wq / E[S]", yaxis_range=[0, 20])
    fig.update_traces(hovertemplate="ρ = %{x:.2f}<br>Wq/E[S] = %{y:.2f}<extra>%{fullData.name}</extra>")
    return fig


OBSERVE = """
- **Não linearidade:** a espera explode quando ρ se aproxima de 1, em qualquer modelo.
- **Agregação (pooling):** com a mesma utilização por servidor, uma fila única com mais servidores espera muito menos.
- **Variabilidade:** pela fórmula de Pollaczek-Khinchine, Wq é proporcional a (1 + CV²)/2. Reduzir a variabilidade diminui a fila sem aumentar a capacidade.
"""

FORMULAS = r"""
### Notação e Lei de Little

$\lambda$: taxa de chegada; $\mu$: taxa de serviço por servidor; $c$: número de servidores;
$\rho = \dfrac{\lambda}{c\mu}$. Em regime estacionário:

$$L = \lambda W \qquad L_q = \lambda W_q \qquad W = W_q + \frac{1}{\mu}$$

### M/M/1 ($\rho < 1$)

$$P(n) = (1-\rho)\,\rho^{n} \qquad L = \frac{\rho}{1-\rho} \qquad W_q = \frac{\rho}{\mu-\lambda} \qquad W = \frac{1}{\mu-\lambda}$$

### M/M/c ($\lambda < c\mu$), Erlang C

Com $a = \lambda/\mu$, a probabilidade de esperar é

$$C = \frac{\dfrac{a^{c}}{c!\,(1-\rho)}}{\displaystyle\sum_{n=0}^{c-1}\frac{a^{n}}{n!} + \frac{a^{c}}{c!\,(1-\rho)}}$$

Com isso:

$$L_q = \frac{C\,\rho}{1-\rho} \qquad W_q = \frac{C}{c\mu-\lambda}$$

### M/M/1/K

$$P(n) = \frac{\rho^{n}}{\sum_{i=0}^{K}\rho^{i}} \qquad \lambda_{ef} = \lambda\,\bigl(1-P(K)\bigr) \qquad W = \frac{L}{\lambda_{ef}}$$

### M/G/1, Pollaczek-Khinchine

$$W_q = \frac{\rho}{1-\rho}\cdot\frac{1+CV^{2}}{2}\cdot E[S]$$
"""

# ------------------------------------------------------------------- app
@st.cache_data(show_spinner=False)
def simulate_cached(*args):
    return simulate(*args)


def metric(col, label, value, sub):
    col.metric(label, value)
    col.caption(sub)


st.title("Teoria das Filas: laboratório interativo")
st.caption("Engenharia de Produção")

tab_sim, tab_var, tab_form = st.tabs(["Simulador", "Variabilidade e agregação", "Fórmulas"])

with st.sidebar:
    st.header("Parâmetros do simulador")
    model_label = st.selectbox("Modelo", list(MODELS), index=0)
    model = MODELS[model_label]
    lam = st.slider("Taxa de chegada λ (clientes/h)", 1.0, 60.0, 20.0, 0.5)
    mu = st.slider("Taxa de serviço μ por servidor (clientes/h)", 1.0, 60.0, 25.0, 0.5)
    servers = st.slider("Número de servidores c", 1, 10, 2) if model == "mmc" else 1
    capacity = (st.slider("Capacidade K (inclui quem está em atendimento)", 1, 30, 5)
                if model == "mm1k" else 5)
    cv = (st.slider("Coeficiente de variação do serviço", 0.0, 3.0, 1.0, 0.1)
          if model == "mg1" else 1.0)
    n_customers = st.selectbox("Clientes simulados", [2000, 10000, 50000], index=1,
                               format_func=lambda v: f"{v:,}".replace(",", "."))
    seed = int(st.number_input("Semente aleatória", min_value=0, value=42, step=1))
    st.caption("Tempos internos em horas e exibidos em minutos. "
               "Os primeiros 10% dos clientes são descartados como aquecimento.")

with tab_sim:
    t = theory(model, lam, mu, servers, capacity, cv)
    s = simulate_cached(model, lam, mu, servers, capacity, cv, n_customers, seed)

    c1, c2, c3, c4 = st.columns(4)
    if t is None:
        c1.error("**Instável**\n\nλ ≥ cμ: a fila cresce sem limite")
    else:
        metric(c1, "Utilização ρ", fmt(t["rho"], 100, 1, "%"), f"simulada: {fmt(s['rho'], 100, 1, '%')}")
    metric(c2, "Espera na fila Wq", fmt(t["Wq"] if t else None, 60, 1, " min"),
           f"simulada: {fmt(s['Wq'], 60, 1, ' min')}")
    metric(c3, "Clientes na fila Lq", fmt(t["Lq"] if t else None), f"simulado: {fmt(s['Lq'])}")
    if model == "mm1k":
        metric(c4, "Bloqueio P(K)", fmt(t["p_block"], 100, 1, "%"),
               f"simulado: {fmt(s['p_block'], 100, 1, '%')}")
    else:
        metric(c4, "Chance de esperar", fmt(t["p_wait"] if t else None, 100, 1, "%"),
               f"simulada: {fmt(s['p_wait'], 100, 1, '%')}")

    left, right = st.columns(2)
    with left:
        st.subheader("Número de clientes no sistema ao longo do tempo")
        st.plotly_chart(plot_trajectory(s, t, lam), width="stretch")
    with right:
        st.subheader("Distribuição do número no sistema, P(n)")
        st.plotly_chart(plot_distribution(s, t, model, capacity), width="stretch")

    left, right = st.columns(2)
    with left:
        st.subheader("Teoria x simulação")
        st.dataframe(comparison_table(t, s), hide_index=True, width="stretch")
    with right:
        st.subheader("Espera na fila em função da taxa de chegada")
        st.plotly_chart(plot_curve(model, lam, mu, servers, capacity, cv, t), width="stretch")

with tab_var:
    cv_compare = st.slider("Coeficiente de variação do serviço (M/G/1)", 0.0, 3.0, 2.0, 0.1)
    st.caption("Todas as curvas usam o mesmo tempo médio de serviço. "
               "O eixo vertical mostra a espera em múltiplos desse tempo médio, "
               "o que torna o gráfico válido para qualquer escala de tempo.")
    st.subheader("Espera relativa Wq / E[S] em função da utilização de cada servidor")
    st.plotly_chart(plot_compare(cv_compare), width="stretch")
    st.subheader("O que observar")
    st.markdown(OBSERVE)

with tab_form:
    st.markdown(FORMULAS)
