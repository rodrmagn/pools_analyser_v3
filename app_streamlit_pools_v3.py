import math
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Dict, List, Optional, Set

import pandas as pd
import streamlit as st


# ==============================================================================
# 1. MODELO DE DADOS E CÁLCULOS (RENDIMENTO DE TAXAS / APR E IL SEMANAL)
# ==============================================================================

FIAT_STABLE_TOKENS: Set[str] = {
    "USDC", "USDT", "USDG", "DAI", "FDUSD", "TUSD", "BUSD", "USDP",
    "PYUSD", "EURC", "EURT", "BRLA", "BRZ", "USDE", "FRAX", "LUSD",
}

MEMECOIN_TOKENS: Set[str] = {
    "DOGE", "SHIB", "PEPE", "FLOKI", "BONK", "WIF", "MEME", "BABYDOGE",
    "BOME", "TURBO", "BRETT", "MOG", "POPCAT", "NEIRO", "PNUT", "TRUMP",
    "MELANIA", "FARTCOIN", "GOAT", "SPX", "CHEEMS", "DOGS", "NOT", "CATI",
    "SIMON", "TST", "MUBARAK", "BROCCOLI", "FOUR", "ANDY", "ELON", "KISHU",
}


@dataclass
class DailyPoolSnapshot:
    date: str          # YYYY-MM-DD
    chain: str         # "bnb" | "robinhood"
    version: str       # "v2" | "v3" | "v4"
    pool_id: str
    pair: str          # ex: "BNB/USDT" ou "ETH/USDG"
    fee_tier: float    # ex: 0.0005 para 0.05%
    tvl_usd: float
    volume_24h_usd: float
    rel_price: float   # preço de token0 em termos de token1
    active_liq_share: float = 0.25


def extract_pair_tokens(pair: str) -> List[str]:
    """Extrai os símbolos normalizados dos tokens que compõem o par."""
    separators = ["/", "-", "_"]
    for sep in separators:
        if sep in pair:
            return [t.strip().upper() for t in pair.split(sep) if t.strip()]
    return [pair.strip().upper()]


def pair_contains_tokens(pair: str, blocklist: Set[str]) -> bool:
    """Verifica se algum token do par pertence ao conjunto bloqueado."""
    tokens = extract_pair_tokens(pair)
    return any(tok in blocklist for tok in tokens)


def il_standard(price_ratio: float) -> float:
    """IL teórico em AMM full-range (valor negativo, ex: -0.057 para 2x)."""
    if price_ratio <= 0:
        return -1.0
    return (2.0 * math.sqrt(price_ratio)) / (1.0 + price_ratio) - 1.0


def il_concentrated_approx(price_ratio: float, half_width_pct: float = 0.15) -> float:
    """
    Aproximação do IL em posição concentrada simétrica [1 - w, 1 + w].
    Usado apenas como indicador informativo semanal na tabela.
    """
    w = max(0.005, min(half_width_pct, 0.90))
    low = 1.0 - w
    high = 1.0 + w
    clamped_ratio = max(low, min(high, price_ratio))

    base_il = il_standard(clamped_ratio)
    concentration_mult = 1.0 / math.sqrt(2.0 * w)
    return max(-0.95, base_il * concentration_mult)


def compute_daily_fee_metrics(
    snap: DailyPoolSnapshot,
    range_width_pct: float = 0.15,
) -> Dict[str, float]:
    """
    Calcula a taxa estimada por dia e o APR na data específica do snapshot,
    sem penalização ou filtragem por Impermanent Loss.
    """
    tvl = max(snap.tvl_usd, 1.0)
    vol = max(snap.volume_24h_usd, 0.0)
    share = max(0.02, min(snap.active_liq_share, 1.0))

    width_factor = max(0.35, min(2.5, 0.15 / max(range_width_pct, 0.01)))
    concentration_boost = min(10.0, (1.0 / share) * width_factor)

    est_daily_fee_rate = ((vol * snap.fee_tier) / tvl) * concentration_boost
    est_apr = est_daily_fee_rate * 365.0

    return {
        "est_daily_fee_pct": est_daily_fee_rate * 100.0,
        "est_apr_pct": est_apr * 100.0,
    }


def compute_weekly_il_pct(
    pool_snaps: List[DailyPoolSnapshot],
    as_of_date: str,
    range_width_pct: float = 0.15,
) -> float:
    """Calcula o indicador de Impermanent Loss na janela semanal (7 dias até as_of_date)."""
    relevant = sorted([s for s in pool_snaps if s.date <= as_of_date], key=lambda x: x.date)
    w7 = relevant[-7:]
    if len(w7) < 2:
        return 0.0

    p_start = max(w7[0].rel_price, 1e-12)
    p_end = max(w7[-1].rel_price, 1e-12)
    price_ratio = p_end / p_start
    return il_concentrated_approx(price_ratio, half_width_pct=range_width_pct) * 100.0


def evaluate_pool_on_date(
    pool_snaps: List[DailyPoolSnapshot],
    as_of_date: str,
    min_tvl_usd: float = 50_000.0,
    range_width_pct: float = 0.15,
) -> Optional[Dict]:
    """Avalia a pool na data de referência."""
    relevant = sorted([s for s in pool_snaps if s.date <= as_of_date], key=lambda x: x.date)
    if not relevant:
        return None

    target_snap = next((s for s in reversed(relevant) if s.date == as_of_date), None)
    if target_snap is None or target_snap.tvl_usd < min_tvl_usd:
        return None

    fee_metrics = compute_daily_fee_metrics(target_snap, range_width_pct=range_width_pct)
    il_7d_pct = compute_weekly_il_pct(relevant, as_of_date=as_of_date, range_width_pct=range_width_pct)

    return {
        "date": target_snap.date,
        "chain": target_snap.chain,
        "version": target_snap.version,
        "pool_id": target_snap.pool_id,
        "pair": target_snap.pair,
        "fee_pct": target_snap.fee_tier * 100.0,
        "tvl_usd": target_snap.tvl_usd,
        "vol_24h_usd": target_snap.volume_24h_usd,
        "est_daily_fee_pct": fee_metrics["est_daily_fee_pct"],
        "est_apr_pct": fee_metrics["est_apr_pct"],
        "il_7d_pct": il_7d_pct,
    }


def load_snapshots_from_df(df: pd.DataFrame) -> List[DailyPoolSnapshot]:
    snaps: List[DailyPoolSnapshot] = []
    for _, row in df.iterrows():
        snaps.append(
            DailyPoolSnapshot(
                date=str(row["date"]).strip(),
                chain=str(row["chain"]).strip().lower(),
                version=str(row["version"]).strip().lower(),
                pool_id=str(row["pool_id"]).strip(),
                pair=str(row["pair"]).strip(),
                fee_tier=float(row["fee_tier"]),
                tvl_usd=float(row["tvl_usd"]),
                volume_24h_usd=float(row["volume_24h_usd"]),
                rel_price=float(row["rel_price"]),
                active_liq_share=float(row.get("active_liq_share", 0.25)),
            )
        )
    return snaps


def generate_demo_snapshots(as_of: datetime, days_history: int = 65) -> List[DailyPoolSnapshot]:
    """
    Gera 65 dias de histórico simulado com pools variadas (cripto-cripto, FIAT e memecoins)
    nas redes BNB Chain e Robinhood Chain.
    """
    snaps: List[DailyPoolSnapshot] = []
    specs = [
        # Pares cripto-cripto / ativos tokenizados (sem FIAT e sem memecoins)
        ("bnb", "v3", "0x_eth_bnb_005", "ETH/BNB", 0.0005, 5_200_000, 3_400_000, 5.05, 0.006, 0.24),
        ("bnb", "v3", "0x_btcb_bnb_005", "BTCB/BNB", 0.0005, 6_800_000, 4_100_000, 142.0, 0.005, 0.25),
        ("bnb", "v3", "0x_cake_bnb_030", "CAKE/BNB", 0.0030, 2_100_000, 1_450_000, 0.0042, 0.014, 0.20),
        ("bnb", "v4", "0x_sol_eth_005", "SOL/ETH", 0.0005, 3_100_000, 2_350_000, 0.062, 0.011, 0.22),
        ("bnb", "v2", "0x_xrp_bnb_030", "XRP/BNB", 0.0030, 1_850_000, 980_000, 0.0038, 0.012, 0.35),
        ("bnb", "v3", "0x_link_eth_030", "LINK/ETH", 0.0030, 1_400_000, 820_000, 0.0058, 0.013, 0.23),
        ("robinhood", "v3", "0x_wbtc_eth_005", "WBTC/ETH", 0.0005, 7_500_000, 4_900_000, 28.4, 0.004, 0.28),
        ("robinhood", "v4", "0x_sol_eth_rh_005", "SOL/ETH", 0.0005, 3_600_000, 2_750_000, 0.062, 0.010, 0.21),
        ("robinhood", "v4", "0x_nvda_eth_030", "NVDA_TOK/ETH", 0.0030, 1_650_000, 1_320_000, 0.045, 0.018, 0.19),
        ("robinhood", "v3", "0x_aapl_wbtc_030", "AAPL_TOK/WBTC", 0.0030, 1_250_000, 790_000, 0.0026, 0.012, 0.22),
        ("robinhood", "v3", "0x_arb_eth_005", "ARB/ETH", 0.0005, 2_300_000, 1_680_000, 0.00032, 0.015, 0.20),
        # Pares com Memecoins
        ("bnb", "v3", "0x_pepe_bnb_100", "PEPE/BNB", 0.0100, 920_000, 1_380_000, 0.000018, 0.032, 0.17),
        ("bnb", "v3", "0x_floki_bnb_030", "FLOKI/BNB", 0.0030, 1_350_000, 1_520_000, 0.00028, 0.028, 0.19),
        ("robinhood", "v4", "0x_doge_eth_030", "DOGE/ETH", 0.0030, 2_450_000, 2_150_000, 0.00011, 0.025, 0.21),
        ("robinhood", "v3", "0x_wif_usdg_100", "WIF/USDG", 0.0100, 810_000, 1_190_000, 2.35, 0.035, 0.16),
        # Pares com moeda FIAT / Stablecoins
        ("bnb", "v3", "0x_bnb_usdt_005", "BNB/USDT", 0.0005, 9_500_000, 6_400_000, 620.0, 0.007, 0.22),
        ("bnb", "v3", "0x_usdc_usdt_001", "USDC/USDT", 0.0001, 15_200_000, 11_800_000, 1.000, 0.0002, 0.45),
        ("bnb", "v3", "0x_eth_usdc_005", "ETH/USDC", 0.0005, 8_100_000, 5_300_000, 3100.0, 0.006, 0.24),
        ("robinhood", "v3", "0x_eth_usdg_005", "ETH/USDG", 0.0005, 6_900_000, 4_850_000, 3100.0, 0.005, 0.25),
        ("robinhood", "v3", "0x_usdc_usdg_001", "USDC/USDG", 0.0001, 10_800_000, 8_200_000, 1.000, 0.0002, 0.48),
        ("robinhood", "v4", "0x_tsla_usdg_030", "TSLA_TOK/USDG", 0.0030, 1_150_000, 1_050_000, 245.0, 0.022, 0.18),
        ("robinhood", "v3", "0x_wbtc_usdg_005", "WBTC/USDG", 0.0005, 5_800_000, 3_750_000, 88000.0, 0.005, 0.26),
    ]

    for day_idx in range(days_history):
        d_str = (as_of - timedelta(days=(days_history - 1) - day_idx)).strftime("%Y-%m-%d")
        for idx_s, (chain, ver, pid, pair, fee, base_tvl, base_vol, base_p, drift, share) in enumerate(specs):
            wave = math.sin(day_idx * 0.30 + idx_s) * drift * 2.5
            trend = (day_idx - (days_history / 2.0)) * drift * 0.25
            rel_p = max(0.000001, base_p * (1.0 + wave + trend))
            vol_mult = 1.0 + 0.32 * math.cos(day_idx * 0.45 + idx_s * 0.7)
            tvl_mult = 1.0 + 0.05 * math.sin(day_idx * 0.18 + idx_s)
            snaps.append(
                DailyPoolSnapshot(
                    date=d_str,
                    chain=chain,
                    version=ver,
                    pool_id=pid,
                    pair=pair,
                    fee_tier=fee,
                    tvl_usd=base_tvl * tvl_mult,
                    volume_24h_usd=base_vol * vol_mult,
                    rel_price=rel_p,
                    active_liq_share=share,
                )
            )
    return snaps


# ==============================================================================
# 2. INTERFACE STREAMLIT (VERSÃO 3)
# ==============================================================================

st.set_page_config(
    page_title="Uniswap Yield Explorer v3 — BNB & Robinhood Chain",
    page_icon="📊",
    layout="wide",
)

st.title("📊 Uniswap Yield Explorer v3 — BNB Chain & Robinhood Chain")
st.caption(
    "Ranking das Top 15 pools com ordenação flexível (TVL, Volume 1d, APR ou Taxa Est./Dia), "
    "filtros de moedas FIAT e memecoins, e indicador semanal de IL."
)

# --- SIDEBAR: CONFIGURAÇÕES ---
with st.sidebar:
    st.header("⚙️ Configurações da Análise")

    selected_chains = st.multiselect(
        "Redes",
        options=["bnb", "robinhood"],
        default=["bnb", "robinhood"],
        format_func=lambda x: "BNB Chain" if x == "bnb" else "Robinhood Chain",
    )

    selected_versions = st.multiselect(
        "Versões Uniswap",
        options=["v2", "v3", "v4"],
        default=["v2", "v3", "v4"],
        format_func=lambda x: x.upper(),
    )

    st.subheader("🧹 Filtros de Tokens")
    exclude_fiat = st.checkbox(
        "🚫 Eliminar moedas fiduciárias (USDC, USDT, USDG, etc.)",
        value=False,
        help="Remove pares que contenham stablecoins pareadas em moeda fiduciária.",
    )

    exclude_memecoins = st.checkbox(
        "🐸 Eliminar tokens classificados como memecoins",
        value=False,
        help="Remove pares que contenham memecoins conhecidas (DOGE, SHIB, PEPE, FLOKI, BONK, WIF, etc.).",
    )

    custom_excluded_raw = st.text_input(
        "Tokens adicionais para excluir (opcional)",
        value="",
        placeholder="Ex: TEST, XYZ, MEME2",
        help="Separe símbolos por vírgula para complementar os filtros acima.",
    )
    custom_excluded_tokens: Set[str] = {
        t.strip().upper() for t in custom_excluded_raw.split(",") if t.strip()
    }

    st.divider()
    st.subheader("📐 Ordenação e Parâmetros")
    sort_criterion = st.selectbox(
        "Ordenar Top 15 pools por:",
        options=[
            "APR (%)",
            "Taxa Est./Dia (%)",
            "TVL (USD)",
            "Volume em 1 dia (USD)",
        ],
        index=0,
    )

    range_width_pct = st.slider(
        "Largura da Faixa Concentrada (±%)",
        min_value=1,
        max_value=50,
        value=15,
        step=1,
        help="Define o multiplicador de concentração usado para estimar a taxa diária, o APR e o indicador de IL semanal.",
    ) / 100.0

    min_tvl_usd = st.number_input(
        "TVL Mínimo (USD)",
        min_value=10_000,
        max_value=50_000_000,
        value=100_000,
        step=50_000,
    )

    st.divider()
    st.subheader("📂 Fonte de Dados")
    uploaded_csv = st.file_uploader(
        "Carregar historico_pools.csv (opcional)",
        type=["csv"],
        help="Colunas esperadas: date, chain, version, pool_id, pair, fee_tier, tvl_usd, volume_24h_usd, rel_price, active_liq_share",
    )

# Carregamento dos dados
if uploaded_csv is not None:
    df_raw = pd.read_csv(uploaded_csv)
    snapshots = load_snapshots_from_df(df_raw)
    data_source_label = f"Arquivo carregado ({uploaded_csv.name})"
elif Path("historico_pools.csv").exists():
    df_raw = pd.read_csv("historico_pools.csv")
    snapshots = load_snapshots_from_df(df_raw)
    data_source_label = "Arquivo local (historico_pools.csv)"
else:
    snapshots = generate_demo_snapshots(datetime.now(timezone.utc), days_history=65)
    data_source_label = "Modo Demonstração (65 dias simulados)"

# Monta blocklist dinâmica de tokens
active_blocklist: Set[str] = set(custom_excluded_tokens)
if exclude_fiat:
    active_blocklist |= FIAT_STABLE_TOKENS
if exclude_memecoins:
    active_blocklist |= MEMECOIN_TOKENS

# Aplicação dos filtros de rede, versão e tokens
filtered_snaps = [
    s for s in snapshots
    if s.chain in selected_chains
    and s.version in selected_versions
    and (not active_blocklist or not pair_contains_tokens(s.pair, active_blocklist))
]

if not filtered_snaps:
    st.warning("Nenhuma pool encontrada com os filtros selecionados.")
    st.stop()

available_dates = sorted({s.date for s in filtered_snaps})
selected_date = st.sidebar.selectbox(
    "Data de Referência da Análise",
    options=available_dates,
    index=len(available_dates) - 1,
)

# Agrupamento e avaliação na data de referência
grouped: Dict[tuple, List[DailyPoolSnapshot]] = {}
for s in filtered_snaps:
    grouped.setdefault((s.chain, s.pool_id), []).append(s)

evaluated_rows = []
for (_, _), p_snaps in grouped.items():
    res = evaluate_pool_on_date(
        p_snaps,
        as_of_date=selected_date,
        min_tvl_usd=float(min_tvl_usd),
        range_width_pct=range_width_pct,
    )
    if res:
        evaluated_rows.append(res)

sort_key_map = {
    "APR (%)": "est_apr_pct",
    "Taxa Est./Dia (%)": "est_daily_fee_pct",
    "TVL (USD)": "tvl_usd",
    "Volume em 1 dia (USD)": "vol_24h_usd",
}
chosen_sort_key = sort_key_map[sort_criterion]
evaluated_rows.sort(key=lambda r: r[chosen_sort_key], reverse=True)

top15_rows = evaluated_rows[:15]

active_filters_desc = []
if exclude_fiat:
    active_filters_desc.append("Sem FIAT")
if exclude_memecoins:
    active_filters_desc.append("Sem Memecoins")
if custom_excluded_tokens:
    active_filters_desc.append(f"Excluídos: {', '.join(sorted(custom_excluded_tokens))}")
filters_badge = " • ".join(active_filters_desc) if active_filters_desc else "Todos os tokens ativos"

st.info(
    f"**Fonte:** {data_source_label} | **Data de Referência:** `{selected_date}` | "
    f"**Ordenação:** `{sort_criterion}` | **Filtros:** `{filters_badge}` | **Faixa:** `±{range_width_pct*100:.0f}%`"
)

if not top15_rows:
    st.warning("Nenhuma pool atingiu o TVL mínimo configurado na data de referência.")
    st.stop()

# --- KPIs DO LÍDER DO DIA ---
leader = top15_rows[0]
k1, k2, k3, k4 = st.columns(4)
k1.metric("🥇 #1 Pool (Critério Atual)", f"{leader['pair']}", f"{leader['chain'].upper()} • {leader['version'].upper()}")
k2.metric("APR / Taxa Est. Dia", f"{leader['est_apr_pct']:.2f}%", f"{leader['est_daily_fee_pct']:.4f}% / dia")
k3.metric("TVL / Volume 1d", f"${leader['tvl_usd']:,.0f}", f"Vol 1d: ${leader['vol_24h_usd']:,.0f}")
k4.metric("IL Semanal (Indicador 7d)", f"{leader['il_7d_pct']:.2f}%", f"Fee Tier: {leader['fee_pct']:.2f}%")

# --- SAÍDA PRINCIPAL: TABELA TOP 15 ---
st.subheader(f"🏆 Top 15 Pools por {sort_criterion} ({selected_date})")

df_top15 = pd.DataFrame(top15_rows)
df_top15.insert(0, "Rank", range(1, len(df_top15) + 1))

col_map = {
    "Rank": "Rank",
    "pair": "Par de Tokens",
    "chain": "Rede",
    "version": "Versão",
    "fee_pct": "Taxa (%)",
    "tvl_usd": "TVL (USD)",
    "vol_24h_usd": "Volume 1d (USD)",
    "est_apr_pct": "APR (%)",
    "est_daily_fee_pct": "Taxa Est./Dia (%)",
    "il_7d_pct": "IL Semanal 7d (%)",
}

df_table = df_top15[list(col_map.keys())].rename(columns=col_map).copy()
df_table["Rede"] = df_table["Rede"].map({"bnb": "BNB Chain", "robinhood": "Robinhood Chain"})
df_table["Versão"] = df_table["Versão"].str.upper()

st.dataframe(
    df_table.style.format(
        {
            "Taxa (%)": "{:.2f}%",
            "TVL (USD)": "${:,.0f}",
            "Volume 1d (USD)": "${:,.0f}",
            "APR (%)": "{:.2f}%",
            "Taxa Est./Dia (%)": "{:.4f}%",
            "IL Semanal 7d (%)": "{:.2f}%",
        }
    ),
    use_container_width=True,
    hide_index=True,
)

# --- GRÁFICO SÍNTESE DAS TOP 15 POOLS (15 A 60 DIAS ANTERIORES) ---
st.divider()
st.subheader("📊 Síntese Histórica das Top 15 Pools: Taxa Diária Líquida e APR")

ctrl_col1, ctrl_col2 = st.columns([1.2, 1.8])
with ctrl_col1:
    lookback_days = st.slider(
        "Faixa temporal anterior à data de referência (dias)",
        min_value=15,
        max_value=60,
        value=15,
        step=5,
        help="Padrão de 15 dias anteriores à data de referência, expansível até 60 dias.",
    )
with ctrl_col2:
    chart_mode = st.radio(
        "Modo de visualização do gráfico",
        options=[
            "Média no período por Pool (Taxa Diária % e APR %)",
            "Evolução Diária Consolidada das Top 15 Pools",
        ],
        horizontal=True,
    )

ref_dt = datetime.strptime(selected_date, "%Y-%m-%d")
start_dt_str = (ref_dt - timedelta(days=lookback_days)).strftime("%Y-%m-%d")

top15_keys = {(r["chain"], r["pool_id"]) for r in top15_rows}
top15_label_map = {
    (r["chain"], r["pool_id"]): f"{r['pair']} ({r['chain'].upper()} {r['fee_pct']:.2f}%)"
    for r in top15_rows
}

history_records = []
for s in filtered_snaps:
    if (s.chain, s.pool_id) in top15_keys and start_dt_str <= s.date <= selected_date:
        m = compute_daily_fee_metrics(s, range_width_pct=range_width_pct)
        history_records.append(
            {
                "Data": s.date,
                "Pool": top15_label_map[(s.chain, s.pool_id)],
                "Taxa Diária Líquida (%)": m["est_daily_fee_pct"],
                "APR (%)": m["est_apr_pct"],
            }
        )

if history_records:
    df_hist_top15 = pd.DataFrame(history_records)
    st.caption(
        f"Janela analisada: **{start_dt_str}** até **{selected_date}** ({lookback_days} dias anteriores)."
    )

    if chart_mode.startswith("Média"):
        df_summary = (
            df_hist_top15.groupby("Pool", as_index=False)[["Taxa Diária Líquida (%)", "APR (%)"]]
            .mean()
            .sort_values(by="APR (%)", ascending=False)
        )
        c_chart1, c_chart2 = st.columns(2)
        with c_chart1:
            st.markdown(f"**Taxa Diária Líquida Média ({lookback_days}d) — %/dia**")
            st.bar_chart(df_summary.set_index("Pool")[["Taxa Diária Líquida (%)"]])
        with c_chart2:
            st.markdown(f"**APR Médio ({lookback_days}d) — % a.a.**")
            st.bar_chart(df_summary.set_index("Pool")[["APR (%)"]])
    else:
        tab_daily_fee, tab_daily_apr = st.tabs(
            ["📈 Evolução Taxa Diária Líquida (%)", "📈 Evolução APR (%)"]
        )
        with tab_daily_fee:
            pivot_fee = df_hist_top15.pivot(
                index="Data", columns="Pool", values="Taxa Diária Líquida (%)"
            )
            st.line_chart(pivot_fee)
        with tab_daily_apr:
            pivot_apr = df_hist_top15.pivot(
                index="Data", columns="Pool", values="APR (%)"
            )
            st.line_chart(pivot_apr)
else:
    st.info("Não há dados históricos suficientes na janela selecionada para plotar o gráfico.")

# --- EXPORTAÇÃO DO TEMPLATE CSV ---
with st.expander("📥 Baixar Template CSV para alimentar com seus dados reais"):
    sample_df = pd.DataFrame([s.__dict__ for s in snapshots[:20]])
    csv_bytes = sample_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="Baixar exemplo_historico_pools_v3.csv",
        data=csv_bytes,
        file_name="exemplo_historico_pools_v3.csv",
        mime="text/csv",
    )
