#!/usr/bin/env python3
"""
Screener "calidad en oferta" — Brasil (Ibovespa) + USA (S&P 500).

Busca empresas grandes y financieramente sólidas cuyo precio cayó mucho más que su
índice, y que muestran señales de haber dejado de caer. Genera un ranking (CSV) y
un dashboard HTML.

NO es una señal de compra. Es una lista de candidatas para investigar.

Uso:
    python3 screener.py                 # Brasil + USA
    python3 screener.py --country BR    # solo Brasil
    python3 screener.py --country US    # solo USA
    python3 screener.py --top 15        # cuántas mostrar por país (default 20)
    python3 screener.py --no-fundamentals   # solo etapa de precios (rápido, sin puntaje de calidad)

Requisitos: pip install yfinance pandas numpy requests
"""

from __future__ import annotations

import argparse
import base64
import datetime as dt
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

try:
    import yfinance as yf
except ImportError:
    sys.exit("Falta yfinance. Instala con: pip install yfinance pandas numpy requests")

try:
    import requests
except ImportError:
    requests = None

BASE = Path(__file__).resolve().parent
DATA = BASE / "data"
DATA.mkdir(exist_ok=True)
RESULTS = BASE / "results"
RESULTS.mkdir(exist_ok=True)


def archivo_datos(nombre: str) -> Path:
    """Busca un archivo de datos en data/ y, si no está, en la raíz del proyecto."""
    for p in (DATA / nombre, BASE / nombre):
        if p.exists():
            return p
    return DATA / nombre

# ---------------------------------------------------------------------------
# CONFIGURACIÓN — ajusta aquí los umbrales
# ---------------------------------------------------------------------------
CONFIG = {
    "BR": {
        "nombre": "Brasil (Ibovespa)",
        "indice": "^BVSP",
        "sufijo": ".SA",
        "moneda": "BRL",
        "cap_minima": 20e9,       # R$ 20.000 millones
        "cap_grande": 80e9,       # R$ 80.000 millones = puntaje máximo de tamaño
    },
    "US": {
        "nombre": "USA (S&P 500)",
        "indice": "^GSPC",
        "sufijo": "",
        "moneda": "USD",
        "cap_minima": 10e9,       # US$ 10.000 millones
        "cap_grande": 50e9,
    },
    # Etapa 1 (precios): qué cuenta como "cayó mucho"
    "drawdown_minimo": -0.25,         # caída desde el máximo de 52 semanas (≤ -25%)
    "drawdown_relativo_minimo": -0.10,  # cuánto peor que el índice (≤ -10 puntos)
    "dias_sin_nuevo_minimo": 15,      # señal de estabilización: días hábiles sin nuevo mínimo
    # Etapa 2 (calidad): filtros duros
    "roe_minimo": 0.08,               # retorno sobre patrimonio ≥ 8%
    "deuda_ebitda_maxima": 4.0,       # deuda neta / EBITDA ≤ 4 (bancos exentos)
    "historial_dias": "3y",
}

SECTORES_FINANCIEROS = {"Financial Services", "Financials"}  # sin deuda/EBITDA ni margen operativo comparables


# ---------------------------------------------------------------------------
# UNIVERSO
# ---------------------------------------------------------------------------
def universo_us() -> pd.DataFrame:
    """S&P 500: intenta actualizar desde GitHub; si falla, usa data/sp500.csv."""
    url = "https://raw.githubusercontent.com/datasets/s-and-p-500-companies/main/data/constituents.csv"
    df = None
    if requests is not None:
        try:
            r = requests.get(url, timeout=20)
            r.raise_for_status()
            from io import StringIO
            df = pd.read_csv(StringIO(r.text))
            df.to_csv(DATA / "sp500.csv", index=False)
            print(f"  S&P 500: lista actualizada desde GitHub ({len(df)} empresas)")
        except Exception as e:
            print(f"  S&P 500: no se pudo actualizar ({e}); uso la lista local")
    if df is None:
        df = pd.read_csv(archivo_datos("sp500.csv"))
    out = pd.DataFrame({
        "ticker": df["Symbol"].str.replace(".", "-", regex=False),  # BRK.B -> BRK-B (formato Yahoo)
        "nombre": df["Security"],
        "sector": df["GICS Sector"],
    })
    return out


def universo_br() -> pd.DataFrame:
    """Ibovespa: 1) data/universe_br_manual.csv si existe; 2) composición en vivo de B3; 3) respaldo local."""
    manual = archivo_datos("universe_br_manual.csv")
    if manual.exists():
        df = pd.read_csv(manual)
        print(f"  Ibovespa: uso lista manual ({len(df)} tickers)")
        return pd.DataFrame({"ticker": df["ticker"].str.upper().str.strip(), "nombre": "", "sector": ""})

    tickers = None
    if requests is not None:
        try:
            payload = {"language": "pt-br", "pageNumber": 1, "pageSize": 150, "index": "IBOV", "segment": "1"}
            b64 = base64.b64encode(json.dumps(payload).encode()).decode()
            url = f"https://sistemaswebb3-listados.b3.com.br/indexProxy/indexCall/GetPortfolioDay/{b64}"
            r = requests.get(url, timeout=20, headers={"User-Agent": "Mozilla/5.0"})
            r.raise_for_status()
            js = r.json()
            tickers = [row["cod"] for row in js["results"]]
            pd.DataFrame({"ticker": tickers}).to_csv(DATA / "ibov_ultima.csv", index=False)
            print(f"  Ibovespa: composición en vivo de B3 ({len(tickers)} tickers, vigente {js['header'].get('date', '?')})")
        except Exception as e:
            print(f"  Ibovespa: B3 no respondió ({e}); uso lista de respaldo")
    if tickers is None:
        src = DATA / "ibov_ultima.csv" if (DATA / "ibov_ultima.csv").exists() else archivo_datos("ibov_fallback.csv")
        tickers = pd.read_csv(src)["ticker"].tolist()
        print(f"  Ibovespa: {len(tickers)} tickers desde {src.name}")
    return pd.DataFrame({"ticker": tickers, "nombre": "", "sector": ""})


# ---------------------------------------------------------------------------
# ETAPA 1 — PRECIOS
# ---------------------------------------------------------------------------
def descargar_precios(tickers: list[str], periodo: str) -> pd.DataFrame:
    """Precios de cierre ajustados, columnas = tickers. Descarga por bloques para no saturar Yahoo."""
    frames = []
    for i in range(0, len(tickers), 100):
        bloque = tickers[i:i + 100]
        for intento in range(3):
            try:
                d = yf.download(bloque, period=periodo, auto_adjust=True, progress=False, threads=True, group_by="column")
                break
            except Exception as e:
                print(f"    reintento {intento + 1} ({e})")
                time.sleep(5)
        else:
            continue
        close = d["Close"] if isinstance(d.columns, pd.MultiIndex) else d[["Close"]].rename(columns={"Close": bloque[0]})
        frames.append(close)
    if not frames:
        return pd.DataFrame()
    px = pd.concat(frames, axis=1)
    px = px.loc[:, ~px.columns.duplicated()]
    return px.dropna(how="all")


def metricas_precio(serie: pd.Series, indice: pd.Series) -> dict | None:
    s = serie.dropna()
    if len(s) < 200:
        return None
    precio = float(s.iloc[-1])
    ult_252 = s.iloc[-252:]
    max_52 = float(ult_252.max())
    min_52 = float(ult_252.min())
    dd = precio / max_52 - 1
    fecha_max = ult_252.idxmax()

    # Drawdown del índice desde su propio máximo de 52 semanas
    idx = indice.dropna()
    idx_252 = idx.iloc[-252:]
    dd_idx = float(idx_252.iloc[-1] / idx_252.max() - 1)
    dd_rel = dd - dd_idx

    # Caída relativa al índice desde la fecha del máximo de la acción (más precisa)
    try:
        idx_desde = idx.loc[fecha_max:]
        ret_idx_desde_max = float(idx_desde.iloc[-1] / idx_desde.iloc[0] - 1)
    except Exception:
        ret_idx_desde_max = dd_idx
    dd_rel_desde_max = dd - ret_idx_desde_max

    sma50 = float(s.iloc[-50:].mean())
    sma200 = float(s.iloc[-200:].mean())
    n = CONFIG["dias_sin_nuevo_minimo"]
    min_reciente = float(s.iloc[-n:].min())
    min_previo = float(s.iloc[-120:-n].min()) if len(s) > 120 else min_52
    sin_nuevo_minimo = min_reciente > min_previo
    ret_1m = float(s.iloc[-1] / s.iloc[-21] - 1)
    ret_1a = float(s.iloc[-1] / s.iloc[-252] - 1)

    # Precio vs. su propio promedio de 3 años (z-score): negativo = barato vs. su historia
    hist = s.iloc[-756:] if len(s) >= 400 else s
    z_3a = float((precio - hist.mean()) / hist.std()) if hist.std() > 0 else 0.0

    return {
        "precio": precio,
        "max_52s": max_52,
        "min_52s": min_52,
        "fecha_max_52s": fecha_max.date(),
        "drawdown_52s": dd,
        "drawdown_indice": dd_idx,
        "drawdown_relativo": dd_rel_desde_max,
        "ret_1m": ret_1m,
        "ret_1a": ret_1a,
        "sobre_sma50": precio > sma50,
        "sobre_sma200": precio > sma200,
        "sin_nuevo_minimo": sin_nuevo_minimo,
        "z_3a": z_3a,
        "serie_1a": s.iloc[-252:].round(2).tolist(),
    }


# ---------------------------------------------------------------------------
# ETAPA 2 — FUNDAMENTALES
# ---------------------------------------------------------------------------
def fundamentales(ticker_yf: str) -> dict:
    campos = {}
    try:
        info = yf.Ticker(ticker_yf).info or {}
    except Exception as e:
        return {"error": str(e)}

    def g(k):
        v = info.get(k)
        return float(v) if isinstance(v, (int, float)) and not (isinstance(v, float) and math.isnan(v)) else None

    cap = g("marketCap")
    ebitda = g("ebitda")
    deuda = g("totalDebt")
    caja = g("totalCash")
    deuda_neta_ebitda = None
    if ebitda and ebitda > 0 and deuda is not None:
        deuda_neta_ebitda = ((deuda or 0) - (caja or 0)) / ebitda

    campos.update({
        "nombre": info.get("longName") or info.get("shortName") or "",
        "sector": info.get("sector") or "",
        "industria": info.get("industry") or "",
        "cap_mercado": cap,
        "roe": g("returnOnEquity"),
        "margen_operativo": g("operatingMargins"),
        "deuda_neta_ebitda": deuda_neta_ebitda,
        "flujo_caja_libre": g("freeCashflow"),
        "pe_actual": g("trailingPE"),
        "pe_futuro": g("forwardPE"),
        "precio_valor_libro": g("priceToBook"),
        "dividend_yield": g("dividendYield"),
        "payout": g("payoutRatio"),
        "crecimiento_ingresos": g("revenueGrowth"),
        "crecimiento_utilidades": g("earningsGrowth"),
        "precio_objetivo_analistas": g("targetMeanPrice"),
        "n_analistas": g("numberOfAnalystOpinions"),
        "recomendacion": info.get("recommendationKey") or "",
    })
    return campos


# ---------------------------------------------------------------------------
# PUNTAJE
# ---------------------------------------------------------------------------
def clip(x, lo, hi):
    return max(lo, min(hi, x))


def puntaje(row: dict, pais: str) -> dict:
    """Puntaje 0–100 en cinco bloques. Devuelve dict con subpuntajes y total."""
    cfg = CONFIG[pais]
    p = {}

    # 1. Profundidad de la caída (0–20): -25% → 0, -50% → 20
    p["p_caida"] = 20 * clip((-row["drawdown_52s"] - 0.25) / 0.25, 0, 1)

    # 2. Caída relativa al índice (0–15): -10 pts → 0, -35 pts → 15
    p["p_relativa"] = 15 * clip((-row["drawdown_relativo"] - 0.10) / 0.25, 0, 1)

    # 3. Estabilización (0–15)
    p["p_estabiliza"] = 7 * row["sin_nuevo_minimo"] + 5 * row["sobre_sma50"] + 3 * (row["ret_1m"] > 0)

    # 4. Calidad (0–35)
    cap = row.get("cap_mercado") or 0
    roe = row.get("roe")
    mo = row.get("margen_operativo")
    dne = row.get("deuda_neta_ebitda")
    fcf = row.get("flujo_caja_libre")
    financiero = row.get("sector") in SECTORES_FINANCIEROS
    q = 0.0
    q += 10 * clip((cap - cfg["cap_minima"]) / (cfg["cap_grande"] - cfg["cap_minima"]), 0, 1)
    q += 10 * clip(((roe or 0) - 0.08) / 0.17, 0, 1)          # 8% → 0, 25% → 10
    if financiero:
        q += 5  # bancos/aseguradoras: deuda y margen no comparables; se da la mitad del bloque
    else:
        q += 5 * clip(((mo or 0) - 0.05) / 0.20, 0, 1)         # margen 5% → 0, 25% → 5
        if dne is None:
            q += 2.5
        else:
            q += 5 * clip((4.0 - dne) / 4.0, 0, 1)              # deuda/EBITDA 4 → 0, 0 → 5
    q += 5 if (fcf is None or fcf > 0) else 0
    p["p_calidad"] = q

    # 5. Valoración (0–15): precio vs. su propia historia (z-score 3 años) + P/E futuro < P/E actual
    v = 0.0
    v += 10 * clip((-row["z_3a"] - 0.5) / 1.5, 0, 1)            # z -0.5 → 0, z -2 → 10
    pe_a, pe_f = row.get("pe_actual"), row.get("pe_futuro")
    if pe_a and pe_f and pe_a > 0 and pe_f > 0 and pe_f < pe_a:
        v += 5
    p["p_valoracion"] = v

    # Penalización por alertas de value trap: -6 puntos por cada una (máximo -30)
    n_al = len(alertas(row, pais))
    p["p_alertas"] = -min(30, 6 * n_al)

    p["puntaje"] = round(max(0.0, sum(p.values())), 1)
    return p


def alertas(row: dict, pais: str) -> list[str]:
    """Razones para desconfiar (value trap). Se muestran junto al puntaje."""
    cfg = CONFIG[pais]
    a = []
    roe = row.get("roe")
    if roe is not None and roe < CONFIG["roe_minimo"]:
        a.append(f"ROE bajo ({roe:.0%})")
    dne = row.get("deuda_neta_ebitda")
    if dne is not None and dne > CONFIG["deuda_ebitda_maxima"] and row.get("sector") not in SECTORES_FINANCIEROS:
        a.append(f"deuda neta/EBITDA alta ({dne:.1f}x)")
    fcf = row.get("flujo_caja_libre")
    if fcf is not None and fcf < 0:
        a.append("flujo de caja libre negativo")
    cu = row.get("crecimiento_utilidades")
    if cu is not None and cu < -0.3:
        a.append(f"utilidades cayendo ({cu:.0%})")
    ci = row.get("crecimiento_ingresos")
    if ci is not None and ci < -0.1:
        a.append(f"ingresos cayendo ({ci:.0%})")
    if not row["sin_nuevo_minimo"]:
        a.append("sigue haciendo nuevos mínimos")
    if row["ret_1a"] < -0.5:
        a.append(f"-{abs(row['ret_1a']):.0%} en 12 meses")
    return a


# ---------------------------------------------------------------------------
# PIPELINE
# ---------------------------------------------------------------------------
def correr_pais(pais: str, usar_fundamentales: bool) -> pd.DataFrame:
    cfg = CONFIG[pais]
    print(f"\n=== {cfg['nombre']} ===")
    uni = universo_us() if pais == "US" else universo_br()
    uni["ticker_yf"] = uni["ticker"] + cfg["sufijo"]

    print(f"  Descargando precios de {len(uni)} acciones + índice...")
    px = descargar_precios(uni["ticker_yf"].tolist() + [cfg["indice"]], CONFIG["historial_dias"])
    if px.empty or cfg["indice"] not in px:
        print("  ERROR: no se pudieron descargar precios. ¿Hay internet? ¿Yahoo Finance responde?")
        return pd.DataFrame()
    indice = px[cfg["indice"]]

    filas = []
    sin_datos = []
    for _, u in uni.iterrows():
        t = u["ticker_yf"]
        if t not in px:
            sin_datos.append(u["ticker"])
            continue
        m = metricas_precio(px[t], indice)
        if m is None:
            sin_datos.append(u["ticker"])
            continue
        m.update({"pais": pais, "ticker": u["ticker"], "ticker_yf": t,
                  "nombre": u["nombre"], "sector": u["sector"]})
        filas.append(m)
    if sin_datos:
        print(f"  Sin datos suficientes ({len(sin_datos)}): {', '.join(sin_datos[:15])}{'...' if len(sin_datos) > 15 else ''}")

    df = pd.DataFrame(filas)
    print(f"  Índice: {indice.iloc[-1]:,.0f} ({float(indice.iloc[-252:].iloc[-1] / indice.iloc[-252:].max() - 1):+.1%} desde su máximo de 52s)")
    cand = df[(df["drawdown_52s"] <= CONFIG["drawdown_minimo"]) &
              (df["drawdown_relativo"] <= CONFIG["drawdown_relativo_minimo"])].copy()
    print(f"  Etapa 1: {len(df)} con precios → {len(cand)} con caída ≥ {-CONFIG['drawdown_minimo']:.0%} y peor que el índice")

    if cand.empty:
        return cand

    if usar_fundamentales:
        print(f"  Etapa 2: fundamentales de {len(cand)} candidatas (≈{len(cand) * 1.5:.0f} s)...")
        regs = []
        for i, (_, r) in enumerate(cand.iterrows(), 1):
            f = fundamentales(r["ticker_yf"])
            if f.get("nombre"):
                r["nombre"] = f["nombre"]
            if f.get("sector"):
                r["sector"] = f["sector"]
            regs.append({**r.to_dict(), **{k: v for k, v in f.items() if k not in ("nombre", "sector")}})
            if i % 10 == 0:
                print(f"    {i}/{len(cand)}")
            time.sleep(0.3)
        cand = pd.DataFrame(regs)
        # Filtro duro de tamaño (solo si conocemos la capitalización)
        antes = len(cand)
        cand = cand[cand["cap_mercado"].isna() | (cand["cap_mercado"] >= cfg["cap_minima"])]
        print(f"  Filtro de tamaño (cap ≥ {cfg['cap_minima'] / 1e9:.0f} mil millones {cfg['moneda']}): {antes} → {len(cand)}")

    scores = cand.apply(lambda r: puntaje(r.to_dict(), pais), axis=1, result_type="expand")
    cand = pd.concat([cand, scores], axis=1)
    cand["alertas"] = cand.apply(lambda r: "; ".join(alertas(r.to_dict(), pais)), axis=1)
    cand["n_alertas"] = cand["alertas"].apply(lambda s: 0 if not s else s.count(";") + 1)
    cand = cand.sort_values("puntaje", ascending=False).reset_index(drop=True)
    return cand


# ---------------------------------------------------------------------------
# SALIDAS
# ---------------------------------------------------------------------------
def fmt_pct(x):
    return "—" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:+.0%}"


def fmt_num(x, d=1):
    return "—" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.{d}f}"


def fmt_cap(x, moneda):
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "—"
    return f"{x / 1e9:,.0f} mm {moneda}"


def sparkline(vals: list[float], w=140, h=36) -> str:
    v = [x for x in vals if x is not None and not (isinstance(x, float) and math.isnan(x))]
    if len(v) < 2:
        return ""
    lo, hi = min(v), max(v)
    rng = hi - lo or 1
    pts = []
    for i, x in enumerate(v):
        px_ = i / (len(v) - 1) * (w - 4) + 2
        py_ = h - 2 - (x - lo) / rng * (h - 4)
        pts.append(f"{px_:.1f},{py_:.1f}")
    i_max = v.index(hi)
    xm = i_max / (len(v) - 1) * (w - 4) + 2
    return (f'<svg width="{w}" height="{h}" viewBox="0 0 {w} {h}" aria-hidden="true">'
            f'<polyline points="{" ".join(pts)}" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linejoin="round"/>'
            f'<circle cx="{xm:.1f}" cy="2" r="2" fill="currentColor" opacity=".5"/>'
            f'<circle cx="{pts[-1].split(",")[0]}" cy="{pts[-1].split(",")[1]}" r="2.5" fill="currentColor"/></svg>')


def tabla_html(df: pd.DataFrame, pais: str, top: int) -> str:
    cfg = CONFIG[pais]
    if df.empty:
        return f"<p class='vacio'>Ninguna acción de {cfg['nombre']} cumple hoy los criterios de caída.</p>"
    filas = []
    for _, r in df.head(top).iterrows():
        al = r.get("alertas") or ""
        al_html = "".join(f"<span class='alerta'>{a.strip()}</span>" for a in al.split(";") if a.strip())
        pe = f"{fmt_num(r.get('pe_actual'))} / {fmt_num(r.get('pe_futuro'))}"
        filas.append(f"""
<tr>
  <td class="rank">{len(filas) + 1}</td>
  <td class="tk"><b>{r['ticker']}</b><div class="nm">{(r.get('nombre') or '')[:40]}</div><div class="nm">{r.get('sector') or ''}</div></td>
  <td class="spark">{sparkline(r['serie_1a'])}</td>
  <td class="num">{r['precio']:,.2f}</td>
  <td class="num neg">{fmt_pct(r['drawdown_52s'])}</td>
  <td class="num neg">{fmt_pct(r['drawdown_relativo'])}</td>
  <td class="num">{fmt_pct(r['ret_1m'])}</td>
  <td class="num">{fmt_cap(r.get('cap_mercado'), cfg['moneda'])}</td>
  <td class="num">{fmt_pct(r.get('roe'))}</td>
  <td class="num">{'n/a' if r.get('sector') in SECTORES_FINANCIEROS else fmt_num(r.get('deuda_neta_ebitda')) + 'x'}</td>
  <td class="num">{pe}</td>
  <td class="num">{fmt_pct(r.get('dividend_yield')) if r.get('dividend_yield') is not None and not pd.isna(r.get('dividend_yield')) else '—'}</td>
  <td class="score"><div class="bar"><div style="width:{r['puntaje']}%"></div></div><b>{r['puntaje']:.0f}</b>
      <div class="sub">caída {r['p_caida']:.0f} · rel {r['p_relativa']:.0f} · estab {r['p_estabiliza']:.0f} · calidad {r['p_calidad']:.0f} · valor {r['p_valoracion']:.0f} · alertas {r['p_alertas']:.0f}</div></td>
  <td class="al">{al_html or '<span class="ok">sin alertas</span>'}</td>
</tr>""")
    return f"""
<table>
<thead><tr>
<th>#</th><th>Acción</th><th>12 meses</th><th>Precio</th>
<th title="Caída desde el máximo de 52 semanas">Caída 52s</th>
<th title="Cuánto peor que el índice desde el máximo de la acción">vs. índice</th>
<th title="Retorno último mes">1 mes</th>
<th title="Capitalización de mercado">Cap.</th>
<th title="Retorno sobre patrimonio">ROE</th>
<th title="Deuda neta / EBITDA">Deuda/EBITDA</th>
<th title="P/E actual / P/E futuro (precio sobre ganancia)">P/E act / fut</th>
<th>Div.</th><th>Puntaje</th><th>Alertas</th>
</tr></thead>
<tbody>{''.join(filas)}</tbody>
</table>"""


def dashboard(resultados: dict[str, pd.DataFrame], top: int, fecha: str) -> str:
    secciones = []
    for pais, df in resultados.items():
        cfg = CONFIG[pais]
        n = len(df)
        secciones.append(f"<section><h2>{cfg['nombre']} <span class='n'>{n} candidata{'s' if n != 1 else ''}</span></h2>{tabla_html(df, pais, top)}</section>")
    return f"""<!doctype html>
<html lang="es"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Screener calidad en oferta — {fecha}</title>
<style>
:root{{--bg:#fbfaf7;--fg:#1d1d1b;--mut:#6b6a66;--line:#e4e1d9;--neg:#9a3b2e;--card:#fff;--bar:#2f5f8a;--al:#fbe9d8;--alfg:#7a3e10;--ok:#2a6b3f}}
@media(prefers-color-scheme:dark){{:root{{--bg:#16171a;--fg:#ececea;--mut:#9b9a96;--line:#2c2d31;--neg:#e0796a;--card:#1e1f23;--bar:#6ea0cf;--al:#3a2a18;--alfg:#f0c08a;--ok:#7fcf9a}}}}
*{{box-sizing:border-box}}body{{margin:0;background:var(--bg);color:var(--fg);font:14px/1.45 -apple-system,Inter,Segoe UI,sans-serif;padding:24px 16px 48px}}
main{{max-width:1400px;margin:0 auto}}h1{{font-size:22px;margin:0 0 4px}}h2{{font-size:17px;margin:32px 0 10px}}.n{{color:var(--mut);font-weight:400;font-size:14px}}
.meta{{color:var(--mut);margin-bottom:8px}}.aviso{{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:12px 14px;margin:14px 0;color:var(--mut)}}
table{{width:100%;border-collapse:collapse;background:var(--card);border:1px solid var(--line);border-radius:8px;overflow:hidden}}
th{{text-align:left;font-weight:600;color:var(--mut);font-size:12px;padding:10px 8px;border-bottom:1px solid var(--line);white-space:nowrap}}
td{{padding:10px 8px;border-bottom:1px solid var(--line);vertical-align:top}}tr:last-child td{{border-bottom:0}}
.num{{text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap}}.neg{{color:var(--neg)}}.rank{{color:var(--mut)}}
.tk{{min-width:150px}}.nm{{color:var(--mut);font-size:12px}}.spark{{color:var(--bar)}}
.score{{min-width:150px}}.bar{{height:6px;background:var(--line);border-radius:3px;margin-bottom:4px}}.bar div{{height:100%;background:var(--bar);border-radius:3px}}.sub{{color:var(--mut);font-size:11px}}
.al{{max-width:220px}}.alerta{{display:inline-block;background:var(--al);color:var(--alfg);border-radius:4px;padding:1px 6px;margin:0 4px 4px 0;font-size:12px}}.ok{{color:var(--ok);font-size:12px}}
.vacio{{color:var(--mut)}}.leyenda{{color:var(--mut);font-size:12px;margin-top:10px}}
@media(max-width:900px){{.spark,.al{{display:none}}}}
</style></head><body><main>
<h1>Screener "calidad en oferta"</h1>
<div class="meta">Corrida: {fecha} · Fuente de precios y fundamentales: Yahoo Finance (yfinance) · Universo: Ibovespa y S&amp;P 500</div>
<div class="aviso">Esto es una lista de candidatas para investigar, no una recomendación de compra. Puntaje 0–100: caída (20) + caída relativa al índice (15) + estabilización (15) + calidad (35) + valoración (15), menos 6 puntos por cada alerta. Las alertas señalan razones típicas de <i>value trap</i> (acción barata que sigue barata porque el negocio se deterioró). Análisis sin asesoría financiera certificada.</div>
{''.join(secciones)}
<div class="leyenda">Caída 52s: precio vs. máximo de 52 semanas · vs. índice: caída de la acción menos la del índice desde la fecha del máximo de la acción · ROE: retorno sobre patrimonio · Deuda/EBITDA: deuda neta sobre ganancia operativa (bancos: no aplica) · P/E: precio sobre ganancia por acción (actual / esperado 12 meses) · Div.: rendimiento por dividendo anual.</div>
</main></body></html>"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--country", choices=["BR", "US", "ALL"], default="ALL")
    ap.add_argument("--top", type=int, default=20)
    ap.add_argument("--no-fundamentals", action="store_true")
    args = ap.parse_args()

    paises = ["BR", "US"] if args.country == "ALL" else [args.country]
    fecha = dt.date.today().isoformat()
    resultados = {}
    for p in paises:
        resultados[p] = correr_pais(p, not args.no_fundamentals)

    todo = pd.concat([d for d in resultados.values() if not d.empty], ignore_index=True) if any(not d.empty for d in resultados.values()) else pd.DataFrame()
    cols_csv = [c for c in [
        "pais", "ticker", "nombre", "sector", "precio", "max_52s", "fecha_max_52s", "drawdown_52s", "drawdown_indice",
        "drawdown_relativo", "ret_1m", "ret_1a", "sin_nuevo_minimo", "sobre_sma50", "sobre_sma200", "z_3a",
        "cap_mercado", "roe", "margen_operativo", "deuda_neta_ebitda", "flujo_caja_libre", "pe_actual", "pe_futuro",
        "precio_valor_libro", "dividend_yield", "crecimiento_ingresos", "crecimiento_utilidades",
        "precio_objetivo_analistas", "n_analistas", "recomendacion",
        "p_caida", "p_relativa", "p_estabiliza", "p_calidad", "p_valoracion", "p_alertas", "puntaje", "alertas"] if c in todo.columns]
    if not todo.empty:
        todo[cols_csv].to_csv(RESULTS / f"screener_{fecha}.csv", index=False)
        todo[cols_csv].to_csv(RESULTS / "ultimo.csv", index=False)
    html = dashboard(resultados, args.top, fecha)
    (RESULTS / f"dashboard_{fecha}.html").write_text(html, encoding="utf-8")
    (RESULTS / "dashboard.html").write_text(html, encoding="utf-8")

    print("\n=== RESUMEN ===")
    for p, df in resultados.items():
        print(f"{CONFIG[p]['nombre']}: {len(df)} candidatas")
        for _, r in df.head(min(args.top, 10)).iterrows():
            print(f"  {r['puntaje']:5.1f}  {r['ticker']:<8} caída {r['drawdown_52s']:+.0%}  vs índice {r['drawdown_relativo']:+.0%}  {('⚠ ' + r['alertas']) if r['alertas'] else ''}")
    print(f"\nArchivos: {RESULTS / 'dashboard.html'}  y  {RESULTS / 'ultimo.csv'}")
    print("Recuerda: candidatas para investigar, no órdenes de compra. Sin asesoría financiera certificada.")


if __name__ == "__main__":
    main()
