#!/usr/bin/env python3
"""
Radar diario de inversiones — Brasil + USA (+ cambio a pesos colombianos).

Corre una vez al día (GitHub Actions) y produce docs/index.html + docs/data.json:
  1. Tipos de cambio: USD/BRL, USD/COP y BRL/COP (derivado), con historial de 1 año.
  2. Estado de mercados: Ibovespa, S&P 500, COLCAP, VIX; caída desde máximo de 52 semanas.
  3. Tasas: Selic meta e IPCA 12 meses (Banco Central do Brasil), Tesouro IPCA+ 2045 (Tesouro Direto).
  4. Núcleo de calidad: las empresas más grandes y sólidas de cada país (recalculado con caché semanal).
  5. Alertas sobre el núcleo: "susto" (caída rápida), "oferta profunda" (screener) y "rebote" (salida).
  6. Historial diario en data/history.csv.

NO es asesoría financiera. Genera información para decidir; no órdenes.

Uso:  python3 radar.py            (normal)
      python3 radar.py --rapido   (sin refrescar fundamentales; usa solo caché)
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import yfinance as yf

import screener as S

BASE = Path(__file__).resolve().parent
DATA = BASE / "data"
DOCS = BASE / "docs"
DOCS.mkdir(exist_ok=True)
DATA.mkdir(exist_ok=True)

CFG = {
    # Núcleo de calidad
    "nucleo_n": {"BR": 30, "US": 50},
    "nucleo_roe_min": 0.10,
    "nucleo_utilidades_min": -0.20,     # crecimiento de utilidades trimestrales no peor que -20%
    "nucleo_deuda_ebitda_max": 4.0,
    # Alertas
    "susto_ret_5d": -0.08,              # caída ≥ 8% en 5 días hábiles
    "susto_ret_1d": -0.05,              # o ≥ 5% en un día
    "rebote_desde_min": 0.06,           # subió ≥ 6% desde el mínimo de 20 días
    "rebote_caida_previa": -0.08,       # ...después de haber caído ≥ 8% desde el máximo de 60 días
    "oferta_puntaje_min": 45,
    "oferta_alertas_max": 1,
    # Caché de fundamentales
    "fund_dias_validez": 7,
    "fund_max_por_corrida": 160,
    "fund_pausa_s": 0.25,
}

HOY = dt.date.today()


# ---------------------------------------------------------------------------
# utilidades
# ---------------------------------------------------------------------------
def f(x):
    """float limpio o None (para JSON)."""
    try:
        if x is None:
            return None
        v = float(x)
        return None if math.isnan(v) or math.isinf(v) else v
    except Exception:
        return None


def ret(s: pd.Series, n: int):
    s = s.dropna()
    return f(s.iloc[-1] / s.iloc[-1 - n] - 1) if len(s) > n else None


def resumen_serie(s: pd.Series, puntos=60) -> dict:
    """Métricas estándar + serie comprimida para gráfico (≈60 puntos de 1 año)."""
    s = s.dropna()
    if s.empty:
        return {}
    ult = s.iloc[-252:]
    paso = max(1, len(ult) // puntos)
    comp = ult.iloc[::paso]
    if comp.index[-1] != ult.index[-1]:
        comp = pd.concat([comp, ult.iloc[[-1]]])
    rank = float((ult < ult.iloc[-1]).mean())
    return {
        "valor": f(s.iloc[-1]),
        "fecha": s.index[-1].date().isoformat(),
        "ret_1d": ret(s, 1), "ret_5d": ret(s, 5), "ret_1m": ret(s, 21), "ret_3m": ret(s, 63), "ret_1a": ret(s, 252),
        "max_1a": f(ult.max()), "min_1a": f(ult.min()),
        "vs_max_1a": f(s.iloc[-1] / ult.max() - 1),
        "percentil_1a": rank,  # 0 = mínimo del año, 1 = máximo del año
        "serie": {"fechas": [d.date().isoformat() for d in comp.index], "valores": [round(float(v), 4) for v in comp.values]},
    }


def descargar(tickers: list[str], period="3y") -> pd.DataFrame:
    return S.descargar_precios(tickers, period)


# ---------------------------------------------------------------------------
# 1. Tipos de cambio
# ---------------------------------------------------------------------------
def tipos_de_cambio() -> dict:
    print("Tipos de cambio...")
    px = descargar(["BRL=X", "COP=X"], "2y")
    out = {"fuente": "Yahoo Finance (BRL=X, COP=X); BRL/COP calculado como USD/COP ÷ USD/BRL"}
    if px.empty:
        out["error"] = "sin datos"
        return out
    usdbrl = px["BRL=X"].dropna()
    usdcop = px["COP=X"].dropna()
    brlcop = (usdcop / usdbrl).dropna()
    out["USDBRL"] = {"nombre": "Dólar → Real", "unidad": "R$ por US$", **resumen_serie(usdbrl)}
    out["USDCOP"] = {"nombre": "Dólar → Peso colombiano", "unidad": "COP por US$", **resumen_serie(usdcop)}
    out["BRLCOP"] = {"nombre": "Real → Peso colombiano", "unidad": "COP por R$", **resumen_serie(brlcop)}
    return out


# ---------------------------------------------------------------------------
# 2. Índices
# ---------------------------------------------------------------------------
INDICES = [
    ("IBOV", "Ibovespa", ["^BVSP"]),
    ("SPX", "S&P 500", ["^GSPC"]),
    ("COLCAP", "MSCI COLCAP", ["^COLCAP", "COLCAP.CL", "ICOLCAP.CL"]),
    ("VIX", "VIX (miedo en USA)", ["^VIX"]),
    ("BOVA11", "BOVA11 (ETF Ibovespa)", ["BOVA11.SA"]),
    ("CSPX", "CSPX (ETF S&P 500, Irlanda)", ["CSPX.L"]),
]


def indices() -> dict:
    print("Índices...")
    todos = [t for _, _, ts in INDICES for t in ts]
    px = descargar(todos, "2y")
    out = {}
    for clave, nombre, cands in INDICES:
        serie = None
        for t in cands:
            if t in px and px[t].dropna().shape[0] > 100:
                serie = px[t]
                usado = t
                break
        if serie is None:
            out[clave] = {"nombre": nombre, "error": "sin datos en Yahoo"}
            continue
        out[clave] = {"nombre": nombre, "ticker": usado, **resumen_serie(serie)}
    return out


# ---------------------------------------------------------------------------
# 3. Tasas (BCB + Tesouro Direto)
# ---------------------------------------------------------------------------
def bcb_sgs(codigo: int, n=1):
    url = f"https://api.bcb.gov.br/dados/serie/bcdata.sgs.{codigo}/dados/ultimos/{n}?formato=json"
    r = requests.get(url, timeout=20)
    r.raise_for_status()
    js = r.json()
    return [(x["data"], float(x["valor"].replace(",", "."))) for x in js]


def tasas() -> dict:
    print("Tasas...")
    out = {}
    try:
        d, v = bcb_sgs(432)[-1]
        out["selic_meta"] = {"nombre": "Selic meta (a.a.)", "valor": v, "fecha": d, "fuente": "BCB SGS 432"}
    except Exception as e:
        out["selic_meta"] = {"nombre": "Selic meta (a.a.)", "error": str(e)}
    try:
        d, v = bcb_sgs(13522)[-1]
        out["ipca_12m"] = {"nombre": "IPCA acumulado 12 meses", "valor": v, "fecha": d, "fuente": "BCB SGS 13522"}
    except Exception as e:
        out["ipca_12m"] = {"nombre": "IPCA acumulado 12 meses", "error": str(e)}
    try:
        url = "https://www.tesourodireto.com.br/json/br/com/b3/tesourodireto/service/api/treasurybondsinfo.json"
        r = requests.get(url, timeout=25, headers={"User-Agent": "Mozilla/5.0"})
        r.raise_for_status()
        bonos = r.json()["response"]["TrsrBdTradgList"]
        titulos = []
        for b in bonos:
            t = b["TrsrBd"]
            nm = t["nm"]
            if "IPCA+" in nm and "Juros" not in nm and "Renda" not in nm and "Educa" not in nm:
                titulos.append({"nombre": nm, "vencimiento": t["mtrtyDt"][:10], "tasa_compra": f(t.get("anulInvstmtRate")),
                                "tasa_venta": f(t.get("anulRedRate")), "precio_compra": f(t.get("untrInvstmtVal")),
                                "precio_venta": f(t.get("untrRedVal"))})
        titulos.sort(key=lambda x: x["vencimiento"])
        out["tesouro_ipca"] = {"titulos": titulos, "fuente": "Tesouro Direto (treasurybondsinfo.json)"}
        for t in titulos:
            if t["vencimiento"].startswith("2045"):
                out["ipca_2045"] = {"nombre": "Tesouro IPCA+ 2045 (tasa de compra)", "valor": t["tasa_compra"], "fuente": "Tesouro Direto"}
    except Exception as e:
        out["tesouro_ipca"] = {"error": str(e)}
    return out


# ---------------------------------------------------------------------------
# 4. Núcleo de calidad (con caché semanal de fundamentales)
# ---------------------------------------------------------------------------
def cargar_cache() -> dict:
    p = DATA / "fundamentals.json"
    return json.loads(p.read_text()) if p.exists() else {}


def guardar_cache(c: dict):
    (DATA / "fundamentals.json").write_text(json.dumps(c, ensure_ascii=False))


def refrescar_fundamentales(tickers_yf: list[str], cache: dict, rapido: bool) -> dict:
    if rapido:
        return cache
    hoy = HOY.isoformat()
    limite = (HOY - dt.timedelta(days=CFG["fund_dias_validez"])).isoformat()
    pend = [t for t in tickers_yf if t not in cache or cache[t].get("fecha", "") < limite]
    pend.sort(key=lambda t: cache.get(t, {}).get("fecha", ""))  # primero los nunca bajados / más viejos
    pend = pend[:CFG["fund_max_por_corrida"]]
    print(f"  Fundamentales: {len(pend)} por refrescar de {len(tickers_yf)} (caché válida {CFG['fund_dias_validez']} días)")
    for i, t in enumerate(pend, 1):
        fnd = S.fundamentales(t)
        if "error" not in fnd:
            fnd["fecha"] = hoy
            cache[t] = {k: (f(v) if isinstance(v, (int, float)) else v) for k, v in fnd.items()}
        if i % 25 == 0:
            print(f"    {i}/{len(pend)}")
            guardar_cache(cache)
        time.sleep(CFG["fund_pausa_s"])
    guardar_cache(cache)
    return cache


def es_solida(fnd: dict, pais: str) -> tuple[bool, list[str]]:
    cfg = S.CONFIG[pais]
    motivos = []
    cap = fnd.get("cap_mercado") or 0
    if cap < cfg["cap_minima"]:
        motivos.append("tamaño")
    roe = fnd.get("roe")
    if roe is None or roe < CFG["nucleo_roe_min"]:
        motivos.append("ROE")
    cu = fnd.get("crecimiento_utilidades")
    if cu is not None and cu < CFG["nucleo_utilidades_min"]:
        motivos.append("utilidades")
    fin = fnd.get("sector") in S.SECTORES_FINANCIEROS
    dne = fnd.get("deuda_neta_ebitda")
    if not fin and dne is not None and dne > CFG["nucleo_deuda_ebitda_max"]:
        motivos.append("deuda")
    fcf = fnd.get("flujo_caja_libre")
    if not fin and fcf is not None and fcf < 0:
        motivos.append("caja")
    return (len(motivos) == 0, motivos)


def nucleo_y_alertas(pais: str, cache: dict, rapido: bool) -> dict:
    cfg = S.CONFIG[pais]
    print(f"\n=== {cfg['nombre']} ===")
    uni = S.universo_us() if pais == "US" else S.universo_br()
    uni["ticker_yf"] = uni["ticker"] + cfg["sufijo"]
    px = descargar(uni["ticker_yf"].tolist() + [cfg["indice"]], S.CONFIG["historial_dias"])
    if px.empty or cfg["indice"] not in px:
        return {"error": "sin precios"}
    idx = px[cfg["indice"]]

    cache = refrescar_fundamentales(uni["ticker_yf"].tolist(), cache, rapido)

    # --- métricas de precio para todo el universo
    filas = []
    for _, u in uni.iterrows():
        t = u["ticker_yf"]
        if t not in px:
            continue
        m = S.metricas_precio(px[t], idx)
        if m is None:
            continue
        s = px[t].dropna()
        m.update({
            "ticker": u["ticker"], "ticker_yf": t,
            "ret_1d": ret(s, 1), "ret_5d": ret(s, 5),
            "max_20d": f(s.iloc[-20:].max()), "min_20d": f(s.iloc[-20:].min()), "max_60d": f(s.iloc[-60:].max()),
            "dias_desde_min_20d": int(len(s) - 1 - int(np.argmin(s.iloc[-20:].values)) - (len(s) - 20)),
        })
        fnd = cache.get(t, {})
        m.update({k: fnd.get(k) for k in ("nombre", "sector", "industria", "cap_mercado", "roe", "margen_operativo",
                                          "deuda_neta_ebitda", "flujo_caja_libre", "pe_actual", "pe_futuro",
                                          "dividend_yield", "crecimiento_ingresos", "crecimiento_utilidades",
                                          "precio_objetivo_analistas", "n_analistas", "recomendacion")})
        m["nombre"] = m["nombre"] or u.get("nombre") or ""
        m["sector"] = m["sector"] or u.get("sector") or ""
        m["fund_fecha"] = fnd.get("fecha")
        m["solida"], m["motivos_no_solida"] = es_solida(fnd, pais) if fnd else (False, ["sin fundamentales"])
        filas.append(m)
    df = pd.DataFrame(filas)
    print(f"  {len(df)} acciones con precios; {int(df['solida'].sum())} pasan el filtro de solidez")

    # --- núcleo de calidad: sólidas, ordenadas por tamaño
    nucleo = df[df["solida"]].sort_values("cap_mercado", ascending=False).head(CFG["nucleo_n"][pais]).copy()

    # --- alertas sobre el núcleo
    def alerta_susto(r):
        return (r["ret_5d"] is not None and r["ret_5d"] <= CFG["susto_ret_5d"]) or \
               (r["ret_1d"] is not None and r["ret_1d"] <= CFG["susto_ret_1d"])

    def alerta_rebote(r):
        if not r["min_20d"] or not r["max_60d"]:
            return False
        desde_min = r["precio"] / r["min_20d"] - 1
        caida_previa = r["min_20d"] / r["max_60d"] - 1
        return desde_min >= CFG["rebote_desde_min"] and caida_previa <= CFG["rebote_caida_previa"]

    nucleo["alerta_susto"] = nucleo.apply(alerta_susto, axis=1)
    nucleo["alerta_rebote"] = nucleo.apply(alerta_rebote, axis=1)
    nucleo["desde_min_20d"] = nucleo.apply(lambda r: f(r["precio"] / r["min_20d"] - 1) if r["min_20d"] else None, axis=1)
    nucleo["desde_max_60d"] = nucleo.apply(lambda r: f(r["precio"] / r["max_60d"] - 1) if r["max_60d"] else None, axis=1)

    # --- oferta profunda: screener sobre todo el universo con fundamentales de caché
    cand = df[(df["drawdown_52s"] <= S.CONFIG["drawdown_minimo"]) &
              (df["drawdown_relativo"] <= S.CONFIG["drawdown_relativo_minimo"])].copy()
    cand = cand[cand["cap_mercado"].isna() | (cand["cap_mercado"] >= cfg["cap_minima"])]
    if not cand.empty:
        sc = cand.apply(lambda r: S.puntaje(r.to_dict(), pais), axis=1, result_type="expand")
        cand = pd.concat([cand, sc], axis=1)
        cand["alertas"] = cand.apply(lambda r: S.alertas(r.to_dict(), pais), axis=1)
        cand["n_alertas"] = cand["alertas"].apply(len)
        cand = cand.sort_values("puntaje", ascending=False)
    oferta = cand[(cand["puntaje"] >= CFG["oferta_puntaje_min"]) & (cand["n_alertas"] <= CFG["oferta_alertas_max"])] if not cand.empty else cand

    print(f"  Núcleo: {len(nucleo)} · susto: {int(nucleo['alerta_susto'].sum())} · rebote: {int(nucleo['alerta_rebote'].sum())} · "
          f"screener: {len(cand)} candidatas, {len(oferta)} ofertas profundas")

    def limpiar(d: pd.DataFrame, cols) -> list[dict]:
        regs = []
        for _, r in d.iterrows():
            o = {}
            for c in cols:
                if c not in r:
                    continue
                v = r[c]
                if isinstance(v, (list, tuple)):
                    o[c] = list(v)
                elif isinstance(v, (bool, np.bool_)):
                    o[c] = bool(v)
                elif isinstance(v, (int, float, np.integer, np.floating)):
                    o[c] = f(v)
                elif isinstance(v, (dt.date, pd.Timestamp)):
                    o[c] = str(v)[:10]
                else:
                    o[c] = v
            o["serie_1a"] = [round(x, 2) for x in r["serie_1a"][::4]] + [round(r["serie_1a"][-1], 2)]
            regs.append(o)
        return regs

    cols_base = ["ticker", "ticker_yf", "nombre", "sector", "precio", "ret_1d", "ret_5d", "ret_1m", "ret_1a",
                 "drawdown_52s", "drawdown_relativo", "desde_min_20d", "desde_max_60d", "sin_nuevo_minimo", "sobre_sma50",
                 "cap_mercado", "roe", "margen_operativo", "deuda_neta_ebitda", "pe_actual", "pe_futuro", "dividend_yield",
                 "crecimiento_ingresos", "crecimiento_utilidades", "precio_objetivo_analistas", "n_analistas",
                 "recomendacion", "fund_fecha", "alerta_susto", "alerta_rebote"]
    cols_scr = cols_base + ["p_caida", "p_relativa", "p_estabiliza", "p_calidad", "p_valoracion", "p_alertas", "puntaje", "alertas"]

    return {
        "indice_vs_max": f(idx.iloc[-1] / idx.iloc[-252:].max() - 1),
        "n_universo": int(len(df)), "n_solidas": int(df["solida"].sum()),
        "nucleo": limpiar(nucleo, cols_base),
        "screener": limpiar(cand.head(25), cols_scr) if not cand.empty else [],
        "oferta_profunda": limpiar(oferta, cols_scr) if not oferta.empty else [],
        "excluidas_motivos": df[~df["solida"]]["motivos_no_solida"].explode().value_counts().to_dict(),
    }


# ---------------------------------------------------------------------------
# 5. Historial diario
# ---------------------------------------------------------------------------
def guardar_historial(fx: dict, ind: dict, tas: dict):
    p = DATA / "history.csv"
    fila = {"fecha": HOY.isoformat()}
    for k in ("USDBRL", "USDCOP", "BRLCOP"):
        fila[k] = fx.get(k, {}).get("valor")
    for k in ("IBOV", "SPX", "COLCAP", "VIX"):
        fila[k] = ind.get(k, {}).get("valor")
    fila["selic"] = tas.get("selic_meta", {}).get("valor")
    fila["ipca_2045"] = tas.get("ipca_2045", {}).get("valor")
    df = pd.read_csv(p) if p.exists() else pd.DataFrame()
    df = df[df["fecha"] != fila["fecha"]] if not df.empty else df
    df = pd.concat([df, pd.DataFrame([fila])], ignore_index=True)
    df.to_csv(p, index=False)


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rapido", action="store_true")
    ap.add_argument("--country", choices=["BR", "US", "ALL"], default="ALL")
    args = ap.parse_args()

    t0 = time.time()
    fx = tipos_de_cambio()
    ind = indices()
    tas = tasas()
    cache = cargar_cache()
    paises = ["BR", "US"] if args.country == "ALL" else [args.country]
    mercados = {p: nucleo_y_alertas(p, cache, args.rapido) for p in paises}
    guardar_historial(fx, ind, tas)

    data = {
        "generado": dt.datetime.now(dt.timezone.utc).isoformat(timespec="minutes"),
        "generado_brt": (dt.datetime.now(dt.timezone.utc) - dt.timedelta(hours=3)).strftime("%d/%m/%Y %H:%M"),
        "config": CFG,
        "config_screener": {k: v for k, v in S.CONFIG.items() if not isinstance(v, dict)},
        "fx": fx, "indices": ind, "tasas": tas, "mercados": mercados,
        "aviso": "Información para decidir, no asesoría financiera certificada ni recomendación de compra o venta.",
    }
    (DOCS / "data.json").write_text(json.dumps(data, ensure_ascii=False, default=str))

    plantilla = (BASE / "plantilla.html").read_text(encoding="utf-8")
    html = plantilla.replace("/*__DATA__*/null", json.dumps(data, ensure_ascii=False, default=str))
    (DOCS / "index.html").write_text(html, encoding="utf-8")
    print(f"\nListo en {time.time() - t0:.0f} s → docs/index.html")


if __name__ == "__main__":
    main()
