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
import noticias as N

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
    "nucleo_trayectoria_min": 0.0,      # precio de hoy ≥ precio de hace 3 años (sostenida en el tiempo)
    "nucleo_margen_min": 0.0,           # margen operativo positivo (genera utilidades); bancos exentos
    # Oportunidades (Top 10)
    "oport_n": 10,
    "oport_ret_5d": -0.05,              # bajada repentina: ≤ -5% en 5 días hábiles, o...
    "oport_ret_1m": -0.08,              # ...≤ -8% en un mes, o...
    "oport_dd_52s": -0.15,              # ...≥ 15% bajo el máximo de 52 semanas y ≥ 10 pts peor que el índice
    "oport_dd_rel": -0.10,
    "oport_puntaje_min": 40,
    "estable_percentil": 0.50,          # estable = volatilidad 1 año por debajo de este percentil de su mercado (0.50 = mediana)
    # Noticias
    "noticias_max": 40,                 # empresas por país con contexto de noticias por corrida
    # Alertas
    "susto_ret_5d": -0.08,              # caída ≥ 8% en 5 días hábiles
    "susto_ret_1d": -0.05,              # o ≥ 5% en un día
    "rebote_desde_min": 0.07,           # subió ≥ 7% desde el mínimo de 20 días
    "rebote_caida_previa": -0.12,       # ...después de haber caído ≥ 12% desde el máximo de 60 días
    "rebote_min_reciente_dias": 15,     # ...y ese mínimo ocurrió en los últimos 15 días hábiles
    "oferta_puntaje_min": 45,
    "oferta_alertas_max": 1,
    # Caché de fundamentales
    "fund_dias_validez": 7,
    "fund_max_por_corrida": 320,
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
def trm_oficial() -> pd.Series:
    """TRM (USD/COP) certificada por la Superfinanciera, publicada en datos.gov.co (conjunto 32sa-8pi3)."""
    url = "https://www.datos.gov.co/resource/32sa-8pi3.json?$select=valor,vigenciadesde&$order=vigenciadesde%20DESC&$limit=600"
    r = requests.get(url, timeout=25)
    r.raise_for_status()
    js = r.json()
    s = pd.Series({pd.Timestamp(x["vigenciadesde"][:10]): float(x["valor"]) for x in js}).sort_index()
    return s[~s.index.duplicated(keep="last")]


def tipos_de_cambio() -> dict:
    print("Tipos de cambio...")
    px = descargar(["BRL=X", "COP=X"], "2y")
    out = {"fuente": "USD/BRL: Yahoo Finance (BRL=X). USD/COP: TRM oficial (Superfinanciera vía datos.gov.co; respaldo Yahoo COP=X). BRL/COP calculado como USD/COP ÷ USD/BRL del mismo día."}
    if px.empty or "BRL=X" not in px:
        out["error"] = "sin datos de USD/BRL"
        return out
    usdbrl = px["BRL=X"].dropna()
    usdbrl.index = usdbrl.index.tz_localize(None).normalize()
    try:
        usdcop = trm_oficial()
        fuente_cop = "TRM oficial (datos.gov.co)"
    except Exception as e:
        print(f"  TRM no disponible ({e}); uso Yahoo COP=X")
        usdcop = px["COP=X"].dropna() if "COP=X" in px else pd.Series(dtype=float)
        usdcop.index = usdcop.index.tz_localize(None).normalize()
        fuente_cop = "Yahoo Finance (COP=X)"
    out["USDBRL"] = {"nombre": "Dólar → Real", "unidad": "R$ por US$", "fuente": "Yahoo Finance (BRL=X)", **resumen_serie(usdbrl)}
    if not usdcop.empty:
        out["USDCOP"] = {"nombre": "Dólar → Peso colombiano", "unidad": "COP por US$", "fuente": fuente_cop, **resumen_serie(usdcop)}
        # alinear: TRM del día (o la última conocida) sobre las fechas del dólar/real
        cop_al = usdcop.reindex(usdbrl.index, method="ffill")
        brlcop = (cop_al / usdbrl).dropna()
        out["BRLCOP"] = {"nombre": "Real → Peso colombiano", "unidad": "COP por R$", "fuente": f"calculado: {fuente_cop} ÷ USD/BRL", **resumen_serie(brlcop)}
    else:
        out["USDCOP"] = {"nombre": "Dólar → Peso colombiano", "error": "sin datos"}
        out["BRLCOP"] = {"nombre": "Real → Peso colombiano", "error": "sin datos de USD/COP"}
    return out


# ---------------------------------------------------------------------------
# 2. Índices
# ---------------------------------------------------------------------------
INDICES = [
    ("IBOV", "Ibovespa", ["^BVSP"]),
    ("SPX", "S&P 500", ["^GSPC"]),
    ("COLCAP", "COLCAP (vía ETF ICOLCAP si el índice no está)", ["^COLCAP", "COLCAP.CL", "ICOLCAP.CL"]),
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
# 2b. Cripto (sección aparte: sin fundamentales, solo precio)
# ---------------------------------------------------------------------------
CRIPTO = [("BTC", "Bitcoin", "BTC-USD", "US$"), ("BTCBRL", "Bitcoin en reales", "BTC-BRL", "R$"), ("ETH", "Ethereum", "ETH-USD", "US$")]
CFG_CRIPTO = {"susto_5d": -0.15, "susto_1d": -0.08, "dias_piso": 3, "tope_portafolio": 0.03}


def cripto() -> dict:
    """Bitcoin y Ethereum: caída, rango anual y señal de piso. Cotizan 7 días: la corrida de lunes a viernes ve el último cierre diario."""
    print("Cripto...")
    px = descargar([t for _, _, t, _ in CRIPTO], "2y")
    out = {"config": CFG_CRIPTO, "activos": {}, "fuente": "Yahoo Finance (BTC-USD, BTC-BRL, ETH-USD), cierre diario UTC",
           "aviso": "Naturaleza distinta a las acciones: no hay utilidades ni balance, así que no se puede distinguir un 'susto' de un cambio real. Solo precio."}
    if px.empty:
        out["error"] = "sin datos"
        return out
    for clave, nombre, t, mon in CRIPTO:
        if t not in px or px[t].dropna().shape[0] < 60:
            out["activos"][clave] = {"nombre": nombre, "error": "sin datos"}
            continue
        s = px[t].dropna()
        r = resumen_serie(s)
        v20 = s.iloc[-20:]
        i_min = int(np.argmin(v20.values))
        dias_desde_min = 19 - i_min
        min20 = float(v20.min())
        max60 = float(s.iloc[-60:].max())
        r.update({
            "nombre": nombre, "moneda": mon, "ticker": t,
            "vs_max_60d": f(s.iloc[-1] / max60 - 1), "desde_min_20d": f(s.iloc[-1] / min20 - 1), "dias_desde_min_20d": dias_desde_min,
            "vol_1a": f(np.log(s.iloc[-252:]).diff().dropna().std() * np.sqrt(252)),
            "susto": bool((r.get("ret_5d") or 0) <= CFG_CRIPTO["susto_5d"] or (r.get("ret_1d") or 0) <= CFG_CRIPTO["susto_1d"]),
            "piso": bool(dias_desde_min >= CFG_CRIPTO["dias_piso"] and s.iloc[-1] > min20),
            "max_hist": f(s.max()), "vs_max_hist": f(s.iloc[-1] / s.max() - 1),
        })
        out["activos"][clave] = r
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
    except Exception as e1:
        try:  # respaldo: acumular los últimos 12 IPCA mensuales (SGS 433)
            m = bcb_sgs(433, 12)
            acum = 1.0
            for _, v in m:
                acum *= 1 + v / 100
            out["ipca_12m"] = {"nombre": "IPCA acumulado 12 meses", "valor": round((acum - 1) * 100, 2), "fecha": m[-1][0],
                               "fuente": "calculado a partir de BCB SGS 433 (12 variaciones mensuales)"}
        except Exception as e2:
            out["ipca_12m"] = {"nombre": "IPCA acumulado 12 meses", "error": f"{e1} / {e2}"}
    try:
        out.update(tesouro_transparente())
    except Exception as e:
        out["tesouro_ipca"] = {"error": str(e)}
    return out


def tesouro_transparente() -> dict:
    """Precios y tasas diarias del Tesouro Direto (Tesouro Transparente, CSV oficial)."""
    url = ("https://www.tesourotransparente.gov.br/ckan/dataset/df56aa42-484a-4a59-8184-7676580c81e3/"
           "resource/796d2059-14e9-44e3-80c9-2d9e30b405c1/download/PrecoTaxaTesouroDireto.csv")
    df = pd.read_csv(url, sep=";", decimal=",", encoding="latin-1", dtype=str)
    df.columns = [c.strip() for c in df.columns]
    df = df[df["Tipo Titulo"].str.strip() == "Tesouro IPCA+"].copy()
    df["base"] = pd.to_datetime(df["Data Base"], dayfirst=True)
    df["venc"] = pd.to_datetime(df["Data Vencimento"], dayfirst=True)
    ult = df["base"].max()
    df = df[df["base"] == ult].sort_values("venc")
    num = lambda c: df[c].str.replace(",", ".").astype(float)
    titulos = [{"nombre": f"Tesouro IPCA+ {v.year}", "vencimiento": v.date().isoformat(), "tasa_compra": tc, "tasa_venta": tv,
                "precio_compra": pc, "precio_venta": pv}
               for v, tc, tv, pc, pv in zip(df["venc"], num("Taxa Compra Manha"), num("Taxa Venda Manha"), num("PU Compra Manha"), num("PU Venda Manha"))]
    out = {"tesouro_ipca": {"titulos": titulos, "fecha": ult.date().isoformat(), "fuente": "Tesouro Transparente (PrecoTaxaTesouroDireto.csv), tasas de la mañana"}}
    for t in titulos:
        if t["vencimiento"].startswith("2045"):
            out["ipca_2045"] = {"nombre": "Tesouro IPCA+ 2045 (tasa de compra, IPCA + %)", "valor": t["tasa_compra"], "fecha": ult.date().isoformat(), "fuente": "Tesouro Transparente"}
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


def es_solida(fnd: dict, pais: str, m: dict | None = None) -> tuple[bool, list[str]]:
    """Reglas de solidez. Devuelve (pasa, motivos por los que no pasa)."""
    cfg = S.CONFIG[pais]
    motivos = []
    if m is not None and m.get("ret_3a") is not None and m["ret_3a"] < CFG["nucleo_trayectoria_min"]:
        motivos.append("trayectoria 3 años")
    mo = fnd.get("margen_operativo")
    if fnd.get("sector") not in S.SECTORES_FINANCIEROS and mo is not None and mo <= CFG["nucleo_margen_min"]:
        motivos.append("margen")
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


def clip(x, lo=0.0, hi=1.0):
    return max(lo, min(hi, x))


def reglas(pais: str) -> list[dict]:
    """Las reglas de inversión tal como las aplica el código, para mostrarlas en la página."""
    cfg = S.CONFIG[pais]
    mon = cfg["moneda"]
    return [
        {"regla": "Empresa sólida y grande", "como": f"Capitalización de mercado ≥ {cfg['cap_minima'] / 1e9:,.0f} mil millones {mon}; deuda neta/EBITDA ≤ {CFG['nucleo_deuda_ebitda_max']:.0f} y flujo de caja libre ≥ 0 (bancos y aseguradoras exentos de estas dos)."},
        {"regla": "Genera utilidades", "como": f"ROE ≥ {CFG['nucleo_roe_min']:.0%}, margen operativo positivo y utilidades trimestrales que no caigan más de {abs(CFG['nucleo_utilidades_min']):.0%} interanual."},
        {"regla": "Sostenida en el tiempo", "como": "Precio de hoy no inferior al de hace 3 años (la acción ha creado valor en el ciclo largo, no solo en el último rally)."},
        {"regla": "Bajada repentina", "como": f"Cayó ≥ {abs(CFG['oport_ret_5d']):.0%} en 5 días hábiles, o ≥ {abs(CFG['oport_ret_1m']):.0%} en un mes, o está ≥ {abs(CFG['oport_dd_52s']):.0%} bajo su máximo de 52 semanas y ≥ {abs(CFG['oport_dd_rel']):.0%} peor que su índice."},
        {"regla": "Estabilidad (regla opcional)", "como": f"Volatilidad del último año por debajo del percentil {CFG['estable_percentil']:.0%} de su mercado (mediana = se mueve menos que la mitad de sus pares). El Top se muestra dos veces: con esta regla (perfil 'banco robusto que se asustó') y sin ella (incluye empresas que venían subiendo mucho y acaban de bajar)."},
        {"regla": "Sin señales de deterioro", "como": "Se restan puntos por cada alerta de value trap: ROE bajo, deuda alta, caja negativa, ingresos o utilidades cayendo, nuevos mínimos, −50% en 12 meses."},
        {"regla": "Lo que la herramienta NO hace", "como": "No lee noticias ni resultados: antes de entrar hay que confirmar que la caída es un susto y no un cambio en el negocio. Y no es asesoría financiera."},
    ]


def oportunidades(sol: pd.DataFrame, pais: str) -> pd.DataFrame:
    """Puntúa 0–100 las empresas sólidas con bajada repentina. Devuelve ordenadas de mayor a menor."""
    if sol.empty:
        return sol
    cfg = S.CONFIG[pais]
    g = lambda r, k: r.get(k) if r.get(k) is not None and not (isinstance(r.get(k), float) and math.isnan(r.get(k))) else None
    filas = []
    for _, r0 in sol.iterrows():
        r = r0.to_dict()
        r5, r1m, dd, ddr = g(r, "ret_5d") or 0, g(r, "ret_1m") or 0, g(r, "drawdown_52s") or 0, g(r, "drawdown_relativo") or 0
        bajada = (r5 <= CFG["oport_ret_5d"]) or (r1m <= CFG["oport_ret_1m"]) or (dd <= CFG["oport_dd_52s"] and ddr <= CFG["oport_dd_rel"])
        if not bajada:
            continue
        razones = []
        # Calidad (0–40)
        cap = g(r, "cap_mercado") or 0
        q = 10 * clip((cap - cfg["cap_minima"]) / (cfg["cap_grande"] - cfg["cap_minima"]))
        roe = g(r, "roe") or 0
        q += 10 * clip((roe - 0.10) / 0.20)
        cu = g(r, "crecimiento_utilidades")
        q += 10 * clip(((cu if cu is not None else 0) + 0.20) / 0.40)
        r3 = g(r, "ret_3a")
        q += 10 * clip((r3 if r3 is not None else 0) / 0.50)
        razones.append(f"ROE {roe:.0%}")
        vol, vc = g(r, "vol_1a"), g(r, "vol_corte")
        if vol is not None and vc is not None:
            razones.append(f"volatilidad {vol:.0%} ({'estable' if r.get('estable') else 'volátil'}; mediana {vc:.0%})")
        if cu is not None:
            razones.append(f"utilidades {cu:+.0%} interanual")
        if r3 is not None:
            razones.append(f"{r3:+.0%} en 3 años")
        # Caída (0–35)
        c = 10 * clip((-r5 - 0.05) / 0.10) + 10 * clip((-r1m - 0.05) / 0.15) + 15 * clip((-ddr - 0.05) / 0.25)
        if r5 <= CFG["oport_ret_5d"]:
            razones.append(f"{r5:+.0%} en 5 días")
        if r1m <= CFG["oport_ret_1m"]:
            razones.append(f"{r1m:+.0%} en 1 mes")
        razones.append(f"{dd:+.0%} vs máx 52s ({ddr:+.0%} vs índice)")
        # Estabilización (0–15)
        e = 7 * bool(r.get("sin_nuevo_minimo")) + 4 * bool(r.get("sobre_sma50")) + 4 * ((g(r, "ret_1d") or 0) > 0)
        # Valoración (0–10)
        v = 0.0
        pa, pf = g(r, "pe_actual"), g(r, "pe_futuro")
        if pa and pf and 0 < pf < pa:
            v += 4
            razones.append(f"P/E {pa:.0f} → {pf:.0f} esperado")
        obj, px_ = g(r, "precio_objetivo_analistas"), g(r, "precio")
        if obj and px_ and (g(r, "n_analistas") or 0) >= 5:
            up = obj / px_ - 1
            v += 6 * clip(up / 0.30)
            razones.append(f"analistas: {up:+.0%} hasta su objetivo")
        # Alertas
        al = S.alertas(r, pais)
        pa_ = -min(30, 6 * len(al))
        total = round(max(0.0, q + c + e + v + pa_), 1)
        r.update({"o_calidad": round(q, 1), "o_caida": round(c, 1), "o_estabiliza": round(e, 1), "o_valoracion": round(v, 1),
                  "o_alertas": pa_, "oportunidad": total, "razones": razones, "alertas": al})
        filas.append(r)
    if not filas:
        return pd.DataFrame()
    out = pd.DataFrame(filas)
    out = out[out["oportunidad"] >= CFG["oport_puntaje_min"]]
    return out.sort_values("oportunidad", ascending=False).reset_index(drop=True)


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
            "dias_desde_min_20d": int(19 - int(np.argmin(s.iloc[-20:].values))),
            "ret_3a": ret(s, 756) if len(s) > 756 else (ret(s, len(s) - 1) if len(s) > 500 else None),
            "vol_1a": f(np.log(s.iloc[-252:]).diff().dropna().std() * np.sqrt(252)) if len(s) > 60 else None,
            "anios_datos": round(len(s) / 252, 1),
        })
        fnd = cache.get(t, {})
        m.update({k: fnd.get(k) for k in ("nombre", "sector", "industria", "cap_mercado", "roe", "margen_operativo",
                                          "deuda_neta_ebitda", "flujo_caja_libre", "pe_actual", "pe_futuro",
                                          "dividend_yield", "crecimiento_ingresos", "crecimiento_utilidades",
                                          "precio_objetivo_analistas", "n_analistas", "recomendacion")})
        m["nombre"] = m["nombre"] or u.get("nombre") or ""
        m["sector"] = m["sector"] or u.get("sector") or ""
        m["fund_fecha"] = fnd.get("fecha")
        m["solida"], m["motivos_no_solida"] = es_solida(fnd, pais, m) if fnd else (False, ["sin fundamentales"])
        filas.append(m)
    df = pd.DataFrame(filas)
    vol_corte = float(df["vol_1a"].dropna().quantile(CFG["estable_percentil"])) if df["vol_1a"].notna().any() else None
    df["vol_corte"] = vol_corte
    df["estable"] = df["vol_1a"].notna() & (df["vol_1a"] <= (vol_corte if vol_corte is not None else np.inf))
    print(f"  {len(df)} acciones con precios; {int(df['solida'].sum())} pasan el filtro de solidez; "
          f"corte de volatilidad (estable) {vol_corte:.0%}" if vol_corte else "")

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
        return (desde_min >= CFG["rebote_desde_min"] and caida_previa <= CFG["rebote_caida_previa"]
                and r["dias_desde_min_20d"] <= CFG["rebote_min_reciente_dias"])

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
    # oferta profunda solo con fundamentales conocidos (sin ellos no se puede descartar un value trap)
    oferta = cand[(cand["puntaje"] >= CFG["oferta_puntaje_min"]) & (cand["n_alertas"] <= CFG["oferta_alertas_max"])
                  & cand["cap_mercado"].notna() & cand["roe"].notna()] if not cand.empty else cand

    # --- Top oportunidades: sólidas (todas, no solo el núcleo) con bajada repentina, puntuadas
    oport = oportunidades(df[df["solida"]].copy(), pais)

    print(f"  Núcleo: {len(nucleo)} · susto: {int(nucleo['alerta_susto'].sum())} · rebote: {int(nucleo['alerta_rebote'].sum())} · "
          f"screener: {len(cand)} candidatas, {len(oferta)} ofertas profundas · oportunidades: {len(oport)}")

    # --- contexto de noticias y hechos oficiales para lo destacado (Top, sustos, ofertas profundas)
    destacadas = []
    for d_ in (oport.head(CFG["oport_n"]) if not oport.empty else pd.DataFrame(),
               nucleo[nucleo["alerta_susto"]], oferta if not oferta.empty else pd.DataFrame()):
        for _, r in d_.iterrows():
            destacadas.append({"ticker": r["ticker"], "ticker_yf": r["ticker_yf"], "nombre": r.get("nombre"), "precio": r.get("precio")})
    try:
        noticias = N.contexto_para(destacadas, pais, max_n=CFG["noticias_max"]) if not rapido else {"por_ticker": {}, "estado": {}}
    except Exception as e:
        print(f"  Noticias {pais}: error general ({e})")
        noticias = {"por_ticker": {}, "estado": {"error": str(e)[:200]}}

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
    cols_oport = cols_base + ["ret_3a", "vol_1a", "vol_corte", "estable", "o_calidad", "o_caida", "o_estabiliza", "o_valoracion", "o_alertas", "oportunidad", "razones", "alertas"]
    cols_scr = cols_base + ["p_caida", "p_relativa", "p_estabiliza", "p_calidad", "p_valoracion", "p_alertas", "puntaje", "alertas"]

    return {
        "indice_vs_max": f(idx.iloc[-1] / idx.iloc[-252:].max() - 1),
        "n_universo": int(len(df)), "n_solidas": int(df["solida"].sum()),
        "nucleo": limpiar(nucleo, cols_base),
        "screener": limpiar(cand.head(25), cols_scr) if not cand.empty else [],
        "oferta_profunda": limpiar(oferta, cols_scr) if not oferta.empty else [],
        "excluidas_motivos": df[~df["solida"]]["motivos_no_solida"].explode().value_counts().to_dict(),
        "oportunidades": limpiar(oport.head(CFG["oport_n"]), cols_oport) if not oport.empty else [],
        "n_oportunidades": int(len(oport)),
        "oportunidades_estables": limpiar(oport[oport["estable"]].head(CFG["oport_n"]), cols_oport) if not oport.empty else [],
        "n_oportunidades_estables": int(oport["estable"].sum()) if not oport.empty else 0,
        "vol_corte": vol_corte,
        "reglas": reglas(pais),
        "noticias": noticias,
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
    try:
        cri = cripto()
    except Exception as e:
        cri = {"error": str(e)}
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
        "fx": fx, "indices": ind, "tasas": tas, "cripto": cri, "mercados": mercados,
        "aviso": "Información para decidir, no asesoría financiera certificada ni recomendación de compra o venta.",
    }
    (DOCS / "data.json").write_text(json.dumps(data, ensure_ascii=False, default=str))

    plantilla = (BASE / "plantilla.html").read_text(encoding="utf-8")
    html = plantilla.replace("/*__DATA__*/null", json.dumps(data, ensure_ascii=False, default=str))
    (DOCS / "index.html").write_text(html, encoding="utf-8")
    print(f"\nListo en {time.time() - t0:.0f} s → docs/index.html")


if __name__ == "__main__":
    main()
