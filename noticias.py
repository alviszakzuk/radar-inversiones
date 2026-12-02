"""
Contexto de noticias y hechos oficiales para las empresas que la herramienta destaca.

Para cada ticker seleccionado reúne:
  - titulares recientes (Yahoo Finance, vía yfinance)
  - comunicados oficiales: fatos relevantes / comunicados ao mercado (CVM, Brasil) o formularios 8-K (SEC, USA)
  - próximo resultado trimestral (calendario de Yahoo)
  - último dividendo (para detectar caídas por fecha ex-dividendo)
  - enlaces de búsqueda listos (Google News, Status Invest / Finviz, CVM / SEC)

Cada fuente falla por separado: si una no responde, las demás siguen.
"""
from __future__ import annotations

import datetime as dt
import io
import re
import time
import unicodedata
import zipfile

import pandas as pd
import requests
import yfinance as yf

HOY = dt.date.today()
DIAS_COMUNICADOS = 15      # ventana para fatos relevantes / 8-K
DIAS_EXDIV = 12            # ventana para marcar "ex-dividendo reciente"
MAX_TITULARES = 6
UA = {"User-Agent": "radar-inversiones alviszakzuk@users.noreply.github.com", "Accept-Encoding": "gzip, deflate"}
UA_SEC = {"User-Agent": "radar-inversiones alviszakzuk@users.noreply.github.com", "Accept-Encoding": "gzip, deflate", "Host": "www.sec.gov"}
DIAS_TITULARES = 30

CATEGORIAS_CVM = ("Fato Relevante", "Comunicado ao Mercado", "Aviso aos Acionistas")
FORMULARIOS_SEC = ("8-K", "8-K/A", "10-Q", "10-K", "6-K")


# ---------------------------------------------------------------------------
# utilidades
# ---------------------------------------------------------------------------
def _norm(s: str) -> str:
    s = unicodedata.normalize("NFKD", str(s or "")).encode("ascii", "ignore").decode().upper()
    s = re.sub(r"\b(S\.?A\.?|SA|LTDA|HOLDING|HOLDINGS|PARTICIPACOES|PART|CIA|COMPANHIA|ON|PN|UNT|N1|N2|NM|INC|CORP|CORPORATION|CO|PLC|LTD|THE|CLASS [ABC]|GROUP)\b", " ", s)
    s = re.sub(r"[^A-Z0-9 ]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


GENERICAS = {"BANCO", "ENERGIA", "ENERGETICA", "INVESTIMENTOS", "SEGUROS", "SEGURIDADE", "BRASIL", "NACIONAL", "RENT", "CAR"}


def _palabras_clave(nombre: str) -> list[str]:
    """Hasta 3 palabras significativas del nombre; todas deben aparecer en el nombre registrado en la CVM."""
    return [w for w in _norm(nombre).split() if len(w) >= 3][:3]


def _fecha(x) -> str | None:
    try:
        if x is None:
            return None
        if isinstance(x, (int, float)):
            return dt.datetime.utcfromtimestamp(float(x)).date().isoformat()
        return pd.Timestamp(x).date().isoformat()
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Yahoo: titulares, calendario, dividendos
# ---------------------------------------------------------------------------
def yahoo_contexto(ticker_yf: str, precio: float | None) -> dict:
    out = {"titulares": [], "proximo_resultado": None, "ex_dividendo": None}
    try:
        tk = yf.Ticker(ticker_yf)
    except Exception as e:
        out["error_yahoo"] = str(e)
        return out
    # titulares (yfinance cambió el formato en 2025: items con clave "content")
    try:
        for it in (tk.news or [])[:MAX_TITULARES * 2]:
            c = it.get("content") or it
            titulo = c.get("title")
            if not titulo:
                continue
            url = (c.get("canonicalUrl") or {}).get("url") or (c.get("clickThroughUrl") or {}).get("url") or it.get("link")
            fuente = (c.get("provider") or {}).get("displayName") or it.get("publisher") or ""
            fecha = c.get("pubDate") or c.get("displayTime") or it.get("providerPublishTime")
            f_ = _fecha(fecha)
            if f_ and (HOY - dt.date.fromisoformat(f_)).days > DIAS_TITULARES:
                continue  # Yahoo a veces devuelve notas viejas o de otra empresa
            out["titulares"].append({"titulo": titulo, "fuente": fuente, "fecha": f_, "url": url})
            if len(out["titulares"]) >= MAX_TITULARES:
                break
    except Exception as e:
        out["error_titulares"] = str(e)
    # próximo resultado
    try:
        cal = tk.calendar
        fechas = None
        if isinstance(cal, dict):
            fechas = cal.get("Earnings Date")
        elif isinstance(cal, pd.DataFrame) and not cal.empty:
            fechas = cal.loc["Earnings Date"].tolist() if "Earnings Date" in cal.index else None
        if fechas:
            fechas = [f for f in (fechas if isinstance(fechas, (list, tuple)) else [fechas]) if f is not None]
            if fechas:
                out["proximo_resultado"] = _fecha(min(fechas))
    except Exception:
        pass
    # último dividendo / ex-dividendo reciente
    try:
        div = tk.dividends
        if div is not None and len(div):
            f_ult = pd.Timestamp(div.index[-1]).tz_localize(None).date()
            v_ult = float(div.iloc[-1])
            dias = (HOY - f_ult).days
            out["ultimo_dividendo"] = {"fecha": f_ult.isoformat(), "valor": v_ult, "pct": (v_ult / precio) if precio else None}
            if 0 <= dias <= DIAS_EXDIV:
                out["ex_dividendo"] = out["ultimo_dividendo"]
    except Exception:
        pass
    return out


# ---------------------------------------------------------------------------
# CVM (Brasil): documentos IPE del año en curso (y el anterior en enero)
# ---------------------------------------------------------------------------
_CVM_CACHE: pd.DataFrame | None = None


def cvm_documentos() -> pd.DataFrame:
    global _CVM_CACHE
    if _CVM_CACHE is not None:
        return _CVM_CACHE
    frames = []
    anios = [HOY.year] + ([HOY.year - 1] if HOY.month == 1 else [])
    for a in anios:
        url = f"https://dados.cvm.gov.br/dados/CIA_ABERTA/DOC/IPE/DADOS/ipe_cia_aberta_{a}.zip"
        r = requests.get(url, timeout=60, headers=UA)
        r.raise_for_status()
        with zipfile.ZipFile(io.BytesIO(r.content)) as z:
            nombre = [n for n in z.namelist() if n.lower().endswith(".csv")][0]
            df = pd.read_csv(z.open(nombre), sep=";", encoding="latin-1", dtype=str, on_bad_lines="skip")
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    cols = {c.lower(): c for c in df.columns}

    def col(*opciones):
        for o in opciones:
            if o.lower() in cols:
                return cols[o.lower()]
        return None

    c_nome, c_cat, c_asu, c_dt, c_link, c_tipo = (col("Nome_Companhia"), col("Categoria"), col("Assunto"),
                                                    col("Data_Entrega", "Data_Referencia"), col("Link_Download"), col("Tipo"))
    df = df.rename(columns={c_nome: "nome", c_cat: "categoria", c_asu: "assunto", c_dt: "data", c_link: "link"})
    if c_tipo:
        df = df.rename(columns={c_tipo: "tipo"})
    df["data"] = pd.to_datetime(df["data"], errors="coerce").dt.date
    df = df[df["categoria"].isin(CATEGORIAS_CVM)]
    df = df[df["data"] >= HOY - dt.timedelta(days=DIAS_COMUNICADOS)]
    df["nome_norm"] = df["nome"].map(_norm)
    _CVM_CACHE = df
    return df


def cvm_para_empresa(nombre_empresa: str) -> list[dict]:
    df = cvm_documentos()
    claves = _palabras_clave(nombre_empresa)
    if not claves or df.empty:
        return []
    if len(claves) == 1 and claves[0] in GENERICAS:
        return []  # "BANCO" solo no identifica a nadie
    mask = pd.Series(True, index=df.index)
    for w in claves:
        mask &= df["nome_norm"].str.contains(r"\b" + re.escape(w) + r"\b", regex=True)
    if not mask.any() and len(claves) >= 2:  # tolerancia: las dos primeras palabras
        mask = pd.Series(True, index=df.index)
        for w in claves[:2]:
            mask &= df["nome_norm"].str.contains(r"\b" + re.escape(w) + r"\b", regex=True)
        if claves[0] in GENERICAS and claves[1] in GENERICAS:
            return []
    sel = df[mask].sort_values("data", ascending=False).head(6)
    return [{"tipo": f"CVM · {r['categoria']}" + (f" · {r['tipo']}" if isinstance(r.get("tipo"), str) and r.get("tipo").strip() else ""), "fecha": r["data"].isoformat() if r["data"] else None,
             "asunto": (r.get("assunto") if isinstance(r.get("assunto"), str) else "")[:160],
             "url": r.get("link") if isinstance(r.get("link"), str) else None, "empresa": r["nome"]} for _, r in sel.iterrows()]


# ---------------------------------------------------------------------------
# SEC (USA): formularios recientes por CIK
# ---------------------------------------------------------------------------
_SEC_MAP: dict | None = None


def sec_mapa() -> dict:
    global _SEC_MAP
    if _SEC_MAP is None:
        r = requests.get("https://www.sec.gov/files/company_tickers.json", timeout=30, headers=UA_SEC)
        r.raise_for_status()
        _SEC_MAP = {v["ticker"].upper(): int(v["cik_str"]) for v in r.json().values()}
    return _SEC_MAP


def sec_para_empresa(ticker: str) -> list[dict]:
    """Primero vía Yahoo (republica los filings de EDGAR; no bloquea servidores de nube); si falla, EDGAR directo."""
    try:
        fl = yf.Ticker(ticker).sec_filings or []
        out = []
        lim = HOY - dt.timedelta(days=DIAS_COMUNICADOS)
        for x in fl:
            tipo = str(x.get("type") or "")
            if tipo not in FORMULARIOS_SEC:
                continue
            f = _fecha(x.get("date") or x.get("epochDate"))
            if not f or dt.date.fromisoformat(f) < lim:
                continue
            out.append({"tipo": f"SEC · {tipo}", "fecha": f, "asunto": str(x.get("title") or "")[:160], "url": x.get("edgarUrl")})
        if fl:  # Yahoo respondió (aunque no haya filings recientes): no hace falta ir a EDGAR
            return out[:6]
    except Exception:
        pass
    return sec_edgar_para_empresa(ticker)


def sec_edgar_para_empresa(ticker: str) -> list[dict]:
    mapa = sec_mapa()
    cik = mapa.get(ticker.upper().replace("-", "")) or mapa.get(ticker.upper().replace("-", "."))
    if cik is None:
        return []
    r = requests.get(f"https://data.sec.gov/submissions/CIK{cik:010d}.json", timeout=30, headers={**UA_SEC, "Host": "data.sec.gov"})
    r.raise_for_status()
    rec = r.json().get("filings", {}).get("recent", {})
    out = []
    lim = HOY - dt.timedelta(days=DIAS_COMUNICADOS)
    for form, fecha, acc, doc, items in zip(rec.get("form", []), rec.get("filingDate", []), rec.get("accessionNumber", []),
                                            rec.get("primaryDocument", []), rec.get("items", [""] * len(rec.get("form", [])))):
        if form not in FORMULARIOS_SEC:
            continue
        f = dt.date.fromisoformat(fecha)
        if f < lim:
            continue
        url = f"https://www.sec.gov/Archives/edgar/data/{cik}/{acc.replace('-', '')}/{doc}"
        out.append({"tipo": f"SEC · {form}", "fecha": fecha, "asunto": f"Items {items}" if items else "", "url": url})
    time.sleep(0.15)  # SEC: máximo 10 peticiones por segundo
    return out[:6]


# ---------------------------------------------------------------------------
# enlaces
# ---------------------------------------------------------------------------
def enlaces(ticker: str, nombre: str, pais: str) -> dict:
    q = requests.utils.quote(f"{nombre or ticker} {ticker}")
    out = {"Google News": f"https://news.google.com/search?q={q}&hl={'pt-BR' if pais == 'BR' else 'en-US'}",
           "Yahoo Finance": f"https://finance.yahoo.com/quote/{ticker + '.SA' if pais == 'BR' else ticker}/news"}
    if pais == "BR":
        out["Status Invest"] = f"https://statusinvest.com.br/acoes/{ticker.lower()}"
        out["CVM (buscar documentos)"] = "https://www.rad.cvm.gov.br/ENET/frmConsultaExternaCVM.aspx"
    else:
        out["Finviz"] = f"https://finviz.com/quote.ashx?t={ticker}"
        out["SEC EDGAR"] = f"https://www.sec.gov/cgi-bin/browse-edgar?action=getcompany&company=&CIK={ticker}&type=8-K&owner=include&count=10"
    return out


# ---------------------------------------------------------------------------
# orquestador
# ---------------------------------------------------------------------------
def contexto_para(filas: list[dict], pais: str, max_n: int = 40) -> dict:
    """filas: dicts con ticker, ticker_yf, nombre, precio. Devuelve {ticker: contexto}."""
    out = {}
    estado = {"yahoo": 0, "comunicados": 0, "error_fuente_oficial": None}
    vistos = set()
    for r in filas:
        t = r["ticker"]
        if t in vistos or len(vistos) >= max_n:
            continue
        vistos.add(t)
        ctx = yahoo_contexto(r["ticker_yf"], r.get("precio"))
        if ctx.get("titulares"):
            estado["yahoo"] += 1
        try:
            ctx["comunicados"] = cvm_para_empresa(r.get("nombre") or t) if pais == "BR" else sec_para_empresa(t)
            estado["comunicados"] += len(ctx["comunicados"])
        except Exception as e:
            ctx["comunicados"] = []
            estado["error_fuente_oficial"] = str(e)[:200]
        ctx["enlaces"] = enlaces(t, r.get("nombre") or "", pais)
        out[t] = ctx
        time.sleep(0.2)
    print(f"  Noticias {pais}: {len(out)} empresas · con titulares {estado['yahoo']} · comunicados oficiales {estado['comunicados']}"
          + (f" · fuente oficial con error: {estado['error_fuente_oficial']}" if estado["error_fuente_oficial"] else ""))
    return {"por_ticker": out, "estado": estado, "fuente_oficial": "CVM — documentos IPE (fatos relevantes, comunicados ao mercado, avisos aos acionistas)" if pais == "BR"
            else "SEC EDGAR — formularios 8-K, 10-Q, 10-K (vía Yahoo Finance; respaldo EDGAR directo)", "ventana_dias": DIAS_COMUNICADOS}
