# Radar de inversiones — Brasil · USA · Colombia

Página diaria con tipos de cambio (BRL/COP, USD/BRL, USD/COP), estado de los mercados, tasas
brasileñas, un **núcleo de calidad** (las empresas más grandes y sólidas de cada país) y tres
alertas sobre ese núcleo para el sleeve táctico:

| Alerta | Qué detecta | Para qué sirve |
|---|---|---|
| **Susto de corto plazo** | Cayó ≥ 8% en 5 días hábiles o ≥ 5% en un día | Entrada tipo "BTG": caída por noticia en empresa robusta |
| **Oferta profunda** | Screener: ≥ 25% bajo el máximo de 52 semanas, peor que el índice, grande y rentable, ≤ 1 alerta de *value trap* | Entrada en caídas largas ya estabilizadas |
| **Rebote en curso** | Subió ≥ 6% desde el mínimo de 20 días tras una caída ≥ 8% | Salida: el movimiento esperado ya está ocurriendo |

Más un registro de operaciones que se guarda solo en el navegador del dispositivo (no en este repositorio).

**No es asesoría financiera.** Produce información para decidir, no órdenes de compra o venta.

## Cómo funciona

- `radar.py` corre de lunes a viernes a las 20:10 (Brasilia) vía GitHub Actions (`.github/workflows/radar.yml`),
  y también a mano desde la pestaña *Actions → Radar diario → Run workflow*.
- Escribe `docs/index.html` y `docs/data.json`, que GitHub Pages publica.
- `data/fundamentals.json` es una caché de fundamentales (se refrescan cada 7 días, hasta 160 empresas por corrida).
- `data/history.csv` acumula una fila por día con cambio, índices y tasas.
- `screener.py` contiene el screener "calidad en oferta" y las funciones compartidas.

## Fuentes

- Precios y fundamentales: Yahoo Finance (librería `yfinance`).
- Selic meta e IPCA 12 meses: Banco Central do Brasil, series SGS 432 y 13522.
- Tesouro IPCA+: Tesouro Direto (`treasurybondsinfo.json`).
- Universo: carteira teórica del Ibovespa (B3, con lista de respaldo en `data/`) y constituyentes del S&P 500.

## Ajustes

Los umbrales están en `CFG` (inicio de `radar.py`) y en `CONFIG` (inicio de `screener.py`), comentados.

## Activar la página (una sola vez)

Settings → Pages → *Build and deployment* → Source: **Deploy from a branch** → Branch: `main`, carpeta `/docs` → Save.
La dirección queda como `https://<usuario>.github.io/radar-inversiones/`.
