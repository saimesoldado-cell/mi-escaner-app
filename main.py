import json
import os
import urllib.request
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ACTIVOS = [
    "BTC/USDT", "ETH/USDT", "SOL/USDT", "XRP/USDT",
    "BNB/USDT", "ADA/USDT", "LINK/USDT", "LTC/USDT"
]
HISTORIAL_FILE = "historial_operaciones.json"

def obtener_velas_cerradas(par, intervalo="5m", limite=300):
    ahora_utc = pd.Timestamp.now(tz="UTC")
    corte = ahora_utc.floor("5min" if intervalo == "5m" else "1min")
    try:
        symbol = par.replace("/", "")
        url = f"https://data-api.binance.vision/api/v3/klines?symbol={symbol}&interval={intervalo}&limit={limite}"
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=8) as resp:
            raw = json.loads(resp.read().decode("utf-8"))
        filas = [[int(k[0]), float(k[1]), float(k[2]), float(k[3]), float(k[4]), float(k[5])] for k in raw]
        fuente = "Binance Vision"
    except Exception:
        par_alt = par.replace("/USDT", "USD").replace("/", "")
        min_k = 5 if intervalo == "5m" else 1
        url = f"https://api.kraken.com/0/public/OHLC?pair={par_alt}&interval={min_k}"
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=8) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        result = data.get("result", {})
        clave = next((k for k in result.keys() if k != "last"), None)
        filas = [[int(r[0]) * 1000, float(r[1]), float(r[2]), float(r[3]), float(r[4]), float(r[6])] for r in result[clave]][-limite:]
        fuente = "Kraken"

    df = pd.DataFrame(filas, columns=["timestamp", "open", "high", "low", "close", "volume"])
    df = df.drop_duplicates(subset=["timestamp"]).sort_values("timestamp")
    df["dt_utc"] = pd.to_datetime(df["timestamp"], unit="ms", utc=True)
    df = df[df["dt_utc"] < corte].set_index("dt_utc")
    return df[["open", "high", "low", "close", "volume"]].astype(float), fuente

def evaluar_par_5m(par, umbral_min=60.0):
    df, fuente = obtener_velas_cerradas(par, "5m", 300)
    d = df.copy()
    rango = (d["high"] - d["low"]).replace(0, np.nan)
    cuerpo = d["close"] - d["open"]
    cuerpo_abs = cuerpo.abs()
    mecha_sup = d["high"] - d[["open", "close"]].max(axis=1)
    mecha_inf = d[["open", "close"]].min(axis=1) - d["low"]

    d["ema8"] = d["close"].ewm(span=8, adjust=False).mean()
    d["ema25"] = d["close"].ewm(span=25, adjust=False).mean()
    d["dist_ema8_pct"] = (d["close"] - d["ema8"]) / d["close"] * 100.0
    d["tend_ema_pct"] = (d["ema8"] - d["ema25"]) / d["close"] * 100.0
    res_20 = d["high"].shift(1).rolling(20).max()
    sop_20 = d["low"].shift(1).rolling(20).min()
    d["pos_rango_sr"] = (d["close"] - sop_20) / (res_20 - sop_20).replace(0, np.nan)

    d["vol_rel"] = d["volume"] / d["volume"].rolling(20).mean().replace(0, np.nan)

    min_14 = d["low"].rolling(14).min()
    max_14 = d["high"].rolling(14).max()
    d["stoch_k"] = ((d["close"] - min_14) / (max_14 - min_14).replace(0, np.nan)) * 100.0
    d["stoch_d"] = d["stoch_k"].rolling(3).mean()
    d["stoch_spread"] = d["stoch_k"] - d["stoch_d"]

    d["cuerpo_rel"] = cuerpo / rango
    d["rechazo_sup"] = mecha_sup / rango
    d["rechazo_inf"] = mecha_inf / rango
    prev_cuerpo = (d["close"].shift(1) - d["open"].shift(1)).abs()
    env_alc = ((cuerpo > 0) & (d["close"].shift(1) < d["open"].shift(1)) & (cuerpo_abs > prev_cuerpo) & (d["close"] > d["open"].shift(1))).astype(float)
    env_baj = ((cuerpo < 0) & (d["close"].shift(1) > d["open"].shift(1)) & (cuerpo_abs > prev_cuerpo) & (d["close"] < d["open"].shift(1))).astype(float)
    d["envolvente_neta"] = env_alc - env_baj

    d["target_up"] = (d["close"].shift(-1) > d["close"]).astype(float)
    d.loc[d.index[-1], "target_up"] = np.nan

    cols = [
        "dist_ema8_pct", "tend_ema_pct", "pos_rango_sr",
        "vol_rel", "stoch_k", "stoch_d", "stoch_spread",
        "cuerpo_rel", "rechazo_sup", "rechazo_inf", "envolvente_neta"
    ]
    train = d.iloc[:-1].dropna(subset=cols + ["target_up"]).iloc[-200:]
    ult = d.iloc[-1]
    if len(train) < 60 or ult[cols].isna().any():
        return None

    modelo = make_pipeline(StandardScaler(), LogisticRegression(C=0.25, max_iter=500))
    modelo.fit(train[cols], train["target_up"].astype(int))
    p_up = float(modelo.predict_proba(ult[cols].to_frame().T)[0, 1]) * 100.0
    p_down = 100.0 - p_up

    direccion = "ARRIBA" if p_up >= p_down else "ABAJO"
    prob = round(max(p_up, p_down), 1)

    notas = [f"Vol {ult['vol_rel']:.2f}x", f"Stoch {ult['stoch_k']:.0f}/{ult['stoch_d']:.0f}"]
    if ult["rechazo_inf"] >= 0.45:
        notas.append("Rechazo inf.")
    elif ult["rechazo_sup"] >= 0.45:
        notas.append("Rechazo sup.")
    if ult["envolvente_neta"] > 0:
        notas.append("Envolvente alc.")
    elif ult["envolvente_neta"] < 0:
        notas.append("Envolvente baj.")

    return {
        "activo": par,
        "fuente": fuente,
        "direccion": direccion,
        "prob_pct": prob,
        "cumple_umbral": bool(prob >= umbral_min),
        "precio": float(ult["close"]),
        "vela_utc": str(df.index[-1]),
        "lectura": " | ".join(notas),
    }

def leer_hist():
    if not os.path.exists(HISTORIAL_FILE):
        return []
    with open(HISTORIAL_FILE, "r", encoding="utf-8") as f:
        return json.load(f)

def guardar_hist(data):
    with open(HISTORIAL_FILE, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)

app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

class EscaneoReq(BaseModel):
    umbral: float = 60.0

class RegistrarReq(BaseModel):
    activo: str
    direccion: str
    prob_pct: float
    precio: float
    lectura: str = ""

class ResultadoReq(BaseModel):
    resultado: str

@app.get("/api/ping")
def api_ping():
    return {"ok": True, "hora_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")}

@app.post("/api/buscar")
def api_buscar(req: EscaneoReq):
    items = []
    errores = []
    for par in ACTIVOS:
        try:
            r = evaluar_par_5m(par, req.umbral)
            if r:
                items.append(r)
        except Exception as e:
            errores.append(f"{par}: {e}")
    items.sort(key=lambda x: x["prob_pct"], reverse=True)
    mejor = items[0] if items else None
    aptos = [x for x in items if x["prob_pct"] >= req.umbral]
    return {"mejor": mejor, "aptos": aptos, "ranking": items, "errores": errores}

@app.post("/api/registrar")
def api_registrar(req: RegistrarReq):
    data = leer_hist()
    op = {
        "id": len(data) + 1,
        "fecha_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
        "activo": req.activo,
        "direccion": req.direccion,
        "prob_pct": req.prob_pct,
        "precio": req.precio,
        "lectura": req.lectura,
        "resultado": "PENDIENTE",
    }
    data.append(op)
    guardar_hist(data)
    return {"ok": True, "operacion": op}

@app.post("/api/resultado")
def api_resultado(req: ResultadoReq):
    res = req.resultado.strip().upper()
    if res not in ("GANADA", "PERDIDA"):
        return {"ok": False, "error": "Resultado inválido"}
    data = leer_hist()
    if not data:
        return {"ok": False, "error": "Sin operaciones registradas"}
    objetivo = next((x for x in reversed(data) if x.get("resultado") == "PENDIENTE"), data[-1])
    objetivo["resultado"] = res
    guardar_hist(data)
    return {"ok": True, "operacion": objetivo}

@app.get("/api/resumen")
def api_resumen(umbral: float = 60.0):
    data = leer_hist()
    cerradas = [x for x in data if x.get("resultado") in ("GANADA", "PERDIDA")]
    total = len(cerradas)
    ganadas = sum(1 for x in cerradas if x["resultado"] == "GANADA")
    wr = round((ganadas / total) * 100.0, 1) if total > 0 else None
    sugerido = umbral
    if total >= 10 and wr is not None and wr < 55.0:
        sugerido = min(75.0, umbral + 3.0)
    return {
        "total_cerradas": total,
        "ganadas": ganadas,
        "perdidas": total - ganadas,
        "win_rate_real": wr,
        "umbral_sugerido": sugerido,
    }

@app.get("/", response_class=HTMLResponse)
def home():
    return """
    <!doctype html><html lang="es"><head>
    <meta name="viewport" content="width=device-width,initial-scale=1">
    <title>Mi App de Señales</title>
    <style>
      body{font-family:system-ui,sans-serif;background:#0b1120;color:#f1f5f9;margin:0;padding:14px}
      .box{background:#1e293b;border-radius:14px;padding:14px;margin-bottom:12px}
      h2{margin:0 0 8px 0;font-size:18px}
      select,button{width:100%;padding:13px;border-radius:10px;border:0;font-size:15px;font-weight:700;margin-top:8px}
      select{background:#0f172a;color:#fff;border:1px solid #334155}
      .btn-ping{background:#0ea5e9;color:#fff}
      .btn-scan{background:#2563eb;color:#fff}
      .btn-save{background:#475569;color:#fff}
      .btn-win{background:#16a34a;color:#fff}
      .btn-loss{background:#dc2626;color:#fff}
      .grid2{display:grid;grid-template-columns:1fr 1fr;gap:8px}
      .stat{font-size:22px;font-weight:800;color:#38bdf8}
      pre{background:#0f172a;padding:10px;border-radius:10px;white-space:pre-wrap;font-size:12px;overflow:auto}
    </style></head><body>
      <div class="box">
        <h2>1. Buscador de Señal (5m)</h2>
        <button class="btn-ping" id="btnPing" onclick="ping()">PROBAR CONEXIÓN</button>
        <label>Umbral mínimo:</label>
        <select id="umbral">
          <option value="60" selected>60% o más</option>
          <option value="70">70% o más</option>
          <option value="80">80% o más</option>
          <option value="90">90% o más</option>
        </select>
        <button class="btn-scan" id="btnBuscar" onclick="buscar()">BUSCAR SEÑAL</button>
        <div id="senalCard" style="margin-top:10px">Pulsa PROBAR CONEXIÓN o BUSCAR SEÑAL.</div>
        <button class="btn-save" onclick="registrar()">TOMAR / GUARDAR ESTA SEÑAL</button>
      </div>
      <div class="box">
        <h2>2. Resultado de la Operación</h2>
        <div class="grid2">
          <button class="btn-win" onclick="marcar('GANADA')">GANADA</button>
          <button class="btn-loss" onclick="marcar('PERDIDA')">PERDIDA</button>
        </div>
        <div style="margin-top:12px">Win Rate Real: <span class="stat" id="wr">--%</span></div>
        <div id="detalleHist" style="font-size:13px;color:#cbd5e1;margin-top:4px">Sin operaciones cerradas aún.</div>
      </div>
      <div class="box">
        <h2>Ranking / Registro</h2>
        <pre id="log">Listo.</pre>
      </div>
      <script>
        let ultimaSenal = null;

        async function ping(){
          const card = document.getElementById('senalCard');
          card.innerHTML = 'Probando conexión con el servidor...';
          try {
            const r = await fetch('/api/ping');
            if(!r.ok) throw new Error('HTTP ' + r.status);
            const d = await r.json();
            card.innerHTML = '<b>CONEXIÓN OK</b> — Hora servidor UTC: ' + d.hora_utc;
          } catch(e) {
            card.innerHTML = '<b>ERROR DE CONEXIÓN:</b> ' + e;
          }
        }

        async function buscar(){
          const btn = document.getElementById('btnBuscar');
          const card = document.getElementById('senalCard');
          const umbral = parseFloat(document.getElementById('umbral').value);
          btn.disabled = true;
          btn.textContent = 'ESCANEANDO...';
          card.innerHTML = 'Escaneando mercados... espera unos segundos.';
          try {
            const r = await fetch('/api/buscar',{
              method:'POST',
              headers:{'Content-Type':'application/json'},
              body:JSON.stringify({umbral})
            });
            if(!r.ok) throw new Error('HTTP ' + r.status);
            const data = await r.json();
            if(!data.mejor){
              card.innerHTML = 'No se obtuvieron datos de mercado.';
              document.getElementById('log').textContent = JSON.stringify(data.errores || [], null, 2);
              return;
            }
            ultimaSenal = data.mejor;
            const badge = data.mejor.cumple_umbral ? 'CUMPLE UMBRAL' : 'POR DEBAJO DEL UMBRAL';
            card.innerHTML =
              `<b>${data.mejor.activo}</b> → <b>${data.mejor.direccion}</b> (${data.mejor.prob_pct}%) [${badge}]<br>` +
              `Precio: ${data.mejor.precio} | ${data.mejor.lectura}`;
            document.getElementById('log').textContent = JSON.stringify(data.ranking, null, 2);
          } catch(e) {
            card.innerHTML = '<b>ERROR AL BUSCAR:</b> ' + e;
            document.getElementById('log').textContent = String(e);
          } finally {
            btn.disabled = false;
            btn.textContent = 'BUSCAR SEÑAL';
          }
        }

        async function registrar(){
          if(!ultimaSenal){ alert('Primero busca una señal.'); return; }
          try {
            const r = await fetch('/api/registrar',{
              method:'POST',headers:{'Content-Type':'application/json'},
              body:JSON.stringify({
                activo: ultimaSenal.activo, direccion: ultimaSenal.direccion,
                prob_pct: ultimaSenal.prob_pct, precio: ultimaSenal.precio, lectura: ultimaSenal.lectura
              })
            });
            const d = await r.json();
            document.getElementById('log').textContent = 'Guardada:\n' + JSON.stringify(d.operacion, null, 2);
          } catch(e) {
            document.getElementById('log').textContent = 'Error al guardar: ' + e;
          }
        }

        async function marcar(resultado){
          try {
            const r = await fetch('/api/resultado',{
              method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({resultado})
            });
            const d = await r.json();
            document.getElementById('log').textContent = JSON.stringify(d, null, 2);
            await actualizarResumen();
          } catch(e) {
            document.getElementById('log').textContent = 'Error al marcar resultado: ' + e;
          }
        }

        async function actualizarResumen(){
          try {
            const umbral = parseFloat(document.getElementById('umbral').value);
            const r = await fetch('/api/resumen?umbral=' + umbral);
            const s = await r.json();
            document.getElementById('wr').textContent = (s.win_rate_real !== null) ? (s.win_rate_real + '%') : '--%';
            document.getElementById('detalleHist').textContent =
              `Cerradas: ${s.total_cerradas} (G: ${s.ganadas} / P: ${s.perdidas}) | Umbral sugerido: ${s.umbral_sugerido}%`;
          } catch(e) {}
        }

        actualizarResumen();
      </script>
    </body></html>
    """
