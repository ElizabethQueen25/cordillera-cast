"""
Qasa · Alerta de heladas a 3 km para la sierra de Áncash (Cordillera Blanca).
("qasa" = helada en quechua)

Flujo:  GFS actual (Open-Meteo, gfs_forecast.py)
     -> modelo de downscaling (modelo.py + models/modelo.pt, los MISMOS pesos de Kaggle)
     -> mapas de 3 km de T, HR y viento
     -> riesgo de helada por comunidad y por noche, con probabilidad
     -> mensaje listo para WhatsApp/radio + mapa + tabla

Uso:
    python app/qasa.py                         # pronóstico actual (72 h) -> app/salidas/
    python app/qasa.py --demo                  # sin internet: GFS oficial de test.npz (jul–ago 2024)
    python app/qasa.py --desde 2026-07-01 --hasta 2026-07-03
    python app/qasa.py --comunidad Recuay      # además imprime el mensaje de esa comunidad
    python app/qasa.py --umbral 2              # umbral de daño del cultivo (°C a 2 m)
"""
import argparse
import os
import re
import unicodedata
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from modelo import Qasa, dewpoint_c, hour_of_day, to_hours

APP = Path(__file__).resolve().parent
RAIZ = APP.parent
PESOS = Path(os.environ.get("QASA_PESOS", RAIZ / "models" / "modelo.pt"))
STATIC = Path(os.environ.get("QASA_STATIC", RAIZ / "data" / "static.npz"))
TEST = Path(os.environ.get("QASA_TEST", RAIZ / "data" / "test.npz"))
SALIDAS = APP / "salidas"
UTC_OFFSET = -5                              # hora de Perú

NIVELES = {   # semáforo del producto
    "rojo": ("🟥", "Helada probable"),
    "naranja": ("🟧", "Posible helada"),
    "amarillo": ("🟨", "Frío dañino para cultivos sensibles"),
    "verde": ("🟩", "Sin riesgo de helada"),
}
ORDEN = {"rojo": 0, "naranja": 1, "amarillo": 2, "verde": 3}


# ---------------------------------------------------------------------------------------------
# 1. Datos de entrada
# ---------------------------------------------------------------------------------------------
def cargar_modelo(device=None):
    if not STATIC.exists():
        raise FileNotFoundError(f"No encuentro {STATIC}. Baja la data de Kaggle a data/ (ver README).")
    if not PESOS.exists():
        raise FileNotFoundError(f"No encuentro {PESOS}. Corre train/submission_notebook.ipynb para generarlos.")
    static = dict(np.load(STATIC))
    return Qasa.load(PESOS, static, device=device or "cpu"), static


def obtener_gfs(horas=72, desde=None, hasta=None, demo=False, demo_inicio=None):
    """Devuelve (X, times, fuente, n_ctx). X (N, 17, 13, 4) en el formato de la competencia.

    El WRF que imita el modelo arranca cada día a las 00 UTC desde el GFS, y el modelo usa el GFS de esa
    hora y de hasta 6 h antes. Por eso se descargan horas de contexto antes del periodo que se muestra:
    las primeras n_ctx horas solo alimentan al modelo y se descartan después (ver `pronostico`)."""
    if demo:
        d = np.load(TEST)
        X, t = d["X"].astype(np.float32), d["times"].astype(str)
        if demo_inicio is None:      # la ventana que contiene la madrugada más fría del GFS
            i_frio = int(np.argmin(X[..., 1].mean((1, 2))))
            i0 = max(0, i_frio - 30)
        else:
            i0 = int(np.searchsorted(t, demo_inicio))
        ini = max(0, i0 - 3)
        dia0 = int(np.where(np.char.startswith(t, t[ini][:8]))[0][0])     # 00 UTC del primer día
        ctx = max(0, dia0 - 6)
        sel = slice(ctx, min(len(t), i0 + horas + 3))
        return (X[sel], t[sel], f"Demo sin internet: GFS oficial de test ({t[ini]}–{t[sel][-1]} UTC)",
                ini - ctx)
    from gfs_forecast import get_gfs_forecast
    if desde:
        previo = (datetime.strptime(desde, "%Y-%m-%d") - timedelta(days=1)).strftime("%Y-%m-%d")
        X, t = get_gfs_forecast(start_date=previo, end_date=hasta or desde)
        return X, t, f"GFS histórico (Open-Meteo) {desde} a {hasta or desde}", int((t < desde.replace("-", "") + "00").sum())
    ahora = datetime.now(timezone.utc).replace(tzinfo=None)
    X, t = get_gfs_forecast(forecast_hours=horas, past_hours=ahora.hour + 6,
                            cache_path=str(APP / "gfs_cache.npz"), cache_max_age_h=3.0)
    inicio = (ahora - timedelta(hours=3)).strftime("%Y%m%d%H")
    return X, t, "GFS actual (Open-Meteo)", int((t < inicio).sum())


def comunidades(static):
    """Comunidades dentro del dominio de 3 km, con su píxel más cercano."""
    df = pd.read_csv(APP / "comunidades.csv")
    lats, lons = np.asarray(static["wrf_lats"]), np.asarray(static["wrf_lons"])
    dentro = df["lat"].between(lats.min(), lats.max()) & df["lon"].between(lons.min(), lons.max())
    df = df[dentro].reset_index(drop=True)
    df["fila"] = [int(np.abs(lats - a).argmin()) for a in df["lat"]]
    df["col"] = [int(np.abs(lons - b).argmin()) for b in df["lon"]]
    df["altitud_pixel"] = [float(static["dem"][r, c]) for r, c in zip(df["fila"], df["col"])]
    return df


# ---------------------------------------------------------------------------------------------
# 2. Modelo -> campos de 3 km con incertidumbre
# ---------------------------------------------------------------------------------------------
def pronosticar(q, X, times):
    """Y (N, 70, 35, 4) físico y sigma_T (N, 70, 35) en K."""
    Y = q.predict(X, times)
    if q.sigma is not None:
        b = (hour_of_day(times) + 1) // 3 % 8
        sig = np.asarray(q.sigma)[b, ..., 1]
    else:
        sig = np.full(Y.shape[:3], 1.5, np.float32)
    return Y, sig


def suavizar_reinicio(Y, times):
    """Quita el salto del reinicio diario del WRF.

    El WRF que imita el modelo arranca cada día a las 00 UTC (7 p. m. en Perú) desde el GFS y tarda unas
    2 horas en acomodarse: en la data, el cambio de 23 a 00 UTC y de 00 a 01 UTC es de 2 a 3.5 veces el de
    otras horas. El modelo aprende ese salto (sirve para Kaggle), pero no es clima real: crearía una
    "mínima" falsa a las 7 p. m. Para el producto, las 00 y 01 UTC se interpolan entre las 23 y las 02 UTC."""
    Y = np.array(Y, copy=True)
    h = to_hours(times)
    pos = {int(x): i for i, x in enumerate(h)}
    for i in np.where(hour_of_day(times) == 0)[0]:
        x = int(h[i])
        i23, i02 = pos.get(x - 1), pos.get(x + 2)
        if i23 is None or i02 is None:            # sin las horas vecinas (borde o hueco): se deja igual
            continue
        for k, j in ((1, i), (2, pos.get(x + 1))):
            if j is not None:
                Y[j] = Y[i23] + (Y[i02] - Y[i23]) * (k / 3.0)
    return Y


def pronostico(q, horas=72, desde=None, hasta=None, demo=False):
    """GFS -> modelo -> (X, Y, sig, times, fuente), ya sin las horas que solo sirven de contexto y sin el
    salto del reinicio diario del WRF."""
    X, t, fuente, n_ctx = obtener_gfs(horas, desde, hasta, demo)
    Y, sig = pronosticar(q, X, t)
    Y = suavizar_reinicio(Y, t)
    return X[n_ctx:], Y[n_ctx:], sig[n_ctx:], t[n_ctx:], fuente


def prob_bajo(mu_c, sigma, umbral_c):
    """P(T <= umbral) con error gaussiano (sigma del error de validación del modelo)."""
    z = (umbral_c - mu_c) / np.maximum(sigma, 0.3)
    return torch.special.ndtr(torch.as_tensor(z, dtype=torch.float64)).numpy()


def fmt_prob(p):
    """Probabilidad legible: el modelo de error es aproximado, no damos 0 % ni 100 %."""
    if p >= 0.95:
        return "más de 95 %"
    if p < 0.05:
        return "menos de 5 %"
    return f"{p * 100:.0f} %"


def hora_local(t_utc):
    return datetime.strptime(str(t_utc), "%Y%m%d%H") + timedelta(hours=UTC_OFFSET)


def noche_de(t_utc):
    """Noche a la que pertenece una hora (18:00–08:59 local), etiquetada por la fecha de la tarde."""
    hl = hora_local(t_utc)
    if hl.hour >= 18:
        return hl.date()
    if hl.hour < 9:
        return (hl - timedelta(days=1)).date()
    return None


DIAS = ["lun", "mar", "mié", "jue", "vie", "sáb", "dom"]


def nombre_noche(d):
    return f"noche del {DIAS[d.weekday()]} {d.day:02d}/{d.month:02d}"


def formato_hora(dt):
    h = dt.hour % 12 or 12
    return f"{h} {'a. m.' if dt.hour < 12 else 'p. m.'}"


# ---------------------------------------------------------------------------------------------
# 3. Riesgo por comunidad y noche
# ---------------------------------------------------------------------------------------------
def riesgo(Y, sig, times, com, umbral_c=0.0, altitud_chacra=None):
    """Tabla: una fila por comunidad y noche."""
    T = Y[..., 1] - 273.15
    Td = dewpoint_c(Y[..., 1], Y[..., 0])
    ws = np.hypot(Y[..., 2], Y[..., 3])
    noches = np.array([noche_de(t) for t in times], dtype=object)
    filas = []
    for _, c in com.iterrows():
        r, k = c["fila"], c["col"]
        mu = T[:, r, k].copy()
        if altitud_chacra is not None:   # aproximación: −6.5 °C por km respecto del píxel de 3 km
            mu -= 0.0065 * (altitud_chacra - c["altitud_pixel"])
        s = sig[:, r, k]
        p0 = prob_bajo(mu, s, 0.0)
        pu = prob_bajo(mu, s, umbral_c)
        p3 = prob_bajo(mu, s, 3.0)
        for n in [x for x in dict.fromkeys(noches) if x is not None]:
            m = noches == n
            if m.sum() < 6:                       # noche incompleta en el borde del pronóstico
                continue
            ii = np.where(m)[0]
            j = ii[np.argmin(mu[ii])]
            filas.append(dict(
                comunidad=c["nombre"], provincia=c["provincia"], altitud_m=c["altitud_m"],
                actividad=c["actividad"], noche=n, tmin_c=round(float(mu[j]), 1),
                hora_min=hora_local(times[j]), p_helada=float(p0[ii].max()),
                p_umbral=float(pu[ii].max()), p_3c=float(p3[ii].max()),
                rocio_c=round(float(Td[j, r, k]), 1), hr=round(float(Y[j, r, k, 0])),
                viento_ms=round(float(ws[j, r, k]), 1), sigma=round(float(s[j]), 1)))
    df = pd.DataFrame(filas)
    if df.empty:
        return df
    df["nivel"] = [nivel(row, umbral_c) for _, row in df.iterrows()]
    df["clase_senamhi"] = [clase_senamhi(t) for t in df["tmin_c"]]
    df["tipo"] = [tipo_helada(row) for _, row in df.iterrows()]
    return df


def nivel(row, umbral_c=0.0):
    p = max(row["p_helada"], row["p_umbral"])
    if p >= 0.5:
        return "rojo"
    if p >= 0.2:
        return "naranja"
    if row["p_3c"] >= 0.5:
        return "amarillo"
    return "verde"


def clase_senamhi(tmin):
    """Intensidad según el Atlas de heladas del Perú (SENAMHI, 2005)."""
    if tmin <= -3:
        return "alta"
    if tmin <= 0:
        return "moderada"
    if tmin <= 3:
        return "baja (agronómica)"
    if tmin <= 6:
        return "muy baja (agronómica)"
    return "sin helada"


def tipo_helada(row):
    notas = []
    if row["tmin_c"] <= 3:
        notas.append("aire seco: helada negra (sin escarcha, más dañina)" if row["rocio_c"] < -2
                     else "aire húmedo: helada blanca (con escarcha)")
    if row["viento_ms"] < 1.5 and row["tmin_c"] <= 6:
        notas.append("noche en calma: el aire frío se acumula en las partes bajas")
    return "; ".join(notas)


# ---------------------------------------------------------------------------------------------
# 4. Mensajes
# ---------------------------------------------------------------------------------------------
ACCIONES = {
    "rojo": ["Riega tus chacras hoy en la tarde: el suelo húmedo guarda el calor del día.",
             "Cubre almácigos y hortalizas (plástico, paja o fitotoldo).",
             "Guarda a las crías y animales débiles en el cobertizo."],
    "naranja": ["Si puedes, riega hoy en la tarde y ten a mano coberturas.",
                "Guarda a las crías en el cobertizo."],
    "amarillo": ["Cultivos tiernos y almácigos pueden dañarse: cúbrelos si están en zona baja."],
    "verde": [],
}


def mensaje(row, fuente="GFS + IA a 3 km"):
    emo, titulo = NIVELES[row["nivel"]]
    linea = (f"{emo} *Qasa · {row['comunidad']}* ({row['altitud_m']:,} m)\n"
             f"{nombre_noche(row['noche']).capitalize()}: {titulo.lower()}")
    if row["nivel"] in ("rojo", "naranja"):
        linea += f" (probabilidad de bajar de 0 °C: {fmt_prob(row['p_helada'])})"
    linea += (f".\nMínima esperada ≈ {int(round(row['tmin_c']))} °C hacia las "
              f"{formato_hora(row['hora_min'])}")
    if row["tipo"] and row["nivel"] != "verde":
        linea += f"\n{row['tipo'][0].upper()}{row['tipo'][1:]}."
    acc = ACCIONES[row["nivel"]]
    if acc:
        linea += "\nQué hacer:\n" + "\n".join(f"• {a}" for a in acc)
    linea += f"\n_{fuente}. Reporta daños a tu agencia agraria._"
    return linea


# ---------------------------------------------------------------------------------------------
# 4b. Más decisiones con las mismas 4 variables del modelo (T, HR, U, V)
# ---------------------------------------------------------------------------------------------
def ffwi(T_c, RH, ws_ms):
    """Índice meteorológico de incendios de Fosberg (1978), de 0 a 100: humedad de equilibrio del
    combustible fino (a partir de T y HR) combinada con el viento."""
    tf = np.asarray(T_c) * 9 / 5 + 32
    h = np.clip(RH, 0, 100)
    emc = np.where(h < 10, 0.03229 + 0.281073 * h - 0.000578 * h * tf,
                   np.where(h < 50, 2.22749 + 0.160107 * h - 0.01478 * tf,
                            21.0606 + 0.005565 * h ** 2 - 0.00035 * h * tf - 0.483199 * h))
    m = np.clip(emc, 0, 30) / 30
    eta = 1 - 2 * m + 1.5 * m ** 2 - 0.5 * m ** 3
    u = np.asarray(ws_ms) * 2.23694                       # m/s -> mph
    return np.clip(eta * np.sqrt(1 + u ** 2) / 0.3002, 0, 100)


def clase_fuego(v):
    for lim, nombre in ((50, "muy alto"), (35, "alto"), (20, "moderado")):
        if v >= lim:
            return nombre
    return "bajo"


NIVEL_FUEGO = {"muy alto": "🟥", "alto": "🟧", "moderado": "🟨", "bajo": "🟩"}


def sensacion_termica(T_c, ws_ms):
    """Sensación térmica por viento (fórmula NWS / Environment Canada, válida con T ≤ 10 °C y viento
    ≥ 4.8 km/h). Fuera de ese rango devuelve la temperatura del aire."""
    T = np.asarray(T_c, float)
    v = np.asarray(ws_ms, float) * 3.6
    wc = 13.12 + 0.6215 * T - 11.37 * np.power(np.maximum(v, 0.1), 0.16) + 0.3965 * T * np.power(np.maximum(v, 0.1), 0.16)
    return np.where((T <= 10) & (v >= 4.8), np.minimum(wc, T), T)


def fumigacion(T_c, RH, ws_ms):
    """Condición por hora para aplicar fitosanitarios sin deriva ni evaporación de gotas:
    2 = buena (viento 3–15 km/h, T < 25 °C, HR ≥ 50 %), 0 = no aplicar (calma < 2 km/h, viento > 20 km/h,
    T ≥ 30 °C o HR < 40 %), 1 = regular."""
    v = np.asarray(ws_ms) * 3.6
    T, H = np.asarray(T_c), np.asarray(RH)
    buena = (v >= 3) & (v <= 15) & (T < 25) & (H >= 50)
    mala = (v < 2) | (v > 20) | (T >= 30) | (H < 40)
    return np.where(buena, 2, np.where(mala, 0, 1))


def rango_horas(horas):
    """[7, 8, 9] -> 'de 7 a 10 a. m.' (la última hora cuenta completa)."""
    if not horas:
        return ""
    a, b = horas[0], (horas[-1] + 1) % 24
    fa = formato_hora(datetime(2000, 1, 1, a)).replace(" a. m.", "").replace(" p. m.", "") \
        if (a < 12) == (b < 12) and b != 0 else formato_hora(datetime(2000, 1, 1, a))
    return f"de {fa} a {formato_hora(datetime(2000, 1, 1, b))}"


def tramo_mas_largo(mask, horas):
    best, cur = [], []
    for m, h in zip(mask, horas):
        cur = cur + [h] if m and (not cur or h == cur[-1] + 1) else ([h] if m else [])
        if len(cur) > len(best):
            best = list(cur)
    return best


def gfs_en_punto(X, static, lat, lon, var=1):
    """Valor del GFS crudo (~27 km) interpolado a un punto: lo que diría un pronóstico global."""
    glat, glon = np.asarray(static["gfs_lats"], float), np.asarray(static["gfs_lons"], float)
    fi = np.interp(lat, glat[::-1], np.arange(len(glat))[::-1])
    fj = np.interp(lon, glon, np.arange(len(glon)))
    i0, j0 = int(min(np.floor(fi), len(glat) - 2)), int(min(np.floor(fj), len(glon) - 2))
    di, dj = fi - i0, fj - j0
    A = X[:, i0, j0, var] * (1 - dj) + X[:, i0, j0 + 1, var] * dj
    B = X[:, i0 + 1, j0, var] * (1 - dj) + X[:, i0 + 1, j0 + 1, var] * dj
    return A * (1 - di) + B * di


def resumen_diario(Y, sig, X, times, com, static, umbral_c=0.0):
    """Una fila por comunidad y día: helada de esa noche, peligro de incendio, mejor ventana para
    fumigar, frío para animales y comparación con el GFS crudo."""
    hel = riesgo(Y, sig, times, com, umbral_c)
    T = Y[..., 1] - 273.15
    H = Y[..., 0]
    ws = np.hypot(Y[..., 2], Y[..., 3])
    tl = [hora_local(t) for t in times]
    dias = np.array([t.date() for t in tl])
    hora = np.array([t.hour for t in tl])
    filas = []
    for _, c in com.iterrows():
        r, k = int(c["fila"]), int(c["col"])
        fw = ffwi(T[:, r, k], H[:, r, k], ws[:, r, k])
        fu = fumigacion(T[:, r, k], H[:, r, k], ws[:, r, k])
        st_ = sensacion_termica(T[:, r, k], ws[:, r, k])
        tg = gfs_en_punto(X, static, c["lat"], c["lon"]) - 273.15
        for d in sorted(set(dias)):
            dia = (dias == d) & (hora >= 6) & (hora <= 18)
            if dia.sum() < 10:                       # día incompleto en el borde del pronóstico
                continue
            ii = np.where(dia)[0]
            hh = list(hora[ii])
            fmax = float(fw[ii].max())
            peligro = tramo_mas_largo(fw[ii] >= 35, hh)
            buena = tramo_mas_largo(fu[ii] == 2, hh)
            regular = tramo_mas_largo(fu[ii] >= 1, hh)
            noche = np.array([noche_de(t) == d for t in times])
            fila = dict(comunidad=c["nombre"], provincia=c["provincia"], altitud_m=c["altitud_m"], dia=d,
                        ffwi_max=round(fmax, 0), fuego=clase_fuego(fmax), horas_fuego=rango_horas(peligro),
                        fumigar=rango_horas(buena) if buena else "", fumigar_regular=rango_horas(regular) if not buena else "",
                        hr_min_dia=round(float(H[ii, r, k].min())), viento_max_kmh=round(float(ws[ii, r, k].max() * 3.6)))
            if noche.sum() >= 6:
                jn = np.where(noche)[0]
                j = jn[np.argmin(T[jn, r, k])]
                fila.update(sens_min=round(float(st_[jn].min()), 1), t_gfs=round(float(tg[j]), 1),
                            t_qasa=round(float(T[j, r, k]), 1))
            h = hel[(hel["comunidad"] == c["nombre"]) & (hel["noche"] == d)]
            if len(h):
                fila.update({f"hel_{a}": h.iloc[0][a] for a in ("nivel", "tmin_c", "p_helada", "hora_min", "tipo")})
            filas.append(fila)
    return pd.DataFrame(filas)


def mensaje_diario(row):
    """Un solo mensaje por comunidad y día con las 4 decisiones."""
    dl = row["dia"]
    out = [f"📍 *Qasa · {row['comunidad']}* · {DIAS[dl.weekday()]} {dl.day:02d}/{dl.month:02d}"]
    if isinstance(row.get("hel_nivel"), str):
        emo, tit = NIVELES[row["hel_nivel"]]
        tmin = int(round(row["hel_tmin_c"]))
        hora = formato_hora(row["hel_hora_min"])
        if row["hel_nivel"] in ("rojo", "naranja"):
            linea = (f"❄️ Helada esta noche: {emo} {tit.lower()} ({fmt_prob(row['hel_p_helada'])} de bajar "
                     f"de 0 °C), mínima ≈ {tmin} °C a las {hora} Riega en la tarde y cubre almácigos.")
        elif row["hel_nivel"] == "amarillo":
            linea = (f"❄️ Esta noche: {emo} mínima ≈ {tmin} °C a las {hora} Puede dañar cultivos tiernos: "
                     f"cubre almácigos.")
        else:
            linea = f"❄️ Esta noche: {emo} sin riesgo de helada (mínima ≈ {tmin} °C)."
        out.append(linea)
    f = f"🔥 Incendio: {NIVEL_FUEGO[row['fuego']]} peligro {row['fuego']}"
    if row["fuego"] in ("alto", "muy alto"):
        f += f" {row['horas_fuego']}" if row["horas_fuego"] else ""
        hr = "menos de 10 %" if row["hr_min_dia"] < 10 else f"{row['hr_min_dia']} %"
        f += f" (humedad {hr}, viento hasta {row['viento_max_kmh']} km/h). No quemes pastos ni rastrojos."
    out.append(f)
    if row["fumigar"]:
        out.append(f"💧 Fumigar: mejor {row['fumigar']} (viento suave, aire no muy seco).")
    elif row["fumigar_regular"]:
        out.append(f"💧 Fumigar: solo con cuidado {row['fumigar_regular']}; usa boquillas antideriva.")
    else:
        out.append("💧 Fumigar: hoy no se recomienda (viento, calma o aire muy seco).")
    if pd.notna(row.get("sens_min", np.nan)) and row["sens_min"] <= 0:
        out.append(f"🐑 Animales: sensación térmica de {int(round(row['sens_min']))} °C en la madrugada. "
                   "Guarda a las crías en el cobertizo.")
    out.append("_Pronóstico GFS + IA a 3 km (Qasa)._")
    return "\n".join(out)


# ---------------------------------------------------------------------------------------------
# 4c. SMS de 160 caracteres para celulares básicos (sin internet ni WhatsApp)
# ---------------------------------------------------------------------------------------------
SMS_MAX = 160


def a_gsm(s):
    """Texto en el alfabeto GSM-7 de los SMS: sin tildes, emojis ni '°'. Con un solo carácter fuera
    de ese alfabeto el SMS pasa a Unicode y su límite baja de 160 a 70 caracteres."""
    s = s.replace("°", "").replace("ñ", "\x00").replace("Ñ", "\x01")
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode()
    return re.sub(r"\s+", " ", s.replace("\x00", "ñ").replace("\x01", "Ñ")).strip()


def horas_cortas(s):
    """'de 11 a. m. a 3 p. m.' -> '11am-3pm' · 'de 7 a 10 a. m.' -> '7-10am'."""
    s = (s or "").replace(" a. m.", "am").replace(" p. m.", "pm")
    m = re.match(r"^de (.+?) a (.+)$", s)
    return f"{m.group(1)}-{m.group(2)}" if m else s


def mensaje_sms(row):
    """Las 4 decisiones del día en un SMS de máximo 160 caracteres, por orden de importancia."""
    dl = row["dia"]
    partes = [f"Qasa {row['comunidad']} {DIAS[dl.weekday()]} {dl.day:02d}/{dl.month:02d}:"]
    if isinstance(row.get("hel_nivel"), str):
        n, tmin = row["hel_nivel"], int(round(row["hel_tmin_c"]))
        hora = horas_cortas(formato_hora(row["hel_hora_min"]))
        p = fmt_prob(row["hel_p_helada"]).replace(" %", "%").replace("más de ", ">").replace("menos de ", "<")
        partes.append({"rojo": f"HELADA PROBABLE ({p}), min {tmin}C a las {hora}. Riega en la tarde y cubre almacigos.",
                       "naranja": f"POSIBLE HELADA ({p}), min {tmin}C a las {hora}. Riega en la tarde.",
                       "amarillo": f"Frio, min {tmin}C. Cubre almacigos.",
                       "verde": f"Sin helada (min {tmin}C)."}[n])
    if row["fuego"] in ("alto", "muy alto"):
        partes.append(f"Fuego {row['fuego']}: NO QUEMES" + (f" {horas_cortas(row['horas_fuego'])}." if row["horas_fuego"] else "."))
    if row["fumigar"]:
        partes.append(f"Fumiga {horas_cortas(row['fumigar'])}.")
    elif row["fumigar_regular"]:
        partes.append(f"Fumiga con cuidado {horas_cortas(row['fumigar_regular'])}.")
    else:
        partes.append("Hoy no fumigues.")
    if pd.notna(row.get("sens_min", np.nan)) and row["sens_min"] <= 0:
        partes.append("Guarda las crias.")
    sms = a_gsm(partes[0])
    for p in partes[1:]:                       # agrega por prioridad mientras quepa
        cand = a_gsm(f"{sms} {p}")
        if len(cand) <= SMS_MAX:
            sms = cand
    return sms


def figura_fuego(Y, times, static, com, dia):
    """Mapa del peligro de incendio máximo del día (Fosberg) a 3 km."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    tl = [hora_local(t) for t in times]
    m = np.array([t.date() == dia and 6 <= t.hour <= 18 for t in tl])
    T = Y[m, ..., 1] - 273.15
    F_ = ffwi(T, Y[m, ..., 0], np.hypot(Y[m, ..., 2], Y[m, ..., 3])).max(0)
    lats, lons = static["wrf_lats"], static["wrf_lons"]
    ext = [lons.min(), lons.max(), lats.min(), lats.max()]
    fig, ax = plt.subplots(figsize=(5.6, 7.4), constrained_layout=True)
    ax.imshow(sombreado(static["dem"]), origin="lower", extent=ext, cmap="gray")
    F_ = np.ma.masked_where(np.asarray(static["dem"]) > 4800, F_)        # nieve y roca: sin combustible
    im = ax.imshow(F_, origin="lower", extent=ext, cmap="YlOrRd", vmin=0, vmax=70, alpha=0.7)
    fig.colorbar(im, ax=ax, shrink=0.6, label="Índice de Fosberg (máx. del día)")
    for _, c in com.iterrows():
        ax.scatter(c["lon"], c["lat"], s=25, c="k", zorder=3)
        ax.annotate(c["nombre"], (c["lon"], c["lat"]), xytext=(3, 3), textcoords="offset points", fontsize=7)
    ax.set_title(f"Peligro de incendio · {DIAS[dia.weekday()]} {dia.day:02d}/{dia.month:02d}\n"
                 "(sin color: nieve y roca sobre 4,800 m)", fontsize=10)
    ax.set_xlabel("Longitud"); ax.set_ylabel("Latitud")
    return fig


# ---------------------------------------------------------------------------------------------
# 5. Mapas
# ---------------------------------------------------------------------------------------------
def sombreado(dem):
    gy, gx = np.gradient(dem.astype(float), 3000.0)
    s = (np.cos(np.deg2rad(45)) * np.cos(np.arctan(np.hypot(gx, gy)))
         + np.sin(np.deg2rad(45)) * np.sin(np.arctan(np.hypot(gx, gy))) * np.cos(np.deg2rad(315) - np.arctan2(-gx, gy)))
    return (s - s.min()) / (s.max() - s.min() + 1e-9)


def figura_noche(Y, sig, times, static, com, df, noche, umbral_c=0.0):
    """Mapa de probabilidad de helada y temperatura mínima para una noche."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    m = np.array([noche_de(t) == noche for t in times])
    T = Y[m, ..., 1] - 273.15
    P = prob_bajo(T, sig[m], umbral_c).max(0)
    tmin = T.min(0)
    lats, lons = static["wrf_lats"], static["wrf_lons"]
    ext = [lons.min(), lons.max(), lats.min(), lats.max()]
    fig, ax = plt.subplots(1, 2, figsize=(10, 7.4), constrained_layout=True)
    hs = sombreado(static["dem"])
    for a in ax:
        a.imshow(hs, origin="lower", extent=ext, cmap="gray", alpha=1.0)
    im0 = ax[0].imshow(np.ma.masked_less(P, 0.05), origin="lower", extent=ext, cmap="Blues", vmin=0, vmax=1, alpha=0.75)
    fig.colorbar(im0, ax=ax[0], shrink=0.6, label=f"Probabilidad de T ≤ {umbral_c:g} °C")
    im1 = ax[1].imshow(tmin, origin="lower", extent=ext, cmap="coolwarm", alpha=0.75)
    fig.colorbar(im1, ax=ax[1], shrink=0.6, label="Temperatura mínima (°C)")
    colores = {"rojo": "#d62728", "naranja": "#ff7f0e", "amarillo": "#e5c100", "verde": "#2ca02c"}
    dn = df[df["noche"] == noche].set_index("comunidad")
    for _, c in com.iterrows():
        niv = dn.loc[c["nombre"], "nivel"] if c["nombre"] in dn.index else "verde"
        for a in ax:
            a.scatter(c["lon"], c["lat"], s=40, c=colores[niv], edgecolors="k", linewidths=0.6, zorder=3)
            a.annotate(c["nombre"], (c["lon"], c["lat"]), xytext=(3, 3), textcoords="offset points", fontsize=7)
    ax[0].set_title("Probabilidad de helada")
    ax[1].set_title("Temperatura mínima a 3 km")
    for a in ax:
        a.set_xlabel("Longitud"); a.set_ylabel("Latitud")
    fig.suptitle(f"Qasa · {nombre_noche(noche)} (hora de Perú)", fontsize=13)
    return fig


def figura_comunidad(Y, sig, times, c, umbral_c=0.0, altitud_chacra=None):
    """Serie de tiempo de una comunidad: T con banda de incertidumbre, HR y viento."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    r, k = int(c["fila"]), int(c["col"])
    tl = [hora_local(t) for t in times]
    T = Y[:, r, k, 1] - 273.15
    if altitud_chacra is not None:
        T = T - 0.0065 * (altitud_chacra - c["altitud_pixel"])
    s = sig[:, r, k]
    fig, ax = plt.subplots(3, 1, figsize=(9, 6.5), sharex=True, constrained_layout=True,
                           gridspec_kw=dict(height_ratios=[2, 1, 1]))
    ax[0].fill_between(tl, T - s, T + s, color="tab:blue", alpha=0.2, label="rango probable (±1σ)")
    ax[0].plot(tl, T, color="tab:blue", label="temperatura a 2 m")
    ax[0].axhline(umbral_c, color="tab:red", ls="--", lw=1, label=f"umbral {umbral_c:g} °C")
    ax[0].set_ylabel("°C"); ax[0].legend(fontsize=8, loc="upper right")
    ax[1].plot(tl, Y[:, r, k, 0], color="tab:green"); ax[1].set_ylabel("HR %")
    ax[2].plot(tl, np.hypot(Y[:, r, k, 2], Y[:, r, k, 3]), color="tab:gray"); ax[2].set_ylabel("viento m/s")
    import matplotlib.dates as mdates
    ax[2].xaxis.set_major_formatter(mdates.DateFormatter("%d/%m %Hh"))
    for a in ax:
        a.grid(alpha=0.3)
        for t in tl:
            if t.hour == 0:
                a.axvline(t, color="k", lw=0.4, alpha=0.4)
    ax[0].set_title(f"{c['nombre']} · píxel de 3 km a {c['altitud_pixel']:.0f} m (hora de Perú)")
    return fig


# ---------------------------------------------------------------------------------------------
# 6. Boletín (CLI)
# ---------------------------------------------------------------------------------------------
def correr(horas=72, desde=None, hasta=None, demo=False, umbral_c=0.0, device=None):
    q, static = cargar_modelo(device)
    X, Y, sig, times, fuente = pronostico(q, horas, desde, hasta, demo)
    com = comunidades(static)
    df = riesgo(Y, sig, times, com, umbral_c)
    return dict(q=q, static=static, X=X, times=times, fuente=fuente, Y=Y, sig=sig, com=com, df=df)


def main():
    ap = argparse.ArgumentParser(description="Qasa · boletín de heladas a 3 km")
    ap.add_argument("--horas", type=int, default=72)
    ap.add_argument("--desde"); ap.add_argument("--hasta")
    ap.add_argument("--demo", action="store_true", help="sin internet: usa el GFS oficial de data/test.npz")
    ap.add_argument("--umbral", type=float, default=0.0, help="umbral de daño del cultivo, °C a 2 m")
    ap.add_argument("--comunidad", help="imprime el mensaje de esta comunidad")
    a = ap.parse_args()

    R = correr(a.horas, a.desde, a.hasta, a.demo, a.umbral)
    df = R["df"]
    dd = resumen_diario(R["Y"], R["sig"], R["X"], R["times"], R["com"], R["static"], a.umbral)
    if df.empty:
        raise SystemExit("El pronóstico no cubre ninguna noche completa; usa más horas.")
    os.makedirs(SALIDAS, exist_ok=True)
    primera = sorted(df["noche"].unique())[0]
    fig = figura_noche(R["Y"], R["sig"], R["times"], R["static"], R["com"], df, primera, a.umbral)
    fig.savefig(SALIDAS / "boletin_mapa.png", dpi=130)
    df.assign(hora_min=df["hora_min"].astype(str)).to_csv(SALIDAS / "riesgo_por_comunidad.csv", index=False)
    alerta = df[df["nivel"] != "verde"].sort_values(["noche", "nivel"], key=lambda s: s.map(ORDEN) if s.name == "nivel" else s)
    with open(SALIDAS / "mensajes.txt", "w", encoding="utf-8") as f:
        for _, row in alerta.iterrows():
            f.write(mensaje(row) + "\n\n")
    with open(SALIDAS / "mensajes_diarios.txt", "w", encoding="utf-8") as f:
        for _, row in dd.sort_values(["dia", "comunidad"]).iterrows():
            f.write(mensaje_diario(row) + "\n\n")
    sms = dd.sort_values(["dia", "comunidad"]).assign(sms=lambda d: [mensaje_sms(r) for _, r in d.iterrows()])
    sms.assign(caracteres=sms["sms"].str.len(), dia=sms["dia"].astype(str))[
        ["dia", "comunidad", "provincia", "sms", "caracteres"]].to_csv(SALIDAS / "sms_por_comunidad.csv", index=False)
    dd.assign(**{c: dd[c].astype(str) for c in dd.columns if c.startswith("hel_hora") or c == "dia"}) \
        .to_csv(SALIDAS / "resumen_diario.csv", index=False)
    if not dd.empty:
        dia0 = sorted(dd["dia"].unique())[0]
        figura_fuego(R["Y"], R["times"], R["static"], R["com"], dia0).savefig(SALIDAS / "peligro_incendio.png", dpi=130)
    print(R["fuente"])
    print(f"Comunidades en el dominio: {len(R['com'])} · noches: {df['noche'].nunique()}")
    resumen = df[df["noche"] == primera].sort_values("nivel", key=lambda s: s.map(ORDEN))
    for _, row in resumen.iterrows():
        print(f"  {NIVELES[row['nivel']][0]} {row['comunidad']:18s} mín {row['tmin_c']:5.1f} °C · "
              f"P(≤0 °C) {fmt_prob(row['p_helada']):>12s} · {row['clase_senamhi']}")
    if a.comunidad:
        sel = df[df["comunidad"].str.lower() == a.comunidad.lower()]
        if sel.empty:
            print(f"\n'{a.comunidad}' no está en el dominio del modelo.")
        else:
            print("\n" + mensaje(sel.sort_values("noche").iloc[0]))
            sd = dd[dd["comunidad"].str.lower() == a.comunidad.lower()].sort_values("dia")
            if len(sd):
                print("\n" + mensaje_diario(sd.iloc[0]))
                s = mensaje_sms(sd.iloc[0])
                print(f"\nSMS ({len(s)} caracteres): {s}")
    print(f"\nSalidas en {SALIDAS}: boletin_mapa.png, peligro_incendio.png, riesgo_por_comunidad.csv, "
          "resumen_diario.csv, mensajes.txt, mensajes_diarios.txt, sms_por_comunidad.csv")


if __name__ == "__main__":
    main()
