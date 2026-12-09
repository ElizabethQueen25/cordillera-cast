"""
Qasa · asistente agroclimático a 3 km para la sierra de Áncash.

    streamlit run app/app.py

Usa el MISMO modelo de Kaggle (models/modelo.pt) sobre el pronóstico GFS actual y convierte los mapas
de 3 km (T, HR, viento) en 4 decisiones: helada, incendio, fumigación y frío para los animales.
"""
import io
import os
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))
import qasa  # noqa: E402

st.set_page_config(page_title="Qasa · clima a 3 km para el campo", page_icon="❄️", layout="wide")


@st.cache_resource(show_spinner="Cargando el modelo…")
def modelo():
    return qasa.cargar_modelo()


@st.cache_data(ttl=3600, show_spinner="Descargando el GFS y bajándolo a 3 km…")
def pronostico(fuente, horas, desde, hasta):
    q, static = modelo()
    return qasa.pronostico(q, horas, desde, hasta, demo=(fuente == "demo"))


@st.cache_data
def verificacion():
    """Resultados de app/verificacion.py (decisiones de Qasa vs. GFS en la validación)."""
    import json
    ruta = qasa.RAIZ / "models" / "verificacion.json"
    return json.loads(ruta.read_text(encoding="utf-8")) if ruta.exists() else None


def png(fig):
    b = io.BytesIO()
    fig.savefig(b, format="png", dpi=120)
    return b.getvalue()


def nombre_dia(d):
    return f"{qasa.DIAS[d.weekday()]} {d.day:02d}/{d.month:02d}"


# --------------------------------------------------------------------------- barra lateral
st.sidebar.title("❄️ Qasa")
st.sidebar.caption("Clima a 3 km para decidir en el campo · sierra de Áncash")
FUENTES = ["actual", "pasado", "demo"]
inicial = os.environ.get("QASA_FUENTE", "actual")          # QASA_FUENTE=demo abre directo en el demo
fuente = st.sidebar.radio("Pronóstico", FUENTES, index=FUENTES.index(inicial) if inicial in FUENTES else 0,
                          format_func={"actual": "GFS actual (internet)", "pasado": "Fecha pasada",
                                       "demo": "Demo sin internet (julio 2024)"}.get)
desde = hasta = None
if fuente == "pasado":
    d1 = st.sidebar.date_input("Desde", date(2026, 7, 1))
    d2 = st.sidebar.date_input("Hasta", date(2026, 7, 3))
    desde, hasta = d1.isoformat(), d2.isoformat()
horas = st.sidebar.select_slider("Horas de pronóstico", [24, 48, 72, 96], value=72)

try:
    q, static = modelo()
    X, Y, sig, times, etiqueta = pronostico(fuente, horas, desde, hasta)
except FileNotFoundError as e:
    st.error(str(e))
    st.stop()
except Exception as e:  # sin internet, límite de la API, etc.
    st.error(f"No pude obtener el pronóstico: {e}. Prueba el modo **Demo sin internet**.")
    st.stop()

com = qasa.comunidades(static)
nombres = com["nombre"].tolist()
nombre = st.sidebar.selectbox("Tu comunidad", nombres, index=nombres.index("Recuay") if "Recuay" in nombres else 0)
umbral = st.sidebar.slider("¿Desde qué temperatura se daña tu cultivo? (°C a 2 m)", -2.0, 4.0, 0.0, 0.5,
                           help="0 °C = helada meteorológica. Entre 0 y 3 °C a 2 m ya puede helar a ras del "
                                "suelo (helada agronómica, SENAMHI).")
c0 = com.set_index("nombre").loc[nombre]
alt = None
if st.sidebar.checkbox("Ajustar la helada a la altura de mi chacra"):
    alt = st.sidebar.number_input("Altura de mi chacra (m)", 1000, 5000, int(c0["altitud_m"]), 50,
                                  help="Corrige con −6.5 °C por km respecto del píxel de 3 km. Es una aproximación.")
    if alt - c0["altitud_pixel"] < -400:
        st.sidebar.caption(f"⚠️ Tu chacra está {c0['altitud_pixel'] - alt:.0f} m por debajo del promedio del píxel. "
                           "De noche el aire frío baja a los fondos de valle: la corrección puede subestimar la helada.")

df = qasa.riesgo(Y, sig, times, com, umbral, None)
dd = qasa.resumen_diario(Y, sig, X, times, com, static, umbral)
if df.empty or dd.empty:
    st.warning("El pronóstico no cubre un día y una noche completos. Aumenta las horas.")
    st.stop()
df_c = qasa.riesgo(Y, sig, times, com[com["nombre"] == nombre], umbral, alt) if alt else df[df["comunidad"] == nombre]
dd_c = dd[dd["comunidad"] == nombre].sort_values("dia")

st.title(f"Qasa · {nombre}")
st.caption(f"{c0['provincia']} · {c0['altitud_m']:,} m · {c0['actividad']} · {etiqueta}")
tab1, tab2, tab3, tab4, tab5 = st.tabs(["🏡 Mi comunidad", "❄️ Heladas", "🔥 Incendios", "💧 Fumigación",
                                        "ℹ️ Cómo funciona"])

# --------------------------------------------------------------------------- 1. Mi comunidad
with tab1:
    dias = list(dd_c["dia"])
    d_sel = st.radio("Día", dias, format_func=nombre_dia, horizontal=True)
    r = dd_c[dd_c["dia"] == d_sel].iloc[0]
    k1, k2, k3, k4 = st.columns(4)
    if isinstance(r.get("hel_nivel"), str):
        k1.metric(f"{qasa.NIVELES[r['hel_nivel']][0]} Helada esta noche", f"{r['hel_tmin_c']:.1f} °C",
                  f"P(≤0 °C): {qasa.fmt_prob(r['hel_p_helada'])}", delta_color="off")
    k2.metric(f"{qasa.NIVEL_FUEGO[r['fuego']]} Peligro de incendio", r["fuego"].capitalize(),
              r["horas_fuego"] or "sin horas críticas", delta_color="off")
    k3.metric("💧 Fumigar", "Sí" if r["fumigar"] else ("Con cuidado" if r["fumigar_regular"] else "No"),
              r["fumigar"] or r["fumigar_regular"] or "viento o aire seco", delta_color="off")
    if pd.notna(r.get("sens_min", np.nan)):
        k4.metric("🐑 Sensación térmica mínima", f"{r['sens_min']:.0f} °C", "con el viento de la madrugada",
                  delta_color="off")
    if pd.notna(r.get("t_gfs", np.nan)):
        dif = r["t_qasa"] - r["t_gfs"]
        st.info(f"**Lo que el pronóstico global no ve:** a la hora más fría, el GFS de 27 km da "
                f"{r['t_gfs']:.1f} °C para {nombre}; Qasa a 3 km da {r['t_qasa']:.1f} °C "
                f"({dif:+.1f} °C), porque distingue el valle, la ladera y la puna.")
    col1, col2 = st.columns([1.15, 1])
    with col1:
        st.markdown("**Hora por hora**")
        st.image(png(qasa.figura_comunidad(Y, sig, times, dict(c0) | {"nombre": nombre}, umbral, alt)))
    with col2:
        st.markdown("**Mensaje del día (WhatsApp o radio)**")
        st.code(qasa.mensaje_diario(r), language=None, wrap_lines=True)
        sms = qasa.mensaje_sms(r)
        st.markdown(f"**SMS para celulares básicos** ({len(sms)} de {qasa.SMS_MAX} caracteres, sin tildes)")
        st.code(sms, language=None, wrap_lines=True)
        st.caption("Para todas las comunidades a la vez: `python app/qasa.py` genera mensajes_diarios.txt "
                   "y sms_por_comunidad.csv.")

# --------------------------------------------------------------------------- 2. Heladas
with tab2:
    prox = df_c.sort_values("noche").iloc[0]
    emo, titulo = qasa.NIVELES[prox["nivel"]]
    st.subheader(f"{emo} {qasa.nombre_noche(prox['noche']).capitalize()}: {titulo}")
    peor = df_c.sort_values(["p_helada", "p_umbral"], ascending=False).iloc[0]
    if peor["noche"] != prox["noche"] and qasa.ORDEN[peor["nivel"]] < qasa.ORDEN[prox["nivel"]]:
        e2, t2 = qasa.NIVELES[peor["nivel"]]
        st.warning(f"{e2} Atención a la {qasa.nombre_noche(peor['noche'])}: {t2.lower()} "
                   f"(mínima ≈ {peor['tmin_c']:.1f} °C; probabilidad de bajar de 0 °C: {qasa.fmt_prob(peor['p_helada'])}).")
    tabla = df_c.sort_values("noche").assign(
        Noche=lambda d: d["noche"].map(qasa.nombre_noche),
        Alerta=lambda d: d["nivel"].map(lambda n: " ".join(qasa.NIVELES[n])),
        **{"Mínima (°C)": lambda d: d["tmin_c"], "P(≤0 °C)": lambda d: d["p_helada"].map(qasa.fmt_prob),
           "Intensidad SENAMHI": lambda d: d["clase_senamhi"], "Tipo": lambda d: d["tipo"]})
    st.dataframe(tabla[["Noche", "Alerta", "Mínima (°C)", "P(≤0 °C)", "Intensidad SENAMHI", "Tipo"]],
                 hide_index=True, width="stretch")
    st.code(qasa.mensaje(prox), language=None, wrap_lines=True)
    st.divider()
    noches = sorted(df["noche"].unique())
    n_sel = st.selectbox("Mapa regional de heladas", noches, format_func=qasa.nombre_noche)
    img = png(qasa.figura_noche(Y, sig, times, static, com, df, n_sel, umbral))
    m1, m2 = st.columns([1.3, 1])
    with m1:
        st.image(img)
        st.download_button("Descargar mapa (PNG)", img, f"qasa_heladas_{n_sel}.png", "image/png")
    with m2:
        rk = df[df["noche"] == n_sel].sort_values(["nivel", "tmin_c"],
                                                  key=lambda s: s.map(qasa.ORDEN) if s.name == "nivel" else s)
        st.dataframe(rk.assign(Alerta=rk["nivel"].map(lambda n: qasa.NIVELES[n][0]),
                               **{"P(≤0 °C)": rk["p_helada"].map(qasa.fmt_prob)})
                     [["Alerta", "comunidad", "tmin_c", "P(≤0 °C)"]]
                     .rename(columns={"comunidad": "Comunidad", "tmin_c": "Mínima (°C)"}),
                     hide_index=True, width="stretch", height=520)

# --------------------------------------------------------------------------- 3. Incendios
with tab3:
    st.markdown("Peligro meteorológico de incendio (índice de Fosberg: temperatura, humedad y viento a 3 km). "
                "En la temporada seca, la quema de pastizales es la principal causa de incendios en Áncash.")
    dias_f = sorted(dd["dia"].unique())
    d_f = st.selectbox("Día", dias_f, format_func=nombre_dia, key="dia_fuego")
    f1, f2 = st.columns([1, 1.2])
    with f1:
        imgf = png(qasa.figura_fuego(Y, times, static, com, d_f))
        st.image(imgf)
        st.download_button("Descargar mapa (PNG)", imgf, f"qasa_incendio_{d_f}.png", "image/png")
    with f2:
        rf = dd[dd["dia"] == d_f].sort_values("ffwi_max", ascending=False)
        st.dataframe(rf.assign(Peligro=rf["fuego"].map(lambda c: f"{qasa.NIVEL_FUEGO[c]} {c}"))
                     [["Peligro", "comunidad", "ffwi_max", "horas_fuego", "hr_min_dia", "viento_max_kmh"]]
                     .rename(columns={"comunidad": "Comunidad", "ffwi_max": "Índice", "horas_fuego": "Horas críticas",
                                      "hr_min_dia": "HR mín. (%)", "viento_max_kmh": "Viento máx. (km/h)"}),
                     hide_index=True, width="stretch", height=560)

# --------------------------------------------------------------------------- 4. Fumigación
with tab4:
    st.markdown("Condiciones para aplicar fitosanitarios sin deriva ni evaporación de las gotas: viento de 3 a "
                "15 km/h, temperatura menor a 25 °C y humedad de 50 % o más.")
    rr, kk = int(c0["fila"]), int(c0["col"])
    T = Y[:, rr, kk, 1] - 273.15
    Hh = Y[:, rr, kk, 0]
    v = np.hypot(Y[:, rr, kk, 2], Y[:, rr, kk, 3])
    cond = qasa.fumigacion(T, Hh, v)
    tl = [qasa.hora_local(t) for t in times]
    hf = pd.DataFrame({"Hora": [f"{nombre_dia(t.date())} {t.hour:02d}:00" for t in tl],
                       "Condición": [{2: "🟩 buena", 1: "🟨 con cuidado", 0: "🟥 no aplicar"}[c] for c in cond],
                       "T (°C)": T.round(1), "HR (%)": Hh.round(0), "Viento (km/h)": (v * 3.6).round(0)})
    st.dataframe(hf[[6 <= t.hour <= 18 for t in tl]], hide_index=True, width="stretch", height=600)

# --------------------------------------------------------------------------- 5. Cómo funciona
with tab5:
    meta = q.meta or {}
    st.markdown(f"""
**De dónde salen los datos.** El pronóstico global GFS (~27 km) se descarga de Open-Meteo y se actualiza
4 veces al día. Nuestro modelo de IA lo baja a 3 km: aprendió a reproducir el modelo físico WRF de la
Cordillera Blanca con la data oficial de la Hackathon IA PUCP 2026, y son los mismos pesos con los que
competimos en Kaggle. Es un ensamble de {len(q.nets)} redes neuronales; una de sus configuraciones aprovecha
que el WRF arranca cada día a las 00 UTC (7 p. m. en Perú) desde el GFS. Ese reinicio produce un salto que no
es clima real, así que la app interpola las 7 y 8 p. m. Score de validación:
**{meta.get('score_val', float('nan')):.3f}** (0 = climatología, 1 = perfecto).

**Qué hace con esos mapas.** Con temperatura, humedad y viento a 3 km calcula cuatro cosas:
- **Helada:** probabilidad de bajar de 0 °C (o del umbral de tu cultivo), usando el error real del modelo por
  píxel y hora. Las clases de intensidad son las del Atlas de heladas del Perú (SENAMHI).
- **Incendio:** índice meteorológico de Fosberg (1978). Las clases son bajo < 20, moderado 20–35,
  alto 35–50 y muy alto ≥ 50.
- **Fumigación:** horas con viento de 3 a 15 km/h, temperatura menor a 25 °C y humedad de 50 % o más.
- **Frío para animales:** sensación térmica por viento (fórmula NWS / Environment Canada).

""")
    ver = verificacion()
    if ver:
        import verificacion as vmod
        st.subheader("¿Cuánto acierta?")
        st.markdown(f"Comparamos las decisiones de Qasa con las del WRF de 3 km en **días que el modelo no vio** "
                    f"({ver['periodo'].split(' (')[0]}, {ver['zona']}), y con las que daría el GFS crudo de 27 km, "
                    "que es lo que muestra una app de clima global.")
        for t in ver.get("titulares", []):
            st.markdown(f"- {t}")
        st.image(png(vmod.figura(ver)))
        D = ver["decisiones"]
        filas = []
        for k, d in D.items():
            q_ = vmod.qasa_producto(D, k)
            filas.append({"Decisión": d["nombre"] + (" · semáforo naranja o rojo" if k == "helada" else ""), "Detecta Qasa": f"{q_['pod'] * 100:.0f} %",
                          "Detecta GFS": f"{d['gfs']['pod'] * 100:.0f} %",
                          "Falsas alarmas Qasa": f"{q_['far'] * 100:.0f} %",
                          "Falsas alarmas GFS": "sin avisos" if d["gfs"]["avisos"] == 0 else f"{d['gfs']['far'] * 100:.0f} %",
                          "Casos reales": d["qasa"]["eventos"], "Unidad": d["unidad"]})
        st.dataframe(pd.DataFrame(filas), hide_index=True, width="stretch")
        pr = ver["probabilidad_helada"]
        st.caption(f"La probabilidad de helada está calibrada con la mitad de los días y evaluada en la otra mitad: "
                   f"puntaje de Brier {pr['brier']:.3f} frente a {pr['brier_climatologia']:.3f} de la climatología "
                   f"(mejora de {pr['brier_skill'] * 100:.0f} %). Se regenera con `python app/verificacion.py`.")
    st.markdown("""
**Límites.**
- El modelo imita al WRF, no a estaciones reales.
- 3 km no es tu chacra.
- La probabilidad no incluye el error del GFS, que crece con los días.
- El índice de incendios no mide cuánto pasto seco hay.
""")
