"""
Qasa · ¿Cuánto acierta? Verificación de las 4 decisiones del producto.

El score de Kaggle mide el error de los mapas. Al productor le importa otra cosa: si la alerta de
helada, de incendio, de fumigación o de frío para los animales fue correcta. Este script lo mide.

- Periodo: validación del 16 al 30 de junio de 2024, que las redes de la fase A no vieron.
- Verdad: el WRF de 3 km de la data oficial.
- Comparación: las mismas decisiones calculadas con el GFS crudo (~27 km) interpolado, que es lo
  que muestra una app de clima global.
- Zona: píxeles entre 2,000 y 4,500 m, donde están las chacras y los pastos.
- Probabilidad de helada: el error típico por píxel se estima con la mitad de los días y se evalúa
  en la otra mitad (validación cruzada en 2 partes), para no evaluar con los mismos datos.
- Como en el producto, las 00 y 01 UTC se interpolan (reinicio diario del WRF) en las tres series.

Uso (desde la raíz del repo; necesita data/train.npz y models/modelo.pt):
    python app/verificacion.py      # -> models/verificacion.json y app/salidas/verificacion.png
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import qasa  # noqa: E402
from modelo import Qasa, box_mean, hour_of_day, make_grid  # noqa: E402

APP = Path(__file__).resolve().parent
RAIZ = APP.parent
SALIDA_JSON = RAIZ / "models" / "verificacion.json"
VAL_START = "2024061600"
ZONA = (2000.0, 4500.0)


# ---------------------------------------------------------------------------------------------
# Datos y predicciones
# ---------------------------------------------------------------------------------------------
def miembros_fase_a(q):
    """Redes entrenadas solo hasta el 15 de junio (no vieron la validación)."""
    ms = getattr(q, "miembros", [q])
    fases = (q.meta or {}).get("fases") or ["A"] * (len(ms) // 2) + ["B"] * (len(ms) - len(ms) // 2)
    return [m for m, f in zip(ms, fases) if f == "A"]


def gfs_a_3km(X, static):
    """GFS crudo interpolado (bilineal) a la grilla de 3 km: lo que diría un pronóstico global."""
    grid = make_grid(static["gfs_lats"], static["gfs_lons"], static["wrf_lats"], static["wrf_lons"])
    g = F.grid_sample(torch.as_tensor(X).permute(0, 3, 1, 2), grid.expand(len(X), -1, -1, -1),
                      mode="bilinear", padding_mode="border", align_corners=True)
    return g.permute(0, 2, 3, 1).numpy()


def sigma_bins(P, Y, times):
    """Error típico de T (K) por píxel y franja de 3 h, suavizado (igual que el notebook). (8, 70, 35)"""
    res2 = (P[..., 1] - Y[..., 1]) ** 2
    bins = (hour_of_day(times) + 1) // 3 % 8
    sig = np.zeros((8,) + P.shape[1:3], np.float32)
    for b in range(8):
        m = np.sqrt(res2[bins == b].mean(0)) if (bins == b).any() else np.sqrt(res2.mean(0))
        sig[b] = box_mean(m, 5)
    return sig


def sigma_cruzada(P, Y, times):
    """Sigma de T para cada hora, estimada solo con los días de la otra mitad. (N, 70, 35)"""
    times = np.asarray(times).astype(str)
    dias = np.array([s[:8] for s in times])
    par = np.isin(dias, np.unique(dias)[::2])
    bins = (hour_of_day(times) + 1) // 3 % 8
    out = np.zeros(P.shape[:3], np.float32)
    for fold in (par, ~par):
        out[fold] = sigma_bins(P[~fold], Y[~fold], times[~fold])[bins[fold]]
    return out


# ---------------------------------------------------------------------------------------------
# Métricas
# ---------------------------------------------------------------------------------------------
def contingencia(evento, aviso, mask):
    e, a = evento[:, mask].ravel(), aviso[:, mask].ravel()
    hits, falsas = int((e & a).sum()), int((~e & a).sum())
    perdidas, ok = int((e & ~a).sum()), int((~e & ~a).sum())
    n = hits + falsas + perdidas + ok
    return dict(eventos=hits + perdidas, avisos=hits + falsas, aciertos=hits, falsas_alarmas=falsas,
                perdidas=perdidas,
                pod=round(hits / max(hits + perdidas, 1), 3),          # de los eventos reales, cuántos avisó
                far=round(falsas / max(hits + falsas, 1), 3),          # de los avisos, cuántos fueron falsos
                csi=round(hits / max(hits + falsas + perdidas, 1), 3),  # índice de acierto (0 a 1)
                exactitud=round((hits + ok) / max(n, 1), 3))


def por_noche(A, times, f):
    noches = np.array([qasa.noche_de(t) for t in times], dtype=object)
    un = [n for n in dict.fromkeys(noches) if n is not None and (noches == n).sum() >= 12]
    return np.stack([f(A[noches == n]) for n in un])


def por_dia(A, times, f):
    tl = [qasa.hora_local(t) for t in times]
    dias = np.array([t.date() for t in tl])
    hh = np.array([t.hour for t in tl])
    m_dia = (hh >= 6) & (hh <= 18)
    ud = [d for d in dict.fromkeys(dias) if ((dias == d) & m_dia).sum() >= 12]
    return np.stack([f(A[(dias == d) & m_dia]) for d in ud])


def tmin(A):
    return A[..., 1].min(0) - 273.15


def fuego_max(A):
    return qasa.ffwi(A[..., 1] - 273.15, A[..., 0], np.hypot(A[..., 2], A[..., 3])).max(0)


def sens_min(A):
    return qasa.sensacion_termica(A[..., 1] - 273.15, np.hypot(A[..., 2], A[..., 3])).min(0)


def verificar(Y, P, G, times, static, sig):
    dem = np.asarray(static["dem"])
    mask = (dem >= ZONA[0]) & (dem <= ZONA[1])
    res = dict(periodo="16–30 de junio de 2024 (validación: las redes no la vieron)",
               zona=f"{int(mask.sum())} píxeles de 3 km entre {ZONA[0]:,.0f} y {ZONA[1]:,.0f} m",
               decisiones={})
    D = res["decisiones"]

    # Helada: mínima de la noche (18:00–08:59 hora local) por píxel
    Tt, Tq, Tg = (por_noche(A, times, tmin) for A in (Y, P, G))
    for umbral, clave, nombre in ((0.0, "helada", "Helada (mínima ≤ 0 °C)"),
                                  (3.0, "helada_agronomica", "Helada agronómica (mínima ≤ 3 °C)")):
        D[clave] = dict(nombre=nombre, unidad="píxel-noche",
                        qasa=contingencia(Tt <= umbral, Tq <= umbral, mask),
                        gfs=contingencia(Tt <= umbral, Tg <= umbral, mask))
    res["rmse_tmin"] = dict(qasa=round(float(np.sqrt(((Tq - Tt)[:, mask] ** 2).mean())), 2),
                            gfs=round(float(np.sqrt(((Tg - Tt)[:, mask] ** 2).mean())), 2))

    # Probabilidad de helada del semáforo (P ≥ 20 % = naranja o rojo; P ≥ 50 % = rojo)
    T = P[..., 1] - 273.15
    p_hora = qasa.prob_bajo(T, sig, 0.0)
    Pn = por_noche(p_hora, times, lambda a: a.max(0))
    ev = (Tt <= 0)
    D["helada"]["qasa_alerta_naranja"] = contingencia(ev, Pn >= 0.2, mask)
    D["helada"]["qasa_alerta_roja"] = contingencia(ev, Pn >= 0.5, mask)
    p, o = Pn[:, mask].ravel(), ev[:, mask].ravel().astype(float)
    brier = float(((p - o) ** 2).mean())
    brier_clim = float(((o.mean() - o) ** 2).mean())
    cortes = [0, 0.05, 0.2, 0.5, 0.8, 0.95, 1.0001]
    fiab = []
    for a, b in zip(cortes[:-1], cortes[1:]):
        m = (p >= a) & (p < b)
        if m.sum():
            fiab.append(dict(rango=f"{a * 100:.0f}–{min(b, 1) * 100:.0f} %", p_media=round(float(p[m].mean()), 3),
                             frecuencia_real=round(float(o[m].mean()), 3), n=int(m.sum())))
    res["probabilidad_helada"] = dict(brier=round(brier, 4), brier_climatologia=round(brier_clim, 4),
                                      brier_skill=round(1 - brier / brier_clim, 3), fiabilidad=fiab)

    # Incendio: índice de Fosberg máximo del día (06:00–18:59)
    Ft, Fq, Fg = (por_dia(A, times, fuego_max) for A in (Y, P, G))
    D["incendio"] = dict(nombre="Peligro de incendio alto (Fosberg ≥ 35)", unidad="píxel-día",
                         qasa=contingencia(Ft >= 35, Fq >= 35, mask), gfs=contingencia(Ft >= 35, Fg >= 35, mask))
    res["mae_fosberg"] = dict(qasa=round(float(np.abs(Fq - Ft)[:, mask].mean()), 1),
                              gfs=round(float(np.abs(Fg - Ft)[:, mask].mean()), 1))

    # Fumigación: condición por hora (buena / con cuidado / no aplicar), 06:00–18:59
    hh = np.array([qasa.hora_local(t).hour for t in times])
    md = (hh >= 6) & (hh <= 18)

    def clase(A):
        return qasa.fumigacion(A[md, ..., 1] - 273.15, A[md, ..., 0], np.hypot(A[md, ..., 2], A[md, ..., 3]))
    Ct, Cq, Cg = clase(Y), clase(P), clase(G)
    D["fumigacion"] = dict(nombre="Hora buena para fumigar", unidad="píxel-hora",
                           qasa=contingencia(Ct == 2, Cq == 2, mask), gfs=contingencia(Ct == 2, Cg == 2, mask))
    D["fumigacion"]["qasa"]["clase_correcta"] = round(float((Cq == Ct)[:, mask].mean()), 3)
    D["fumigacion"]["gfs"]["clase_correcta"] = round(float((Cg == Ct)[:, mask].mean()), 3)

    # Animales: sensación térmica mínima de la noche ≤ 0 °C
    St, Sq, Sg = (por_noche(A, times, sens_min) for A in (Y, P, G))
    D["animales"] = dict(nombre="Frío para los animales (sensación térmica ≤ 0 °C)", unidad="píxel-noche",
                         qasa=contingencia(St <= 0, Sq <= 0, mask), gfs=contingencia(St <= 0, Sg <= 0, mask))
    return res


# ---------------------------------------------------------------------------------------------
# Salidas
# ---------------------------------------------------------------------------------------------
ETIQUETAS = {"helada": "Helada\n(≤ 0 °C)", "helada_agronomica": "Helada agronómica\n(≤ 3 °C)",
             "incendio": "Incendio\n(peligro alto)", "fumigacion": "Hora buena\npara fumigar",
             "animales": "Frío para\nanimales"}


def qasa_producto(D, k):
    """La decisión tal como la da el producto: la helada usa el semáforo (aviso naranja o rojo, P ≥ 20 %)."""
    return D[k]["qasa_alerta_naranja"] if k == "helada" else D[k]["qasa"]


def titulares(res):
    D = res["decisiones"]
    h, hg = qasa_producto(D, "helada"), D["helada"]["gfs"]
    f, fg = D["incendio"]["qasa"], D["incendio"]["gfs"]
    out = [f"Heladas: Qasa avisa {h['pod'] * 100:.0f} de cada 100 heladas y el GFS {hg['pod'] * 100:.0f}; "
           f"de los avisos del GFS, {hg['far'] * 100:.0f} % son falsas alarmas (Qasa: {h['far'] * 100:.0f} %).",
           f"Mínima de la noche: Qasa se equivoca {res['rmse_tmin']['qasa']:.1f} °C en promedio (RMSE) y el GFS "
           f"{res['rmse_tmin']['gfs']:.1f} °C."]
    if fg["avisos"] == 0:
        out.append(f"Incendios: el GFS nunca marca peligro alto; Qasa detecta {f['pod'] * 100:.0f} % de los casos "
                   f"con {f['far'] * 100:.0f} % de falsas alarmas.")
    else:
        out.append(f"Incendios: Qasa detecta {f['pod'] * 100:.0f} % del peligro alto y el GFS {fg['pod'] * 100:.0f} %.")
    return out


def figura(res):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    D = res["decisiones"]
    claves = [k for k in ETIQUETAS if k in D]
    x = np.arange(len(claves))
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.8), constrained_layout=True)
    paneles = [("pod", "Detecta: % de los casos reales que avisó (más es mejor)"),
               ("far", "Falsas alarmas: % de avisos que no ocurrieron (menos es mejor)")]
    for a, (met, tit) in zip(ax, paneles):
        cq = [qasa_producto(D, k) for k in claves]
        cg = [D[k]["gfs"] for k in claves]
        b1 = a.bar(x - 0.2, [c[met] for c in cq], 0.4, color="#1f5f8b", label="Qasa (IA a 3 km)")
        b2 = a.bar(x + 0.2, [c[met] for c in cg], 0.4, color="#b9b9b9", label="GFS crudo (~27 km)")
        for bars, cs in ((b1, cq), (b2, cg)):
            for r, c in zip(bars, cs):
                v = r.get_height()
                txt = "nunca\navisa" if c["avisos"] == 0 else f"{v * 100:.0f} %"
                a.annotate(txt, (r.get_x() + r.get_width() / 2, v), xytext=(0, 2), textcoords="offset points",
                           ha="center", fontsize=8)
        a.set_xticks(x, [ETIQUETAS[k] for k in claves], fontsize=8)
        a.set_title(tit, fontsize=10)
        a.set_ylim(0, 1.1)
        a.set_yticks([0, .25, .5, .75, 1], ["0 %", "25 %", "50 %", "75 %", "100 %"])
        a.spines[["top", "right"]].set_visible(False)
        a.legend(fontsize=8, frameon=False, loc="upper right")
    fig.suptitle("¿Cuánto acierta Qasa? Sus decisiones contra el WRF de 3 km, en días que el modelo no vio\n"
                 f"{res['periodo'].split(' (')[0]} · {res['zona']} · helada = semáforo naranja o rojo", fontsize=10)
    return fig


def tabla_texto(res):
    D = res["decisiones"]
    filas = ["Decisión                            |  CSI Qasa / GFS | falsas alarmas Qasa / GFS | detecta Qasa / GFS"]
    for k in ETIQUETAS:
        if k in D:
            q, g = D[k]["qasa"], D[k]["gfs"]
            filas.append(f"{D[k]['nombre'][:35]:35s} |  {q['csi']:.2f} / {g['csi']:.2f}    |   "
                         f"{q['far'] * 100:3.0f} % / {g['far'] * 100:3.0f} %          |  "
                         f"{q['pod'] * 100:3.0f} % / {g['pod'] * 100:3.0f} %")
    h = D["helada"]
    filas.append(f"Helada con el semáforo (P ≥ 20 %): detecta {h['qasa_alerta_naranja']['pod'] * 100:.0f} % · "
                 f"falsas alarmas {h['qasa_alerta_naranja']['far'] * 100:.0f} %")
    pr = res["probabilidad_helada"]
    filas.append(f"Probabilidad de helada: Brier {pr['brier']:.4f} vs {pr['brier_climatologia']:.4f} de la "
                 f"climatología (skill {pr['brier_skill']:.2f})")
    filas.append(f"Error de la mínima nocturna (RMSE): Qasa {res['rmse_tmin']['qasa']} °C · GFS {res['rmse_tmin']['gfs']} °C")
    return "\n".join(filas)


def main():
    torch.set_num_threads(max(1, os.cpu_count() or 1))
    q, static = qasa.cargar_modelo()
    d = np.load(RAIZ / "data" / "train.npz")
    t = d["times"].astype(str)
    vi = np.where(t >= VAL_START)[0]
    X, Y, t = d["X"][vi].astype(np.float32), d["Y"][vi].astype(np.float32), t[vi]
    ms = miembros_fase_a(q)
    P = np.mean([m.predict(X, t) for m in ms], 0)
    G = gfs_a_3km(X, static)
    sig = sigma_cruzada(P, Y, t)
    # Igual que el producto: sin el salto del reinicio diario (00 y 01 UTC interpoladas), también en la
    # verdad y en el GFS, para comparar clima y no el acomodo del WRF al arrancar.
    Y, P, G = (qasa.suavizar_reinicio(A, t) for A in (Y, P, G))
    res = verificar(Y, P, G, t, static, sig)
    res["redes_fase_a"] = len(ms)
    res["score_val"] = (q.meta or {}).get("score_val")
    res["titulares"] = titulares(res)
    SALIDA_JSON.write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    os.makedirs(qasa.SALIDAS, exist_ok=True)
    figura(res).savefig(qasa.SALIDAS / "verificacion.png", dpi=140)
    print(tabla_texto(res))
    print("\n" + "\n".join(res["titulares"]))
    print(f"\nGuardado: {SALIDA_JSON} y {qasa.SALIDAS / 'verificacion.png'}")


if __name__ == "__main__":
    main()
