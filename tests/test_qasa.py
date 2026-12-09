"""
Pruebas de Qasa: modelo, submission, producto y app.

    pip install -r requirements.txt
    pytest -q tests/

Las pruebas que necesitan la data de Kaggle (data/) o los pesos (models/modelo.pt) se saltan solas
si esos archivos no están.
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "app"))

import qasa  # noqa: E402
from modelo import VARS, Qasa, dewpoint_c, init_index, window_index  # noqa: E402

DATA = RAIZ / "data"
PESOS = RAIZ / "models" / "modelo.pt"
SUB = RAIZ / "submission.csv"
hay_modelo = (DATA / "static.npz").exists() and (DATA / "test.npz").exists() and PESOS.exists()
requiere_modelo = pytest.mark.skipif(not hay_modelo, reason="falta data/static.npz, data/test.npz o models/modelo.pt")


@pytest.fixture(scope="session")
def modelo():
    torch.set_num_threads(max(1, os.cpu_count() or 1))
    return qasa.cargar_modelo()


@pytest.fixture(scope="session")
def test_npz():
    d = np.load(DATA / "test.npz")
    return d["X"].astype(np.float32), d["times"].astype(str)


# ------------------------------------------------------------------------------- utilidades
def test_ventana_con_huecos_usa_la_hora_mas_cercana():
    t = np.array(["2024070100", "2024070101", "2024070102", "2024070105", "2024070106"])
    w = window_index(t, (-1, 0, 1))
    assert w.shape == (5, 3)
    assert list(w[2]) == [1, 2, 2]          # 03 no existe: usa 02
    assert list(w[3]) == [3, 3, 4]          # 04 no existe: usa 05


def test_inicio_de_corrida_es_las_00_utc_del_dia():
    t = np.array(["2024070122", "2024070123", "2024070200", "2024070201", "2024070300"])
    assert list(init_index(t)) == [0, 0, 2, 2, 4]     # el 1/7 no tiene 00 UTC: usa la primera hora


def test_suaviza_el_reinicio_diario_del_wrf():
    t = np.array(["2024070122", "2024070123", "2024070200", "2024070201", "2024070202", "2024070203"])
    Y = np.array([10.0, 9.0, 3.0, 12.0, 6.0, 5.0]).reshape(-1, 1, 1, 1) * np.ones((1, 2, 2, 4))
    S = qasa.suavizar_reinicio(Y, t)[:, 0, 0, 0]
    assert np.allclose(S, [10, 9, 8, 7, 6, 5])                     # 00 y 01 UTC: entre 23 y 02 UTC
    assert np.allclose(qasa.suavizar_reinicio(Y[2:], t[2:])[:, 0, 0, 0], Y[2:, 0, 0, 0])   # sin 23 UTC: igual


def test_punto_de_rocio():
    assert abs(float(dewpoint_c(np.float64(293.15), np.float64(100.0))) - 20.0) < 0.05
    assert float(dewpoint_c(np.float64(293.15), np.float64(50.0))) < 10.0


def test_notebook_tiene_el_mismo_modelo_que_el_producto():
    nb = json.loads((RAIZ / "train" / "submission_notebook.ipynb").read_text(encoding="utf-8"))
    celdas = ["".join(c["source"]).strip() for c in nb["cells"] if c["cell_type"] == "code"]
    assert (RAIZ / "app" / "modelo.py").read_text(encoding="utf-8").strip() in celdas


def test_sin_claves_de_api_en_el_codigo():
    for f in list((RAIZ / "app").glob("*.py")) + [RAIZ / "train" / "submission_notebook.ipynb"]:
        txt = f.read_text(encoding="utf-8").lower()
        assert "apikey=" not in txt and "api_key=" not in txt and "token=" not in txt, f


# ------------------------------------------------------------------------------- índices del producto
def test_indices_del_producto():
    assert qasa.ffwi(30, 10, 10) > qasa.ffwi(10, 90, 1)
    assert 0 <= float(qasa.ffwi(-5, 100, 0)) <= 100
    assert qasa.clase_fuego(60) == "muy alto" and qasa.clase_fuego(5) == "bajo"
    assert float(qasa.sensacion_termica(0.0, 5.0)) < 0.0           # el viento enfría
    assert float(qasa.sensacion_termica(15.0, 5.0)) == 15.0        # fuera de rango: T del aire
    assert int(qasa.fumigacion(15, 60, 2.0)) == 2                  # 7 km/h, fresco y húmedo: buena
    assert int(qasa.fumigacion(15, 60, 0.3)) == 0                  # calma: no aplicar
    assert qasa.clase_senamhi(-4) == "alta" and qasa.clase_senamhi(8) == "sin helada"


def test_sms_usa_el_alfabeto_gsm():
    s = qasa.a_gsm("Helada en Chavín de Huántar: mín. -2 °C, cubre almácigos 🥶 (señal)")
    assert s.isascii() or set(s) - set(map(chr, range(128))) <= {"ñ", "Ñ"}
    assert "-2" in s and "ñ" in s and "Chavin" in s
    assert qasa.horas_cortas("de 11 a. m. a 3 p. m.") == "11am-3pm"
    assert qasa.horas_cortas("de 7 a 10 a. m.") == "7-10am"


# ------------------------------------------------------------------------------- modelo y submission
@requiere_modelo
def test_modelo_predice_campos_fisicos(modelo, test_npz):
    q, _ = modelo
    X, t = test_npz
    Y = q.predict(X[:30], t[:30])
    assert Y.shape == (30, 70, 35, 4) and np.isfinite(Y).all()
    assert Y[..., 0].min() >= 0 and Y[..., 0].max() <= 100          # HR en %
    assert 230 < Y[..., 1].min() and Y[..., 1].max() < 320          # T en K
    assert np.abs(Y[..., 2:]).max() < 40                            # viento en m/s


@requiere_modelo
def test_pesos_son_solo_pesos_y_traen_lo_que_usa_el_producto(modelo):
    q, _ = modelo
    d = torch.load(PESOS, map_location="cpu", weights_only=False)
    texto = json.dumps(list(d.keys()) + [list(m.keys()) for m in d.get("miembros", [])])
    assert "optim" not in texto                                     # sin estado del optimizador
    pesos = [v for m in d.get("miembros", [d]) for w in m["weights"] for v in w.values()]
    assert all(v.dtype == torch.float16 for v in pesos if v.is_floating_point())
    assert q.sigma is not None and np.asarray(q.sigma).shape == (8, 70, 35, 4)
    assert 0 < q.meta["score_val"] < 1
    assert len(q.meta.get("fases", [])) == len(q.nets)
    assert PESOS.stat().st_size < 100e6                             # límite de GitHub


@requiere_modelo
@pytest.mark.skipif(not SUB.exists(), reason="no hay submission.csv en la raíz")
def test_submission_sale_de_los_mismos_pesos(modelo, test_npz):
    q, _ = modelo
    X, t = test_npz
    sub = pd.read_csv(SUB)
    assert list(sub.columns) == ["id"] + list(VARS)
    assert len(sub) == 264 * 70 * 35 and sub["id"].is_unique and sub[list(VARS)].notna().all().all()
    P = q.predict(X[:78], t[:78])                                   # 3 días + contexto
    ids = sub["id"].str.split("_", expand=True)
    pos = {k: i for i, k in enumerate(t[:72])}
    ti = ids[0].map(pos)
    m = ti.notna().values
    r, c = ids[1][m].astype(int).values, ids[2][m].astype(int).values
    for k, v in enumerate(VARS):
        assert np.abs(P[ti[m].astype(int).values, r, c, k] - sub[v].values[m]).max() < 2e-3, v


# ------------------------------------------------------------------------------- producto
@pytest.fixture(scope="session")
def demo(modelo):
    return qasa.correr(horas=48, demo=True)


@requiere_modelo
def test_boletin_demo(demo):
    df = demo["df"]
    assert len(df) > 0 and set(df["nivel"]) <= set(qasa.NIVELES)
    assert df["p_helada"].between(0, 1).all()
    assert len(demo["times"]) == len(demo["Y"]) == len(demo["X"]) == len(demo["sig"])
    for _, row in df.iterrows():
        assert row["comunidad"] in qasa.mensaje(row)


@requiere_modelo
def test_resumen_diario_y_mensajes(demo):
    dd = qasa.resumen_diario(demo["Y"], demo["sig"], demo["X"], demo["times"], demo["com"], demo["static"])
    assert len(dd) > 0
    for _, r in dd.iterrows():
        assert "Qasa" in qasa.mensaje_diario(r)
        s = qasa.mensaje_sms(r)
        assert len(s) <= qasa.SMS_MAX and s.startswith("Qasa ")
        assert set(s) - set(map(chr, range(128))) <= {"ñ", "Ñ"}


@requiere_modelo
def test_contexto_de_corrida_en_el_demo():
    X, t, _, n_ctx = qasa.obtener_gfs(48, demo=True)
    assert 0 <= n_ctx < len(t) and len(X) == len(t)
    assert (t[:n_ctx + 1] == t[n_ctx][:8] + "00").any()        # el modelo ve las 00 UTC del primer día


@requiere_modelo
def test_figuras(demo):
    df, dd = demo["df"], qasa.resumen_diario(demo["Y"], demo["sig"], demo["X"], demo["times"], demo["com"], demo["static"])
    noche = sorted(df["noche"].unique())[0]
    qasa.figura_noche(demo["Y"], demo["sig"], demo["times"], demo["static"], demo["com"], df, noche)
    qasa.figura_fuego(demo["Y"], demo["times"], demo["static"], demo["com"], sorted(dd["dia"].unique())[0])
    qasa.figura_comunidad(demo["Y"], demo["sig"], demo["times"], demo["com"].iloc[0])


@requiere_modelo
def test_ejemplo_de_la_organizacion_usa_nuestro_modelo(test_npz):
    import ejemplo_producto as ej
    X, t = test_npz
    Xw, tw = ej.make_windows(X[:30], t[:30])
    Y = ej.predecir(Xw, dict(np.load(DATA / "static.npz")), tw)
    assert Y.shape == (30, 70, 35, 4) and np.isfinite(Y).all()
    tmin, hora_min, helada = ej.alerta_heladas(Y, tw)
    assert tmin.shape == (70, 35) and helada.dtype == bool


@requiere_modelo
def test_app_streamlit_en_modo_demo():
    from streamlit.testing.v1 import AppTest
    os.environ["QASA_FUENTE"] = "demo"
    at = AppTest.from_file(str(RAIZ / "app" / "app.py"), default_timeout=600)
    at.run()
    assert not at.exception, at.exception
    assert not at.error, [e.value for e in at.error]
    assert at.title and at.title[0].value.startswith("Qasa")
    assert len(at.tabs) == 5


@pytest.mark.skipif(not (RAIZ / "models" / "verificacion.json").exists(), reason="falta models/verificacion.json")
def test_verificacion_guardada():
    ver = json.loads((RAIZ / "models" / "verificacion.json").read_text(encoding="utf-8"))
    for k in ("helada", "helada_agronomica", "incendio", "fumigacion", "animales"):
        for fuente in ("qasa", "gfs"):
            m = ver["decisiones"][k][fuente]
            assert 0 <= m["pod"] <= 1 and 0 <= m["far"] <= 1 and m["eventos"] > 0
    assert ver["probabilidad_helada"]["brier_skill"] > 0
