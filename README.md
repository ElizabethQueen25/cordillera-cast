# Qasa ❄️🔥💧 · Clima a 3 km para decidir en el campo · sierra de Áncash

**Hackathon IA PUCP 2026 · DSC PUCP × IA-PUCP**

*Qasa* significa "helada" en quechua. Toma el pronóstico global GFS (~27 km), lo baja a 3 km sobre
la Cordillera Blanca con nuestro modelo de IA y convierte la temperatura, la humedad y el viento en
**cuatro decisiones diarias** para cada comunidad del Callejón de Huaylas y los Conchucos:

| | Decisión | Con qué variables |
|---|---|---|
| ❄️ | ¿Hiela esta noche? ¿Riego en la tarde o cubro los almácigos? | T con probabilidad, HR (helada negra o blanca), viento |
| 🔥 | ¿Hay peligro de incendio hoy? ¿A qué horas no hay que quemar? | Índice de Fosberg (T, HR, viento) |
| 💧 | ¿A qué hora conviene fumigar sin que el producto se pierda? | Viento, T y HR por hora |
| 🐑 | ¿Hay que guardar a las crías en el cobertizo? | Sensación térmica (T + viento) |

Todo sale en **un solo mensaje diario por comunidad**, listo para WhatsApp o la radio local, y en un
**SMS de 160 caracteres** para celulares básicos sin internet. Además genera un mapa y un ranking
para la municipalidad, la agencia agraria o el COER.

- **Para quién:** pequeños productores agropecuarios de la sierra de Áncash y quienes les avisan
  (agencias agrarias, municipalidades, radios comunitarias, brigadas, COER).
- **Problema:** los avisos llegan por provincia o por franja de altitud, y el GFS de 27 km no
  distingue el fondo del valle de la ladera ni de la puna. En el demo de julio de 2024, para
  Recuay el GFS daba −1.9 °C a la hora más fría y Qasa a 3 km daba 4.1 °C: el GFS
  habría dado alerta de helada y Qasa no.
- **¿Cuánto acierta?** En días de validación que el modelo no vio, Qasa avisó 86 % de las
  heladas y el GFS crudo 32 %, y 83 % de los avisos de helada del GFS fueron falsas alarmas
  (Qasa: 46 %). Detalle en el [reporte](REPORTE_PRODUCTO.md#4-por-qué-tu-producto-es-diferente-a-algo-usual).

**Equipo:** Bazinga · **Integrantes:** Brayan Alonso Llamoctanta Tello (líder), Queen Elizabeth Machao Tello, Miguel Angel Alexander Oliva Loayza, Benjamin Cano Aviles

**Video pitch:** https://youtu.be/vCDARCa7fLc

---

## Cómo correrlo

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 1) Data oficial (desde la raíz del repo). Necesita `pip install kaggle` y tu kaggle.json,
#    o bájala a mano desde la pestaña Data de la competencia.
kaggle competitions download -c hackathon-ia-pucp-2026
unzip hackathon-ia-pucp-2026.zip -d data/            # Windows: tar -xf hackathon-ia-pucp-2026.zip -C data

# 2) (Opcional) Reentrenar: los pesos finales YA están en models/modelo.pt, no hace falta
#    entrenar para usar el producto. Esto regenera models/modelo.pt y submission.csv (~4 h en CPU).
jupyter notebook train/submission_notebook.ipynb      # o súbelo a Kaggle con GPU T4

# 3) Producto
streamlit run app/app.py                  # app web (5 pestañas)
QASA_FUENTE=demo streamlit run app/app.py # abre en el demo sin internet (Windows: set QASA_FUENTE=demo)
python app/qasa.py                        # boletín: mapas, tablas, mensajes y SMS en app/salidas/
python app/qasa.py --demo                 # sin internet: usa el GFS oficial de julio 2024

# 4) Verificación y pruebas
python app/verificacion.py                # ¿cuánto acierta? -> models/verificacion.json
pytest -q tests/                          # 18 pruebas: modelo, submission, producto y app
```

El producto necesita `data/static.npz` (relieve y grillas) y `models/modelo.pt`. El modo demo usa
además `data/test.npz`, y `verificacion.py`, `data/train.npz`.

## Estructura

```text
├── README.md                   ← este archivo
├── REPORTE_PRODUCTO.md         ← reporte para el jurado
├── requirements.txt
├── data/                       ← data de Kaggle (no se sube)
├── train/
│   ├── submission_notebook.ipynb   ← notebook reproducible: entrena y genera submission.csv
│   └── starter_notebook.ipynb      ← starter original, como referencia
├── models/
│   ├── modelo.pt               ← pesos del modelo final (los mismos de la submission)
│   └── verificacion.json       ← aciertos de las 4 decisiones frente al GFS (validación)
├── tests/
│   └── test_qasa.py            ← pruebas automáticas (pytest)
└── app/
    ├── modelo.py               ← definición del modelo (idéntica a la del notebook)
    ├── qasa.py                 ← lógica del producto, mensajes, SMS y boletín por línea de comandos
    ├── app.py                  ← app web (Streamlit)
    ├── verificacion.py         ← verificación de las decisiones contra el WRF
    ├── comunidades.csv         ← comunidades y coordenadas aproximadas
    ├── gfs_forecast.py         ← descarga del GFS actual (Open-Meteo), sin cambios
    └── ejemplo_producto.py     ← ejemplo de la organización, conectado a nuestro modelo
```

## El modelo, en corto

`Y = climatología_WRF(hora) + σ · [U-Net(…) + ganancia ⊙ anomalía_GFS]`

- **Lo que encontramos en la data:** el WRF de la competencia **se reinicia cada día a las 00 UTC**
  desde el GFS. El cambio de 23 a 00 UTC es de 2 a 3.5 veces el de otras horas, y el modelo acierta
  mucho más a las 00 UTC (score 0.79) que al final de la corrida (0.30 a las 21 UTC).
- **Entradas, todas de la data oficial:**
  - GFS de t−6 a t+6 y su anomalía respecto de la climatología horaria;
  - punto de rocío, viento y hora;
  - relieve y derivados (pendiente, orientación, valle o cresta);
  - climatología del WRF y un mapa aprendido;
  - **4 variables físicas**: sol directo sobre cada ladera (ahora y acumulado), altura del sol y
    forzamiento orográfico del viento;
  - **inicio de la corrida** (configuración `corrida`): el GFS de las 00 UTC del día y las horas
    desde ese inicio.
- **Red:** un codificador convolucional sobre la grilla GFS completa, muestreo a 3 km con las
  coordenadas reales y una U-Net con atención.
- **Vía lineal por píxel:** traslada la anomalía del GFS y ayuda a extrapolar a julio y agosto.
- **Pérdida = la métrica del leaderboard.** AdamW con OneCycle, EMA y BatchNorm.
- **Validación con corte temporal** (16–30 de junio).
- **Ensamble de 6 redes:** configuraciones `fisica`, `base` y `corrida` × entrenadas hasta el 15 de
  junio y con toda la data.

**Validación con la data oficial** (16–30 de junio, cada 3 h):

| Modelo | Score | RH (%) | T (K) | U (m/s) | V (m/s) |
|---|---|---|---|---|---|
| Climatología | 0.000 | 16.85 | 2.02 | 2.22 | 1.90 |
| Starter | 0.338 | 9.96 | 0.96 | 1.68 | 1.57 |
| Qasa `base` (1 red) | 0.371 | 9.20 | 0.88 | 1.60 | 1.55 |
| Qasa `corrida` (1 red) | 0.371 | 8.96 | 0.87 | 1.62 | 1.57 |
| Qasa `fisica` (1 red) | 0.377 | 9.06 | 0.86 | 1.60 | 1.53 |
| Qasa ensamble `base` + `fisica` (versión anterior) | 0.388 | 8.89 | 0.85 | 1.57 | 1.50 |
| **Qasa ensamble `base` + `fisica` + `corrida`** | **0.396** | **8.67** | **0.83** | **1.55** | **1.50** |

Detalle completo: [REPORTE_PRODUCTO.md](REPORTE_PRODUCTO.md).

## Reglas de la competencia

- [x] Entrenamiento y submission usan solo la data oficial. `gfs_forecast.py` se usa solo en el producto.
- [x] El notebook es reproducible: semillas fijas, rutas relativas y corre en Kaggle o Colab.
- [x] El producto carga **los mismos pesos** de la submission: la submission se genera desde `models/modelo.pt`
  (lo comprueba `tests/test_qasa.py`).
- [x] Se guardan solo los pesos, sin el estado del optimizador.
- [x] No hay claves de API en el código. Open-Meteo no necesita clave.

## Referencias

- Carhuancho, C., Villanueva, E., Yarlequé, C., Principe, R. E., & Castromonte, M. (2025). *Generating
  high-resolution climate data in the Andes using artificial intelligence: A lightweight alternative to
  the WRF model.* Artificial Intelligence in Geosciences, 6, 100143.
- SENAMHI (2005). *Atlas de heladas del Perú*. Clases de intensidad usadas en el producto.
- Fosberg, M. A. (1978). *Weather in wildland fire management: the fire weather index.* Índice de incendios.
