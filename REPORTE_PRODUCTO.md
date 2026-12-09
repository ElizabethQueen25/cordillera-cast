# Reporte del producto · Bazinga (Qasa)

**Integrantes:** Brayan Alonso Llamoctanta Tello (líder), Queen Elizabeth Machao Tello, Miguel Angel Alexander Oliva Loayza, Benjamin Cano Aviles  
**Producto:** se ejecuta en local, ver README (`streamlit run app/app.py`)  
**Video pitch:** https://youtu.be/vCDARCa7fLc

---

## 1. ¿Qué modelo o arquitectura usaron?

El modelo es un **ensamble de 6 redes**. Cada una es una **U-Net con atención alimentada por un
codificador del GFS** y predice la anomalía del WRF respecto de su climatología horaria:
`Y = clim_WRF(hora) + σ·[U-Net + ganancia ⊙ anomalía_GFS]`. El codificador convolucional mira la
grilla GFS completa (17×13, incluido el contexto fuera del dominio) y sus rasgos se llevan a la
grilla de 3 km con las coordenadas reales (`grid_sample`). Ahí se juntan con el relieve, sus
derivados (pendiente, orientación, valle o cresta a 3 escalas), la climatología del WRF a esa hora y
un mapa estático aprendido. La vía lineal por píxel traslada la anomalía del GFS y sirve para
extrapolar a julio y agosto, más fríos y secos que el periodo de entrenamiento.

**Lo que encontramos en la data: el WRF se reinicia cada día a las 00 UTC.** Al pasar de las 23 a
las 00 UTC, el WRF cambia entre 2 y 3.5 veces más que entre otras horas (humedad 15 % frente a 6 %,
temperatura 2.9 K frente a 0.8 K). Es la firma de una corrida nueva que arranca cada día desde el
GFS. Por eso el modelo acierta mucho a las 00 UTC (score 0.79), cuando el WRF está pegado a su
condición inicial, y poco al final de la corrida (0.30 a las 21 UTC), cuando el WRF ya tiene su
propia dinámica. Con eso armamos una tercera configuración, `corrida`.

**Entradas** (todas salen de la data oficial: GFS, fechas, coordenadas y relieve):
- GFS de t−6 a t+6 (9 horas de contexto).
- Anomalía del GFS respecto de su climatología horaria, punto de rocío y rapidez del viento.
- Hora del día en seno y coseno. No usamos el día del año como número porque el test cae fuera del
  rango de entrenamiento.
- **Cuatro variables físicas a 3 km:**
  - sol directo sobre cada ladera según su pendiente y orientación, en la hora t y acumulado en
    las 3 horas previas (calienta y seca primero las laderas que miran al norte);
  - altura del sol (la declinación de julio sí está dentro del rango de entrenamiento);
  - forzamiento orográfico del viento (U·∂z/∂x + V·∂z/∂y): el viento del GFS que choca con la
    ladera y la obliga a subir o bajar.
- **Inicio de la corrida** (configuración `corrida`): el GFS de las 00 UTC del día, que es la
  condición inicial del WRF, y las horas desde ese inicio.

**Pérdida:** es la métrica del leaderboard, el promedio por variable de RMSE / RMSE de la
climatología.

**Entrenamiento:**
- AdamW con OneCycle, precisión mixta y EMA de pesos.
- Usamos BatchNorm y no GroupNorm, porque GroupNorm borraba la anomalía uniforme del dominio.
- La validación usa un **corte temporal**: entrena del 18 de feb al 15 de jun y valida del 16 al
  30 de jun, cada 3 h como el leaderboard.

**Ensamble final de 6 redes:** tres configuraciones (`fisica`, `base` y `corrida`), cada una
entrenada hasta el 15 de junio (fase A) y con toda la data (fase B). Redes con datos y entradas
distintas se equivocan distinto, y su promedio se equivoca menos.

| | |
|---|---|
| Arquitectura | Codificador conv. GFS + U-Net 3 km con atención y vía lineal por píxel · ensamble de 6 redes |
| Parámetros / tamaño de los pesos | 7.0 M por red · 15 MB por red (fp16) · 88 MB en total |
| Score en el leaderboard público (Kaggle) | **0.49364** (submission de 6 redes) |
| Score en tu validación local | **0.396** (ensamble de fase A) · starter 0.338 en el mismo corte |
| Tiempo de inferencia (24 horas de pronóstico) y hardware | 3.0 s con las 6 redes en una CPU de 2 núcleos, sin GPU |

**Validación local con la data oficial** (16–30 de junio, cada 3 h; RMSE, menor es mejor):

| Modelo | Score | RH (%) | T (K) | U (m/s) | V (m/s) |
|---|---|---|---|---|---|
| Climatología horaria | 0.000 | 16.85 | 2.02 | 2.22 | 1.90 |
| Interpolación + corrección por altura | −0.291 | 15.07 | 3.62 | 2.48 | 2.58 |
| Starter (CNN chica, 25 épocas) | 0.338 | 9.96 | 0.96 | 1.68 | 1.57 |
| Qasa `base` (1 red) | 0.371 | 9.20 | 0.88 | 1.60 | 1.55 |
| Qasa `corrida` (1 red) | 0.371 | 8.96 | 0.87 | 1.62 | 1.57 |
| Qasa `fisica` (1 red) | 0.377 | 9.06 | 0.86 | 1.60 | 1.53 |
| Qasa ensamble `base` + `fisica` (versión anterior) | 0.388 | 8.89 | 0.85 | 1.57 | 1.50 |
| **Qasa ensamble `base` + `fisica` + `corrida`** | **0.396** | **8.67** | **0.83** | **1.55** | **1.50** |

- **Frente al starter:** Qasa mejora en las 4 variables. La mayor ganancia está en humedad (−13 %)
  y temperatura (−13 %).
- **`corrida`:** sola empata con `base`, pero se equivoca distinto. Es mejor en humedad y en el
  inicio de cada corrida (score 0.79 a las 00 UTC, frente a 0.77 de `fisica`) y peor en viento. Por
  eso suma +0.008 al ensamble y lo mejora en las 8 horas que evalúa el leaderboard.
- **Variables físicas:** suman +0.006 por sí solas.
- **Viento:** sigue siendo lo más difícil, porque lo dominan las circulaciones locales de valle y
  montaña.
- **Test:** el modelo pronostica un julio más seco que la climatología de entrenamiento. Eso indica
  que traslada la anomalía del GFS en lugar de copiar el promedio.

## 2. ¿Para quién es y qué problema le resuelve?

Es para los **pequeños productores agrícolas y ganaderos de la sierra de Áncash** (Callejón de
Huaylas y Conchucos), y para quienes les hacen llegar los avisos: agencias agrarias,
municipalidades, radios comunitarias, brigadas contra incendios y el COER. En la temporada seca
(junio a septiembre) enfrentan dos amenazas a la vez:

- **Heladas.** Solo en 2020, el COER Áncash registró 18 heladas que dañaron más de 140 ha de
  cultivos y más de 600 animales.
- **Incendios.** Su causa principal es la quema de pastizales. En 2024, el COER Áncash registró 55
  incendios forestales solo en julio, y hasta el 13 de setiembre ya sumaban 226, con cuatro víctimas
  mortales.

Hoy deciden con avisos por provincia o por franja de altitud, y el GFS de 27 km pone en la misma
celda el valle, la ladera y la puna. El productor no sabe si **esta noche** vale la pena regar y
cubrir, si **hoy** es peligroso quemar, o a qué hora fumigar sin que el viento se lleve el
producto. Con Qasa recibe a media tarde un mensaje para su comunidad con esas respuestas, por
WhatsApp, por la radio o **por SMS en un celular básico sin internet**.

## 3. ¿Cuál es la propuesta de valor del producto?

**Un asistente agroclimático por comunidad, no por provincia:** cada día y con hasta 3 días de
anticipación, cuatro decisiones (helada, incendio, fumigación y frío para los animales) con
probabilidades y horas concretas, en un mensaje de WhatsApp o radio y en un SMS de 160 caracteres.

- **Para el productor:** menos pérdidas por helada, no gastar agua ni trabajo en noches sin
  riesgo, no perder producto fitosanitario por deriva y no iniciar quemas en las horas de mayor
  peligro.
- **Para la municipalidad o el COER:** un boletín con mapa, ranking de comunidades y los SMS de
  todas las comunidades en un CSV, en segundos.

Lo usan todo el año, no solo en la temporada de heladas.

## 4. ¿Por qué tu producto es diferente a algo usual?

- **Resolución de 3 km que entiende el relieve.** El modelo aprendió del WRF dónde se acumula el
  frío y cómo cambian la humedad y el viento entre el valle y la puna. La app muestra la
  diferencia con el GFS en cada comunidad ("lo que el pronóstico global no ve").
- **Medimos cuánto acierta cada decisión, no solo el error del mapa.** En los días de validación,
  que el modelo no vio, comparamos las decisiones de Qasa con las del WRF y con las que daría el GFS
  crudo de 27 km, que es lo que muestra una app de clima global (píxeles entre 2,000 y 4,500 m):

  | Decisión | Detecta Qasa | Detecta GFS | Falsas alarmas Qasa | Falsas alarmas GFS |
  |---|---|---|---|---|
  | Helada, mínima ≤ 0 °C (semáforo naranja o rojo) | 86 % | 32 % | 46 % | 83 % |
  | Helada agronómica, mínima ≤ 3 °C | 86 % | 59 % | 5 % | 34 % |
  | Peligro de incendio alto (Fosberg ≥ 35) | 46 % | 0 % (nunca avisa) | 22 % | — |
  | Hora buena para fumigar | 74 % | 70 % | 28 % | 50 % |
  | Frío para los animales (sensación térmica ≤ 0 °C) | 67 % | 40 % | 4 % | 30 % |

  El error de la mínima de la noche es de 0.9 °C con Qasa y 3.4 °C con el GFS.
- **Probabilidad, no un solo número, y calibrada.** Usamos el error real del modelo por píxel y
  hora. La estimamos con la mitad de los días de validación y la evaluamos en la otra mitad: cuando
  Qasa dice "entre 20 y 50 %", la helada ocurre 36 % de las veces. El puntaje de Brier mejora
  52 % frente a la climatología.
- **Habla en el idioma de la decisión.** Semáforos, clases de intensidad del SENAMHI, helada
  negra o blanca según la humedad, horas críticas de incendio, ventanas para fumigar y acciones
  concretas, en lugar de un mapa de temperatura.
- **Llega a quien no tiene internet.** Además del mensaje de WhatsApp y radio, genera un SMS de
  hasta 160 caracteres sin tildes ni emojis (alfabeto GSM-7), que llega a cualquier celular básico.
- **Usa las 4 variables del modelo** en índices reconocidos: Fosberg para incendios, sensación
  térmica para animales y reglas de aplicación de fitosanitarios.
- **Liviano.** El pronóstico de 24 h toma unos segundos en una laptop sin GPU, y funciona sin
  internet en modo demo.

## 5. ¿Cómo usa el producto la salida de tu modelo?

1. `gfs_forecast.py` descarga el GFS actual de Open-Meteo en el formato de la competencia, con
   caché de 1 a 6 h. Pide desde las 00 UTC del día (menos 6 h), porque el modelo usa el inicio de
   la corrida; esas horas de contexto no se muestran.
2. `modelo.py` carga **los mismos pesos de la submission** y produce mapas horarios de 3 km de T,
   HR, U y V. El producto interpola las 00 y 01 UTC (7 y 8 p. m.) entre las 6 y las 9 p. m.: el
   modelo aprende el salto del reinicio diario del WRF, que sirve para Kaggle pero no es clima real.
   Sin ese ajuste, en el demo un tercio de las mínimas de la noche caían a las 7 p. m.
3. `qasa.py` toma el píxel de cada comunidad (`comunidades.csv`; sus coordenadas coinciden con el
   relieve oficial, casi siempre a menos de 300 m de altura) y calcula:
   - **Noche:** temperatura mínima, hora más fría, probabilidad de helada, clase SENAMHI y tipo de
     helada.
   - **Día:** índice de Fosberg máximo y horas críticas, ventana para fumigar y sensación térmica
     de la madrugada.
   - **Comparación con el GFS crudo** en ese punto.
4. Salidas:
   - **App web (`app.py`)**, con 5 pestañas: Mi comunidad (con el mensaje y el SMS del día),
     Heladas, Incendios, Fumigación y Cómo funciona (con la verificación "¿Cuánto acierta?").
   - **Boletín por consola:** mapas de heladas e incendios, CSV, `mensajes_diarios.txt` y
     `sms_por_comunidad.csv`, listos para enviar.
5. `verificacion.py` recalcula la tabla de aciertos de la sección 4 con las redes de la fase A y
   la guarda en `models/verificacion.json`, que la app muestra.
6. `tests/` tiene 18 pruebas automáticas (`pytest`): el modelo, que la submission salga de los
   mismos pesos, el boletín, los SMS, las figuras y la app completa en modo demo.

No usamos un LLM: los mensajes salen de plantillas fijas, para que nunca den un consejo inventado.

## 6. Limitaciones y próximos pasos

- **El objetivo es el WRF, no estaciones reales.** Heredamos sus sesgos, y la verificación de las
  decisiones también compara contra el WRF. El siguiente paso es validar con estaciones del SENAMHI
  del Callejón de Huaylas.
- **La verificación cubre 2 semanas.** Son 14 noches de fines de junio. Julio y agosto son más fríos
  y secos.
- **Cambio de estación.** Entrenamos con febrero a junio y el uso real es en julio y agosto. La
  anomalía y la vía lineal ayudan, pero los extremos fríos son lo menos confiable. El viento (U, V)
  es la variable más difícil por el relieve.
- **3 km no es la chacra.** Los pozos de aire frío más pequeños no se resuelven. El ajuste por
  altura de la chacra es una aproximación.
- **La probabilidad solo incluye el error del modelo.** No incluye el error del GFS, que crece con
  los días, así que a 3 días está subestimada. Además, el GFS de Open-Meteo puede diferir un poco
  del preprocesamiento de la competencia.
- **Coordenadas aproximadas.** Las de las comunidades son aproximadas y hay que verificarlas con
  las autoridades locales.
- **Índice de incendios:** no incluye la sequedad acumulada del pasto (solo el clima del día).
- **Con más tiempo:** envío automático por WhatsApp o SMS, mensajes de voz en quechua para radio,
  umbrales por cultivo y etapa (papa, maíz, habas), ensamble con varios pronósticos globales y un
  piloto con una agencia agraria para medir pérdidas evitadas.

**Fuentes:**
- SENAMHI, *Atlas de heladas del Perú* (2005), clases de intensidad;
- COER Áncash vía Andina (8 de agosto y 13 de setiembre de 2024), incendios forestales;
- Fosberg (1978), índice meteorológico de incendios;
- MGAP Uruguay e INTA, condiciones para aplicar fitosanitarios;
- COER Áncash vía Diario Correo (2020), daños por heladas;
- MIDAGRI/Agro Rural vía Andina, riego previo, cobertizos y fitotoldos;
- Carhuancho et al. (2025), *Artificial Intelligence in Geosciences* 6, 100143.
