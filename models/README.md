# models/

`modelo.pt` es el **modelo final de Qasa**: los mismos pesos que generaron la submission de Kaggle
y que carga el producto (`app/`). Lo genera `train/submission_notebook.ipynb`. Es un ensamble de 6 redes:
las configuraciones `fisica`, `base` y `corrida`, cada una entrenada hasta el 15 de junio (fase A) y con
toda la data (fase B).

Contiene, sin estado del optimizador:

- `miembros`: un bloque por red, cada uno con su `cfg`, su normalización (`stats`) y sus pesos (`state_dict` en fp16);
- `sigma`: error típico de validación por píxel, variable y franja de 3 horas, que el producto usa para dar probabilidades;
- `meta`: scores de validación, la fase (`fases`) y la configuración (`configs`) de cada red.

Para cargarlo:

```python
import numpy as np
from app.modelo import Qasa
q = Qasa.load("models/modelo.pt", dict(np.load("data/static.npz")))
Y = q.predict(X, times)     # X (N, 17, 13, 4), times 'YYYYMMDDHH' -> (N, 70, 35, 4)
```

Pesa unos 15 MB por red, unos 88 MB en total: entra en el límite de 100 MB por archivo de GitHub
(GitHub avisa desde los 50 MB, pero lo acepta). Si alguna vez pasa de 100 MB, súbelo a Google Drive o
Hugging Face con acceso público y pega el link aquí.

`verificacion.json` lo genera `app/verificacion.py`: cuánto aciertan las 4 decisiones del producto frente
al WRF en la validación (16–30 de junio), comparadas con el GFS crudo. La app lo muestra en "Cómo funciona".

Link a los pesos (solo si no están en esta carpeta): [pegar link]
