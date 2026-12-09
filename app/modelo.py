"""
Qasa · Modelo de downscaling GFS (~27 km) -> WRF (3 km) para la Cordillera Blanca.
Hackathon IA PUCP 2026.

Este archivo es la ÚNICA definición del modelo. El notebook de entrenamiento
(train/submission_notebook.ipynb) contiene una copia idéntica de este código y el
producto (app/) lo importa para cargar exactamente los mismos pesos (models/modelo.pt).

Convenciones de la data oficial:
    X (N, 17, 13, 4) GFS, fila 0 = norte  ·  Y (N, 70, 35, 4) WRF, fila 0 = sur
    variables: RH (%), T (K), U (m/s), V (m/s)  ·  times 'YYYYMMDDHH' en UTC

Idea del modelo
    Y(t) = climatología_WRF(hora) + σ_anom · [ U-Net(...) + ganancia ⊙ anomalía_GFS_interpolada ]
    - La red predice la ANOMALÍA respecto de la climatología horaria del WRF (como el starter),
      pero con una vía lineal explícita (ganancia por píxel) que traslada la anomalía del GFS:
      ayuda a extrapolar a julio–agosto, más frío y seco que el periodo de entrenamiento.
    - Entradas: GFS en t-3 … t+3 (contexto temporal), anomalía del GFS respecto de su propia
      climatología horaria, punto de rocío, rapidez del viento, hora del día, relieve y derivados
      (pendiente, orientación, valle/cresta a 3 escalas), climatología del WRF a esa hora y un
      mapa estático aprendido.
    - Arquitectura: codificador convolucional sobre la grilla GFS (17×13, con contexto fuera del
      dominio) -> muestreo a la grilla de 3 km con las coordenadas reales -> U-Net con atención.
    - Pérdida = la métrica del leaderboard: promedio por variable de RMSE / RMSE_climatología.
"""
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

VARS = ("RH", "T", "U", "V")
OFFSETS = (-6, -3, -2, -1, 0, 1, 2, 3, 6)   # horas del GFS usadas alrededor de t

# fisica=True agrega 4 variables físicas a 3 km calculadas solo con la data oficial (fechas,
# coordenadas, relieve y viento del GFS): sol directo sobre cada ladera (ahora y acumulado en las
# últimas 3 h), altura del sol y forzamiento orográfico del viento (viento que choca con la ladera).
# corrida=True usa la estructura del WRF de la competencia: cada día es una corrida nueva que arranca
# a las 00 UTC desde el GFS (en la data, el cambio de 23 a 00 UTC es de 2 a 3.5 veces el de otras
# horas). Agrega el GFS de las 00 UTC del día (la condición inicial de la corrida) y las horas desde
# el inicio, que distinguen la hora 0 (WRF ≈ GFS) de la hora 23 (WRF con su propia dinámica).
DEFAULT_CFG = dict(offsets=OFFSETS, width=64, base=48, n_learned=16, dropout=0.05, fisica=True, corrida=False)


# ---------------------------------------------------------------------------------------------
# Tiempo y ventanas
# ---------------------------------------------------------------------------------------------
def to_hours(times):
    """'YYYYMMDDHH' -> horas desde 1970 (int64)."""
    t = np.asarray(times).astype(str)
    dt = np.array([f"{s[:4]}-{s[4:6]}-{s[6:8]}T{s[8:10]}" for s in t], dtype="datetime64[h]")
    return dt.astype(np.int64)


def hour_of_day(times):
    return np.array([int(str(s)[-2:]) for s in np.asarray(times)], dtype=np.int64)


def day_of_year(times):
    t = np.asarray(times).astype(str)
    d = np.array([f"{s[:4]}-{s[4:6]}-{s[6:8]}" for s in t], dtype="datetime64[D]")
    return (d - d.astype("datetime64[Y]")).astype(np.int64) + 1


def window_index(times, offsets=OFFSETS):
    """Índices (N, K) de las horas t+offset dentro de la misma serie.
    Si una hora falta (hueco en la data o borde del pronóstico), usa la disponible más cercana."""
    h = to_hours(times)
    order = np.argsort(h, kind="stable")
    hs = h[order]
    idx = np.empty((len(h), len(offsets)), dtype=np.int64)
    for k, o in enumerate(offsets):
        q = h + o
        p = np.searchsorted(hs, q).clip(0, len(hs) - 1)
        p0 = (p - 1).clip(0, len(hs) - 1)
        pick = np.where(np.abs(hs[p0] - q) < np.abs(hs[p] - q), p0, p)
        idx[:, k] = order[pick]
    return idx


def init_index(times):
    """Índice de la hora de inicio de la corrida del mismo día (00 UTC). Si falta, la primera del día."""
    t = np.asarray(times).astype(str)
    days = np.array([s[:8] for s in t])
    h = hour_of_day(t)
    idx = np.empty(len(t), dtype=np.int64)
    for d in np.unique(days):
        m = np.where(days == d)[0]
        idx[m] = m[np.argmin(h[m])]
    return idx


# ---------------------------------------------------------------------------------------------
# Relieve y grilla
# ---------------------------------------------------------------------------------------------
def box_mean(a, k):
    """Promedio móvil k×k con bordes replicados (sin scipy)."""
    p = k // 2
    ap = np.pad(a.astype(np.float64), p, mode="edge")
    c = np.pad(ap.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    return (c[k:, k:] - c[:-k, k:] - c[k:, :-k] + c[:-k, :-k]) / (k * k)


def static_features(dem, wrf_lats, wrf_lons, dx=3000.0):
    """Relieve y derivados a 3 km, normalizados. Devuelve (S, 70, 35) float32."""
    dem = np.asarray(dem, dtype=np.float64)
    gy, gx = np.gradient(dem, dx)
    asp = np.arctan2(gx, gy)
    lat, lon = np.meshgrid(np.asarray(wrf_lats, float), np.asarray(wrf_lons, float), indexing="ij")
    feats = [
        dem, np.hypot(gx, gy), np.sin(asp), np.cos(asp),
        dem - box_mean(dem, 3), dem - box_mean(dem, 9), dem - box_mean(dem, 21),  # valle (−) / cresta (+)
        lat, lon,
    ]
    out = [(f - f.mean()) / (f.std() + 1e-6) for f in feats]
    return np.stack(out).astype(np.float32)


def terrain_vectors(dem, wrf_lats, wrf_lons):
    """Pendientes dz/dx (este) y dz/dy (norte) en m/m y normal unitaria del terreno (E, N, U)."""
    lat = np.asarray(wrf_lats, float)
    lon = np.asarray(wrf_lons, float)
    dy = np.mean(np.diff(lat)) * 111320.0                      # fila 0 = sur: filas crecen al norte
    dx = np.mean(np.diff(lon)) * 111320.0 * np.cos(np.deg2rad(lat.mean()))
    gy, gx = np.gradient(np.asarray(dem, float), dy, dx)
    n = np.sqrt(gx ** 2 + gy ** 2 + 1)
    return gx, gy, -gx / n, -gy / n, 1 / n


def sun_vector(hour_utc, doy, lat_deg, lon_deg):
    """Vector unitario hacia el sol (E, N, U) por píxel. hour_utc, doy: (B,) · lat/lon: (H, W)."""
    lib = torch
    d = 2 * math.pi * (284 + doy) / 365.0
    dec = math.radians(23.44) * lib.sin(d)[:, None, None]
    b = 2 * math.pi * (doy - 81) / 364.0
    eot = (9.87 * lib.sin(2 * b) - 7.53 * lib.cos(b) - 1.5 * lib.sin(b))[:, None, None]      # minutos
    solar_t = hour_utc[:, None, None] + lon_deg[None] / 15.0 + eot / 60.0
    H = (solar_t - 12.0) * (math.pi / 12.0)
    phi = lat_deg[None] * (math.pi / 180.0)
    E = -lib.cos(dec) * lib.sin(H)
    N = lib.sin(dec) * lib.cos(phi) - lib.cos(dec) * lib.sin(phi) * lib.cos(H)
    U = lib.sin(dec) * lib.sin(phi) + lib.cos(dec) * lib.cos(phi) * lib.cos(H)
    return E, N, U


def make_grid(gfs_lats, gfs_lons, wrf_lats, wrf_lons):
    """Posición de cada píxel WRF dentro de la grilla GFS, para F.grid_sample. (1, 70, 35, 2)"""
    glat, glon = np.asarray(gfs_lats, float), np.asarray(gfs_lons, float)
    LAT, LON = np.meshgrid(np.asarray(wrf_lats, float), np.asarray(wrf_lons, float), indexing="ij")
    gy = (LAT - glat[0]) / (glat[-1] - glat[0]) * 2 - 1
    gx = (LON - glon[0]) / (glon[-1] - glon[0]) * 2 - 1
    return torch.tensor(np.stack([gx, gy], -1)[None], dtype=torch.float32)


# ---------------------------------------------------------------------------------------------
# Estadísticas de normalización (se ajustan SOLO con datos de entrenamiento)
# ---------------------------------------------------------------------------------------------
def _hourly_clim(A, h):
    overall = A.mean(0)
    return np.stack([A[h == k].mean(0) if (h == k).any() else overall for k in range(24)]).astype(np.float32)


def fit_stats(X, Y, times):
    h = hour_of_day(times)
    climX = _hourly_clim(X, h)                                   # (24, 17, 13, 4)
    climY = _hourly_clim(Y, h)                                   # (24, 70, 35, 4)
    anomX = X - climX[h]
    anomY = Y - climY[h]
    return dict(
        mu_x=X.mean((0, 1, 2)).astype(np.float32), sd_x=X.std((0, 1, 2)).astype(np.float32),
        climX=climX, sdX_anom=anomX.std((0, 1, 2)).astype(np.float32),
        climY=climY,
        sdY_anom=np.sqrt((anomY ** 2).mean((0, 1, 2))).astype(np.float32),   # = RMSE de la climatología
        climY_mu=climY.mean((0, 1, 2)).astype(np.float32), climY_sd=climY.std((0, 1, 2)).astype(np.float32),
    )


def dewpoint_c(T_k, RH):
    """Punto de rocío (°C) por Magnus. Funciona con numpy o torch."""
    lib = torch if torch.is_tensor(T_k) else np
    t = T_k - 273.15
    rh = lib.clip(RH, 1.0, 100.0)
    g = lib.log(rh / 100.0) + 17.62 * t / (243.12 + t)
    return 243.12 * g / (17.62 - g)


# ---------------------------------------------------------------------------------------------
# Red
# ---------------------------------------------------------------------------------------------
class ResBlock(nn.Module):
    """Bloque residual con BatchNorm (pre-activación). Se usa BatchNorm y no GroupNorm a propósito:
    GroupNorm normaliza cada muestra por separado y borraría la anomalía uniforme del dominio, que es
    justo la señal ("hoy todo el valle está 3 °C más frío"); BatchNorm la conserva. La segunda
    convolución arranca en cero, así cada bloque empieza como identidad."""

    def __init__(self, cin, cout, dilation=1, dropout=0.0):
        super().__init__()
        self.n1, self.c1 = nn.BatchNorm2d(cin), nn.Conv2d(cin, cout, 3, padding=dilation, dilation=dilation)
        self.n2, self.c2 = nn.BatchNorm2d(cout), nn.Conv2d(cout, cout, 3, padding=1)
        nn.init.zeros_(self.c2.weight)
        nn.init.zeros_(self.c2.bias)
        self.drop = nn.Dropout2d(dropout)
        self.skip = nn.Conv2d(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(self, x):
        h = self.c1(F.silu(self.n1(x)))
        h = self.c2(self.drop(F.silu(self.n2(h))))
        return self.skip(x) + h


class SelfAttention(nn.Module):
    """Atención global en el cuello de la U-Net (9×5 posiciones): conecta todo el dominio."""

    def __init__(self, c, heads=4):
        super().__init__()
        self.norm = nn.LayerNorm(c)
        self.attn = nn.MultiheadAttention(c, heads, batch_first=True)
        nn.init.zeros_(self.attn.out_proj.weight)
        nn.init.zeros_(self.attn.out_proj.bias)

    def forward(self, x):
        B, C, H, W = x.shape
        t = self.norm(x.flatten(2).transpose(1, 2))
        a, _ = self.attn(t, t, t, need_weights=False)
        return x + a.transpose(1, 2).reshape(B, C, H, W)


class UNet(nn.Module):
    def __init__(self, cin, cout, base=48, depth=3, dropout=0.0):
        super().__init__()
        chs = [base * 2 ** min(i, 2) for i in range(depth + 1)]
        self.depth = depth
        self.stem = nn.Conv2d(cin, chs[0], 3, padding=1)
        self.enc = nn.ModuleList([nn.Sequential(ResBlock(chs[i], chs[i], dropout=dropout),
                                                ResBlock(chs[i], chs[i], dropout=dropout)) for i in range(depth)])
        self.down = nn.ModuleList([nn.Conv2d(chs[i], chs[i + 1], 3, stride=2, padding=1) for i in range(depth)])
        self.mid = nn.Sequential(ResBlock(chs[-1], chs[-1], dropout=dropout), SelfAttention(chs[-1]),
                                 ResBlock(chs[-1], chs[-1], dropout=dropout))
        self.up = nn.ModuleList([nn.Conv2d(chs[i + 1], chs[i], 3, padding=1) for i in reversed(range(depth))])
        self.dec = nn.ModuleList([nn.Sequential(ResBlock(2 * chs[i], chs[i], dropout=dropout),
                                                ResBlock(chs[i], chs[i], dropout=dropout)) for i in reversed(range(depth))])
        self.out = nn.Sequential(nn.BatchNorm2d(chs[0]), nn.SiLU(), nn.Conv2d(chs[0], cout, 3, padding=1))
        nn.init.zeros_(self.out[-1].weight)
        nn.init.zeros_(self.out[-1].bias)

    def forward(self, x):
        H, W = x.shape[-2:]
        m = 2 ** self.depth
        x = F.pad(x, (0, (-W) % m, 0, (-H) % m), mode="replicate")
        h = self.stem(x)
        skips = []
        for enc, down in zip(self.enc, self.down):
            h = enc(h)
            skips.append(h)
            h = down(h)
        h = self.mid(h)
        for up, dec in zip(self.up, self.dec):
            s = skips.pop()
            h = up(F.interpolate(h, size=s.shape[-2:], mode="nearest"))
            h = dec(torch.cat([h, s], 1))
        return self.out(h)[..., :H, :W]


class QasaNet(nn.Module):
    def __init__(self, c_coarse, static, grid, coarse_hw=(17, 13), width=64, base=48, n_learned=16,
                 dropout=0.05, n_extra=0, n_hf=2):
        super().__init__()
        S, H, W = static.shape
        self.register_buffer("static", torch.as_tensor(static)[None], persistent=False)
        self.register_buffer("grid", torch.as_tensor(grid), persistent=False)
        self.coarse_pos = nn.Parameter(torch.zeros(1, 8, *coarse_hw))   # posición aprendida en la grilla GFS
        self.enc = nn.Sequential(
            nn.Conv2d(c_coarse + 8, width, 3, padding=1),
            ResBlock(width, width, 1), ResBlock(width, width, 2),
            ResBlock(width, width, 1), ResBlock(width, width, 2))
        self.learned = nn.Parameter(torch.zeros(1, n_learned, H, W))
        cin = width + 4 + 4 + S + n_learned + n_hf + n_extra
        self.unet = UNet(cin, 4, base=base, depth=3, dropout=dropout)
        self.gain = nn.Parameter(torch.zeros(1, 4, H, W))

    def forward(self, xc, ganom, climy, hour_feat, extra=None):
        """xc (B, C, 17, 13) · ganom, climy (B, 4, 70, 35) · hour_feat (B, n_hf) · extra (B, E, 70, 35).
        Devuelve la anomalía normalizada."""
        B = xc.shape[0]
        H, W = ganom.shape[-2:]
        f = self.enc(torch.cat([xc, self.coarse_pos.expand(B, -1, -1, -1)], 1))
        f = F.grid_sample(f, self.grid.expand(B, -1, -1, -1).to(f.dtype), mode="bilinear",
                          padding_mode="border", align_corners=True)
        hr = torch.cat([f, ganom, climy, self.static.expand(B, -1, -1, -1).to(f.dtype),
                        self.learned.expand(B, -1, -1, -1).to(f.dtype),
                        hour_feat[:, :, None, None].expand(B, hour_feat.shape[1], H, W).to(f.dtype)]
                       + ([extra.to(f.dtype)] if extra is not None else []), 1)
        return self.unet(hr) + self.gain * ganom


def metric_loss(pred, y):
    """1 − score del leaderboard (en unidades normalizadas por el RMSE de la climatología)."""
    mse = ((pred - y) ** 2).mean((0, 2, 3))
    return torch.sqrt(mse + 1e-4).mean()


# ---------------------------------------------------------------------------------------------
# Envoltorio: normalización + ensamble. Se usa igual en Kaggle y en el producto.
# ---------------------------------------------------------------------------------------------
class Qasa:
    def __init__(self, static_npz, stats, cfg=None, device=None):
        self.cfg = dict(DEFAULT_CFG, **(cfg or {}))
        self.cfg["offsets"] = tuple(self.cfg["offsets"])
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        st = static_npz
        self.wrf_lats, self.wrf_lons = np.asarray(st["wrf_lats"]), np.asarray(st["wrf_lons"])
        self.gfs_lats, self.gfs_lons = np.asarray(st["gfs_lats"]), np.asarray(st["gfs_lons"])
        self.dem = np.asarray(st["dem"], dtype=np.float32)
        self.static = static_features(self.dem, self.wrf_lats, self.wrf_lons)
        self.grid = make_grid(self.gfs_lats, self.gfs_lons, self.wrf_lats, self.wrf_lons)
        gx, gy, nE, nN, nU = terrain_vectors(self.dem, self.wrf_lats, self.wrf_lons)
        LAT, LON = np.meshgrid(self.wrf_lats, self.wrf_lons, indexing="ij")
        f32 = lambda a: torch.tensor(np.asarray(a, np.float32), device=self.device)
        self.terr = dict(gx=f32(gx), gy=f32(gy), nE=f32(nE), nN=f32(nN), nU=f32(nU), lat=f32(LAT), lon=f32(LON))
        self.stats = {k: np.asarray(v, dtype=np.float32) for k, v in stats.items()}
        self.t = {k: torch.tensor(v, device=self.device) for k, v in self.stats.items()}
        self.nets = []
        self.sigma = None        # error típico por píxel (validación), para probabilidades
        self.meta = {}

    # ----- construcción -----
    @property
    def n_hf(self):
        return 3 if self.cfg.get("corrida") else 2            # sen, cos de la hora (+ horas desde las 00 UTC)

    @property
    def c_coarse(self):
        return 4 * len(self.cfg["offsets"]) + 4 + 2 + self.n_hf + (8 if self.cfg.get("corrida") else 0)

    def new_net(self):
        c = self.cfg
        return QasaNet(self.c_coarse, self.static, self.grid, (len(self.gfs_lats), len(self.gfs_lons)),
                       c["width"], c["base"], c["n_learned"], c["dropout"],
                       n_extra=4 if c.get("fisica") else 0, n_hf=self.n_hf).to(self.device)

    def window(self, times):
        """Índices (N, K[+1]) de las horas del GFS que usa cada muestra: t+offsets y, si corrida=True,
        al final la hora de inicio de la corrida del día (00 UTC)."""
        w = window_index(times, self.cfg["offsets"])
        if self.cfg.get("corrida"):
            w = np.concatenate([w, init_index(times)[:, None]], 1)
        return w

    def fisica(self, Xt, hours, doys):
        """Variables físicas a 3 km: sol sobre la ladera (t y promedio t-3…t), altura del sol y
        forzamiento orográfico del viento del GFS (U·dz/dx + V·dz/dy, en m/s de subida)."""
        tr = self.terr
        hrs, dy = hours.float(), doys.float()
        inc = []
        for k in range(4):
            E, N, U = sun_vector(hrs - k, dy, tr["lat"], tr["lon"])
            inc.append(((tr["nE"] * E + tr["nN"] * N + tr["nU"] * U).clamp(min=0) * (U > 0)))
            if k == 0:
                up = U.clamp(min=0)
        B = Xt.shape[0]
        w = F.grid_sample(Xt[..., 2:4].permute(0, 3, 1, 2), self.grid.to(Xt.device).expand(B, -1, -1, -1),
                          mode="bilinear", padding_mode="border", align_corners=True)
        oro = w[:, 0] * tr["gx"] + w[:, 1] * tr["gy"]
        return torch.stack([inc[0], torch.stack(inc).mean(0), up, oro], 1)

    # ----- entradas -----
    def inputs(self, Xw, hours, doys=None):
        """Xw (B, K[+1], 17, 13, 4) físico (tensor en self.device), en el orden de self.window ·
        hours, doys (B,) int tensor."""
        t = self.t
        K = len(self.cfg["offsets"])
        Xi = Xw[:, K] if self.cfg.get("corrida") else None              # GFS a las 00 UTC del día
        Xw = Xw[:, :K]
        B = Xw.shape[0]
        k0 = list(self.cfg["offsets"]).index(0)
        Xt = Xw[:, k0]
        raw = ((Xw - t["mu_x"]) / t["sd_x"]).permute(0, 1, 4, 2, 3).reshape(B, K * 4, *Xw.shape[2:4])
        anom = Xt - t["climX"][hours]                                       # (B, 17, 13, 4)
        anom_n = (anom / t["sdX_anom"]).permute(0, 3, 1, 2)
        td = (dewpoint_c(Xt[..., 1], Xt[..., 0]) / 10.0)[:, None]
        ws = (torch.sqrt(Xt[..., 2] ** 2 + Xt[..., 3] ** 2) / 5.0)[:, None]
        ang = 2 * math.pi * hours.float() / 24
        hf = [torch.sin(ang), torch.cos(ang)]
        if Xi is not None:
            hf.append((hours.float() - 11.5) / 11.5)                       # horas desde el inicio de la corrida
        hf = torch.stack(hf, 1)
        parts = [raw, anom_n, td, ws, hf[:, :, None, None].expand(B, hf.shape[1], *Xw.shape[2:4])]
        if Xi is not None:
            parts += [((Xi - t["mu_x"]) / t["sd_x"]).permute(0, 3, 1, 2),
                      ((Xi - t["climX"][0]) / t["sdX_anom"]).permute(0, 3, 1, 2)]
        xc = torch.cat(parts, 1)
        # anomalía del GFS interpolada a 3 km y escalada por el RMSE de la climatología WRF
        g = F.grid_sample(anom.permute(0, 3, 1, 2), self.grid.to(Xw.device).expand(B, -1, -1, -1),
                          mode="bilinear", padding_mode="border", align_corners=True)
        ganom = g / t["sdY_anom"][None, :, None, None]
        climy = ((t["climY"][hours] - t["climY_mu"]) / t["climY_sd"]).permute(0, 3, 1, 2)
        if self.cfg.get("fisica"):
            return xc, ganom, climy, hf, self.fisica(Xt, hours, doys)
        return xc, ganom, climy, hf

    def to_physical(self, a_n, hours):
        """Anomalía normalizada (B, 4, 70, 35) -> Y físico (B, 70, 35, 4)."""
        y = self.t["climY"][hours] + a_n.permute(0, 2, 3, 1) * self.t["sdY_anom"]
        y[..., 0] = y[..., 0].clamp(0.0, 100.0)
        return y

    # ----- predicción -----
    @torch.no_grad()
    def predict(self, X, times, batch=32, members=False):
        """X (N, 17, 13, 4) físico, horas consecutivas · times 'YYYYMMDDHH'.
        Devuelve (N, 70, 35, 4) promedio del ensamble, o (M, N, 70, 35, 4) si members=True."""
        assert self.nets, "No hay redes cargadas"
        Xg = torch.as_tensor(np.asarray(X, dtype=np.float32), device=self.device)
        win = torch.as_tensor(self.window(times), device=self.device)
        hrs = torch.as_tensor(hour_of_day(times), device=self.device)
        doys = torch.as_tensor(day_of_year(times), device=self.device)
        outs = []
        for net in self.nets:
            net.eval()
            res = []
            for s in range(0, len(Xg), batch):
                b = slice(s, s + batch)
                inp = self.inputs(Xg[win[b]], hrs[b], doys[b])
                res.append(self.to_physical(net(*inp).float(), hrs[b]).cpu().numpy())
            outs.append(np.concatenate(res))
        outs = np.stack(outs)
        return outs if members else outs.mean(0)

    # ----- guardar / cargar (solo pesos, en fp16, sin estado del optimizador) -----
    def save(self, path):
        torch.save(dict(
            cfg=dict(self.cfg, offsets=list(self.cfg["offsets"])),
            stats=self.stats,
            weights=[{k: v.detach().half().cpu() for k, v in n.state_dict().items()} for n in self.nets],
            sigma=self.sigma, meta=self.meta,
        ), path)

    @classmethod
    def load(cls, path, static_npz, device=None):
        d = torch.load(path, map_location="cpu", weights_only=False)
        if "miembros" in d:                       # ensamble de modelos con configuraciones distintas
            return Ensamble.from_dict(d, static_npz, device)
        return cls._from_dict(d, static_npz, device)

    def to_dict(self):
        return dict(cfg=dict(self.cfg, offsets=list(self.cfg["offsets"])), stats=self.stats,
                    weights=[{k: v.detach().half().cpu() for k, v in n.state_dict().items()} for n in self.nets],
                    sigma=self.sigma, meta=self.meta)

    @classmethod
    def _from_dict(cls, d, static_npz, device=None):
        cfg = dict(d["cfg"])
        cfg.setdefault("fisica", False)          # pesos guardados antes de agregar las variables físicas
        q = cls(static_npz, d["stats"], cfg, device)
        for w in d["weights"]:
            net = q.new_net()
            net.load_state_dict({k: v.float() for k, v in w.items()})
            net.eval()
            q.nets.append(net)
        q.sigma = d.get("sigma")
        q.meta = d.get("meta", {})
        return q


class Ensamble:
    """Promedio de varios modelos Qasa (pueden tener entradas distintas). Misma interfaz que Qasa."""

    def __init__(self, miembros, sigma=None, meta=None):
        self.miembros, self.sigma, self.meta = miembros, sigma, meta or {}
        self.cfg = miembros[0].cfg

    @property
    def nets(self):
        return [n for m in self.miembros for n in m.nets]

    def predict(self, X, times, batch=32, members=False):
        outs = np.concatenate([m.predict(X, times, batch, members=True) for m in self.miembros])
        return outs if members else outs.mean(0)

    def save(self, path):
        torch.save(dict(miembros=[m.to_dict() for m in self.miembros], sigma=self.sigma, meta=self.meta), path)

    @classmethod
    def from_dict(cls, d, static_npz, device=None):
        ms = [Qasa._from_dict(m, static_npz, device) for m in d["miembros"]]
        return cls(ms, d.get("sigma"), d.get("meta", {}))
