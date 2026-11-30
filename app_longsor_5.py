"""
Dashboard Kerawanan Longsor - Kabupaten Magelang
Streamlit + Random Forest (presence vs pseudo-absence) + Spatial Cross-Validation

Instalasi & menjalankan (terminal VS Code):
    pip install streamlit geopandas rasterio scikit-learn scipy pandas numpy matplotlib plotly folium
    streamlit run app_longsor_5.py

Logo: letakkan file  logo.png / logo.jpg / logo.svg  di folder yang sama dengan script ini,
(judul, subjudul, warna: ubah konstanta JUDUL / SUBJUDUL / WARNA_* di bagian atas script).
"""
import base64
import html
import inspect
import io
import math
import os
import tempfile
import zipfile
from pathlib import Path
from urllib.parse import quote

import folium
import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import rasterio
import streamlit as st
import streamlit.components.v1 as components
from folium import plugins
from PIL import Image
from plotly.subplots import make_subplots
from rasterio.features import rasterize
from rasterio.io import MemoryFile
from rasterio.transform import array_bounds, from_origin
from rasterio.warp import Resampling, calculate_default_transform, reproject
from scipy import ndimage
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import GroupKFold

LABEL_KELAS = ["Sangat Rendah", "Rendah", "Sedang", "Tinggi", "Sangat Tinggi"]
WARNA_KELAS = ["#1a9641", "#a6d96a", "#ffee58", "#fd8d3c", "#d7191c"]
LOGO_BAWAAN = ["logo.png", "logo.jpg", "logo.jpeg", "logo.svg"]

# Tampilan (tetap; panel "Tampilan & logo" di sidebar sudah dihapus)
JUDUL = "Dashboard Kerawanan Longsor"
SUBJUDUL = "Kabupaten Magelang | Random Forest + Spatial Cross-Validation"
LEBAR_LOGO = 110
WARNA_P = "#1e3a5f"      # navy (utama)
WARNA_S = "#0f766e"      # teal (aksen)
WARNA_T = "#2c5d86"      # biru baja (pasangan gradien)
# Font: judul = serif formal (Playfair Display), isi = IBM Plex Sans. Fallback otomatis bila offline.
FONT_URL = ("https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600;700"
            "&family=Playfair+Display:wght@600;700;800&display=swap")
FONT_JUDUL = "'Playfair Display','Georgia','Times New Roman',serif"
FONT_ISI = "'IBM Plex Sans','Segoe UI',system-ui,-apple-system,Arial,sans-serif"


for _k, _v in {"theme.base": "light", "theme.primaryColor": "#1e3a5f", "theme.backgroundColor": "#f4f6f9",
               "theme.secondaryBackgroundColor": "#ffffff", "theme.textColor": "#1f2937"}.items():
    try:
        st._config.set_option(_k, _v)
    except Exception:
        pass


def lebar(fn):
    """Kompatibel lintas versi Streamlit (width='stretch' vs use_container_width)."""
    p = inspect.signature(fn).parameters
    return {"width": "stretch"} if "width" in p else {"use_container_width": True}


# =====================================================================
# 1. FUNGSI MEMBACA DATA
# =====================================================================
def baca_vektor_zip(f):
    """Baca shapefile dari file ZIP (isi: .shp .shx .dbf .prj)."""
    with tempfile.TemporaryDirectory() as tmp:
        with zipfile.ZipFile(io.BytesIO(f.getvalue())) as z:
            z.extractall(tmp)
        daftar = [os.path.join(r, n) for r, _, ns in os.walk(tmp) for n in ns
                  if n.lower().endswith(".shp")]
        if not daftar:
            raise ValueError("Tidak ada file .shp di dalam ZIP.")
        gdf = gpd.read_file(daftar[0])
    if gdf.crs is None:
        raise ValueError("Shapefile tidak punya CRS (file .prj hilang).")
    return gdf[~gdf.geometry.isna() & ~gdf.geometry.is_empty]


def buat_grid(batas, res):
    """Grid acuan (resolusi seragam) berdasarkan batas kabupaten."""
    minx, miny, maxx, maxy = batas.total_bounds
    minx = np.floor(minx / res) * res
    maxy = np.ceil(maxy / res) * res
    w = int(np.ceil((maxx - minx) / res))
    h = int(np.ceil((maxy - miny) / res))
    transform = from_origin(minx, maxy, res, res)
    mask = rasterize([(g, 1) for g in batas.geometry], out_shape=(h, w), transform=transform,
                     fill=0, dtype="uint8").astype(bool)
    return dict(h=h, w=w, transform=transform, crs=batas.crs, res=float(res), mask=mask)


def samakan_raster(f, grid, kategorik=False):
    """Reproject + resample raster upload ke grid acuan (CRS apa pun -> CRS grid)."""
    with MemoryFile(f.getvalue()) as mf, mf.open() as src:
        if src.crs is None:
            raise ValueError(f"Raster '{getattr(f, 'name', '')}' tidak punya CRS.")
        dst = np.full((grid["h"], grid["w"]), np.nan, dtype="float32")
        reproject(source=rasterio.band(src, 1), destination=dst, src_nodata=src.nodata,
                  dst_transform=grid["transform"], dst_crs=grid["crs"], dst_nodata=np.nan,
                  resampling=Resampling.mode if kategorik else Resampling.bilinear)
    # nodata yang tidak terdeklarasi di metadata (mis. -3.4e38, -9999, 3.4e38)
    dst[(np.abs(dst) > 1e20) | (dst <= -9998)] = np.nan
    return dst


def isi_nan_terdekat(a):
    m = np.isnan(a)
    if m.all() or not m.any():
        return a
    idx = ndimage.distance_transform_edt(m, return_distances=False, return_indices=True)
    return a[tuple(idx)]


def hitung_slope(dem, res):
    d = isi_nan_terdekat(dem)
    dy, dx = np.gradient(d, res)
    return np.degrees(np.arctan(np.hypot(dx, dy))).astype("float32")


def titik_ke_piksel(df, xcol, ycol, epsg, grid):
    """Titik CSV (CRS apa pun) -> indeks piksel pada grid. Atribut asli CSV dipertahankan."""
    d = df.copy().reset_index(drop=True)
    d[xcol] = pd.to_numeric(d[xcol], errors="coerce")
    d[ycol] = pd.to_numeric(d[ycol], errors="coerce")
    d = d.dropna(subset=[xcol, ycol]).reset_index(drop=True)
    n_awal = len(d)
    g = gpd.GeoDataFrame(d, geometry=gpd.points_from_xy(d[xcol], d[ycol]), crs=f"EPSG:{epsg}")
    g_grid = g.to_crs(grid["crs"])          # <- konversi 4326 -> CRS grid (mis. 32749)
    g_wgs = g.to_crs("EPSG:4326")
    t = grid["transform"]
    cols = np.floor((g_grid.geometry.x.values - t.c) / grid["res"]).astype(int)
    rows = np.floor((t.f - g_grid.geometry.y.values) / grid["res"]).astype(int)
    ok = (rows >= 0) & (rows < grid["h"]) & (cols >= 0) & (cols < grid["w"])
    out = pd.DataFrame(d.drop(columns="geometry", errors="ignore"))
    out["_r"], out["_c"] = rows, cols
    out["_lon"], out["_lat"] = g_wgs.geometry.x.values, g_wgs.geometry.y.values
    return out[ok].reset_index(drop=True), n_awal


def ke_wgs84(arr, grid):
    """Reproject array hasil (CRS grid) ke EPSG:4326 untuk ditampilkan di peta web."""
    t = grid["transform"]
    h, w = arr.shape
    left, bottom, right, top = array_bounds(h, w, t)
    dt, dw, dh = calculate_default_transform(grid["crs"], "EPSG:4326", w, h, left, bottom, right, top)
    dst = np.full((dh, dw), np.nan, dtype="float32")
    reproject(arr.astype("float32"), dst, src_transform=t, src_crs=grid["crs"], src_nodata=np.nan,
              dst_transform=dt, dst_crs="EPSG:4326", dst_nodata=np.nan, resampling=Resampling.nearest)
    west, north = dt.c, dt.f
    east, south = west + dw * dt.a, north + dh * dt.e
    return dst, (south, west, north, east)


# =====================================================================
# 2. PIPELINE ANALISIS
# =====================================================================
def bangun_X(kontinu, lc, kelas_lc):
    X = pd.DataFrame(kontinu)
    for c in kelas_lc:
        X[f"LC_{c}"] = (lc == c).astype("uint8")
    return X


def klasifikasikan(prob, valid, metode):
    p = prob[valid]
    if metode.startswith("Kuantil"):
        batas = np.quantile(p, [0.2, 0.4, 0.6, 0.8])
    else:
        batas = np.array([0.2, 0.4, 0.6, 0.8])
    kelas = np.zeros(prob.shape, dtype="uint8")
    kelas[valid] = np.digitize(p, batas) + 1
    return kelas, batas


def jalankan(df, xcol, ycol, epsg_csv, kab_f, dem_f, lc_f, slope_f, jarak_f, epsg_target,
             res, buffer_m, rasio, n_pohon, max_depth, blok_km, metode_kelas, seed,
             progress=lambda pct, msg: None):
    rng = np.random.default_rng(seed)

    progress(3, "Membaca batas kabupaten...")
    batas = baca_vektor_zip(kab_f).to_crs(f"EPSG:{epsg_target}")
    grid = buat_grid(batas, res)
    progress(8, "Grid acuan dibuat")

    progress(10, "Menyamakan raster DEM...")
    dem = samakan_raster(dem_f, grid)
    progress(16, "Menyamakan raster tutupan lahan...")
    lc = samakan_raster(lc_f, grid, kategorik=True)
    progress(22, "Menyiapkan slope...")
    slope = samakan_raster(slope_f, grid) if slope_f is not None else hitung_slope(dem, res)
    progress(28, "Menyamakan raster jarak sungai...")
    jarak = samakan_raster(jarak_f, grid)

    kontinu = {"elevasi": dem, "slope": slope, "jarak_sungai": jarak}
    valid = grid["mask"] & np.isfinite(lc)
    for a in kontinu.values():
        valid &= np.isfinite(a)
    if valid.sum() == 0:
        m = grid["mask"]
        lap = [f"area kabupaten = {int(m.sum())} piksel"]
        for nama, a in [("DEM", dem), ("tutupan lahan", lc), ("slope", slope), ("jarak sungai", jarak)]:
            lap.append(f"{nama}: {int((m & np.isfinite(a)).sum())} piksel terisi")
        raise ValueError("Tidak ada piksel valid (irisan semua layer kosong). Rincian -> " + "; ".join(lap)
                         + ". Layer dengan 0 piksel terisi = penyebabnya (cek CRS/cakupan/nodata layer itu); "
                           "jika area kabupaten = 0, shapefile tidak terbaca di lokasi yang benar.")
    lc = np.where(valid, np.round(lc), np.nan)
    kelas_lc = sorted(int(v) for v in np.unique(lc[valid]))

    progress(34, "Memproses titik longsor...")
    titik, n_awal = titik_ke_piksel(df, xcol, ycol, epsg_csv, grid)
    keep = valid[titik["_r"].values, titik["_c"].values]
    n_dalam = int(keep.sum())
    titik = titik[keep].drop_duplicates(["_r", "_c"]).reset_index(drop=True)
    pr, pc = titik["_r"].values, titik["_c"].values
    if len(pr) < 20:
        raise ValueError(f"Titik longsor valid hanya {len(pr)}. Minimal ~20 (idealnya >100).")
    info_titik = dict(awal=n_awal, dalam_area=n_dalam, unik=len(pr), di_luar=n_awal - n_dalam)

    progress(40, "Mengambil sampel pseudo-absence...")
    pres = np.zeros(valid.shape, bool)
    pres[pr, pc] = True
    dist_p = ndimage.distance_transform_edt(~pres) * res
    cand = np.argwhere(valid & (dist_p > buffer_m))
    n_abs = min(len(cand), int(len(pr) * rasio))
    sel = cand[rng.choice(len(cand), n_abs, replace=False)]
    rr = np.concatenate([pr, sel[:, 0]])
    cc = np.concatenate([pc, sel[:, 1]])
    y = np.concatenate([np.ones(len(pr), int), np.zeros(n_abs, int)])
    X = bangun_X({k: v[rr, cc] for k, v in kontinu.items()}, lc[rr, cc], kelas_lc)

    t = grid["transform"]
    xs = t.c + (cc + 0.5) * res
    ys = t.f - (rr + 0.5) * res
    gid = pd.factorize(pd.Series((xs // (blok_km * 1000)).astype(int).astype(str) + "_"
                                 + (ys // (blok_km * 1000)).astype(int).astype(str)))[0]
    n_blok = len(np.unique(gid))
    if n_blok < 3:
        raise ValueError("Ukuran blok terlalu besar: jumlah blok spasial < 3. Perkecil ukuran blok.")

    def buat_rf():
        return RandomForestClassifier(n_estimators=n_pohon, max_depth=max_depth, min_samples_leaf=3,
                                      class_weight="balanced", n_jobs=-1, random_state=seed)

    k = min(5, n_blok)
    oof = np.full(len(y), np.nan)
    auc_fold = []
    for i, (tr, te) in enumerate(GroupKFold(n_splits=k).split(X, y, gid)):
        progress(45 + int(30 * i / k), f"Spatial block CV: fold {i + 1}/{k}...")
        if len(np.unique(y[tr])) < 2:
            continue
        m = buat_rf().fit(X.iloc[tr], y[tr])
        oof[te] = m.predict_proba(X.iloc[te])[:, 1]
        if len(np.unique(y[te])) == 2:
            auc_fold.append(roc_auc_score(y[te], oof[te]))
    ok = ~np.isnan(oof)
    auc_all = roc_auc_score(y[ok], oof[ok])
    fpr, tpr, _ = roc_curve(y[ok], oof[ok])

    progress(78, "Melatih model akhir...")
    model = buat_rf().fit(X, y)
    idx = np.flatnonzero(valid.ravel())
    prob = np.full(valid.size, np.nan, dtype="float32")
    for i in range(0, len(idx), 200_000):
        progress(80 + int(12 * i / len(idx)), "Memprediksi seluruh kabupaten...")
        sl = idx[i:i + 200_000]
        Xp = bangun_X({k_: v.ravel()[sl] for k_, v in kontinu.items()}, lc.ravel()[sl], kelas_lc)
        prob[sl] = model.predict_proba(Xp)[:, 1]
    prob = prob.reshape(valid.shape)

    progress(93, "Klasifikasi kelas kerawanan...")
    kelas, batas_kelas = klasifikasikan(prob, valid, metode_kelas)

    imp = pd.Series(model.feature_importances_, index=X.columns)
    imp_gab = pd.concat([imp[[c for c in X.columns if not c.startswith("LC_")]],
                         pd.Series({"tutupan_lahan": imp[[c for c in X.columns if c.startswith("LC_")]].sum()})])
    imp_gab = imp_gab.sort_values()

    sampel = X.copy()
    sampel.insert(0, "label", y)
    sampel.insert(1, "x", xs)
    sampel.insert(2, "y", ys)
    sampel["lc_kode"] = lc[rr, cc].astype(int)

    titik["_kelas"] = kelas[pr, pc]
    titik["_indeks"] = prob[pr, pc]

    progress(96, "Menyiapkan peta interaktif...")
    kelas_f = np.where(kelas == 0, np.nan, kelas).astype("float32")
    kelas_w, bounds = ke_wgs84(kelas_f, grid)
    prob_w, _ = ke_wgs84(prob, grid)
    pv = prob[valid]
    prob_sample = rng.choice(pv, size=min(100_000, len(pv)), replace=False)

    progress(100, "Selesai")
    return dict(grid=grid, batas=batas, prob=prob, kelas=kelas, valid=valid, pr=pr, pc=pc,
                auc_all=auc_all, auc_fold=auc_fold, fpr=fpr, tpr=tpr, imp=imp_gab,
                info_titik=info_titik, n_abs=n_abs, n_blok=n_blok, kelas_lc=kelas_lc,
                batas_kelas=batas_kelas, sampel=sampel, k=k, titik=titik,
                kelas_w=kelas_w, prob_w=prob_w, bounds=bounds, prob_sample=prob_sample,
                metode_kelas=metode_kelas)


# =====================================================================
# 3. OUTPUT: PETA INTERAKTIF (FOLIUM), GRAFIK (PLOTLY), TABEL, UNDUH
# =====================================================================
def rgba_kelas(kelas_w, tampil, alpha):
    out = np.zeros(kelas_w.shape + (4,), np.uint8)
    for k, c in enumerate(WARNA_KELAS, 1):
        if k in tampil:
            rgb = [int(c[i:i + 2], 16) for i in (1, 3, 5)]
            out[kelas_w == k] = rgb + [int(255 * alpha)]
    return out


def rgba_prob(prob_w, kelas_w, tampil, alpha):
    cmap = plt.get_cmap("RdYlGn_r")
    out = (cmap(np.clip(np.nan_to_num(prob_w), 0, 1)) * 255).astype(np.uint8)
    boleh = np.isin(kelas_w, list(tampil))
    out[..., 3] = np.where(boleh, int(255 * alpha), 0)
    return out


def png_uri(rgba):
    buf = io.BytesIO()
    Image.fromarray(rgba, "RGBA").save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def bangun_peta(h, tampil, alpha, tampil_titik):
    s, w, n, e = h["bounds"]
    m = folium.Map(location=[(s + n) / 2, (w + e) / 2], zoom_start=10, tiles=None, control_scale=True)
    folium.TileLayer("OpenStreetMap", name="OpenStreetMap").add_to(m)
    folium.TileLayer("https://tile.opentopomap.org/{z}/{x}/{y}.png", attr="OpenTopoMap (CC-BY-SA)",
                     name="Peta topografi (OpenTopoMap)").add_to(m)
    folium.TileLayer("https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
                     attr="Esri World Imagery", name="Citra satelit (Esri)").add_to(m)
    folium.raster_layers.ImageOverlay(image=png_uri(rgba_kelas(h["kelas_w"], tampil, alpha)),
                                      bounds=[[s, w], [n, e]], name="Kelas kerawanan", zindex=3).add_to(m)
    folium.raster_layers.ImageOverlay(image=png_uri(rgba_prob(h["prob_w"], h["kelas_w"], tampil, alpha)),
                                      bounds=[[s, w], [n, e]], name="Indeks kerawanan (0-1)",
                                      show=False, zindex=3).add_to(m)
    folium.GeoJson(h["batas"].to_crs("EPSG:4326").to_json(), name="Batas kabupaten",
                   style_function=lambda _: {"fill": False, "color": "#134e4a", "weight": 2}).add_to(m)
    if tampil_titik:
        fg = folium.FeatureGroup(name="Titik longsor")
        tt = h["titik"]
        kolom = [c for c in tt.columns if not c.startswith("_")][:8]
        for _, r in tt.iterrows():
            isi = "<br>".join(f"<b>{html.escape(str(c))}</b>: {html.escape(str(r[c]))}"
                              for c in kolom if pd.notna(r[c]))
            isi += (f"<hr style='margin:4px 0'><b>Kelas</b>: {LABEL_KELAS[int(r['_kelas']) - 1]}"
                    f"<br><b>Indeks</b>: {r['_indeks']:.3f}")
            folium.CircleMarker([r["_lat"], r["_lon"]], radius=4, color="#111827", weight=1,
                                fill=True, fill_color="#ffffff", fill_opacity=0.95,
                                tooltip=f"{LABEL_KELAS[int(r['_kelas']) - 1]} ({r['_indeks']:.2f})",
                                popup=folium.Popup(isi, max_width=280)).add_to(fg)
        fg.add_to(m)
    plugins.Fullscreen().add_to(m)
    plugins.MousePosition(position="bottomright", num_digits=5).add_to(m)
    plugins.MiniMap(toggle_display=True, position="bottomright").add_to(m)
    folium.LayerControl(collapsed=False).add_to(m)
    legenda = ("<div style='position:fixed;bottom:28px;left:12px;z-index:9999;background:white;"
               "padding:8px 12px;border-radius:10px;box-shadow:0 2px 10px rgba(0,0,0,.35);"
               "font:12px IBM Plex Sans,Segoe UI,sans-serif'>"
               "<b>Kerawanan longsor</b><br>"
               + "".join(f"<span style='background:{c};width:13px;height:13px;display:inline-block;"
                         f"margin-right:6px;border:1px solid #666'></span>{l}<br>"
                         for c, l in zip(WARNA_KELAS, LABEL_KELAS)) + "</div>")
    m.get_root().header.add_child(folium.Element(f"<link rel='stylesheet' href='{html.escape(FONT_URL)}'>"))
    m.get_root().html.add_child(folium.Element(legenda))
    m.fit_bounds([[s, w], [n, e]])
    return m


def tata_plotly(fig, tinggi=420):
    fig.update_layout(template="plotly_white", height=tinggi, margin=dict(l=10, r=10, t=50, b=10),
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      font=dict(color="#1f2937", family="IBM Plex Sans, Segoe UI, Arial, sans-serif", size=13),
                      title_font=dict(size=18, color="#1e3a5f", family="Playfair Display, Georgia, serif"),
                      hoverlabel=dict(font_size=13, font_family="IBM Plex Sans, Segoe UI, Arial, sans-serif"))
    return fig


def tabel_kelas(h):
    g, kelas = h["grid"], h["kelas"]
    luas_total = (kelas > 0).sum()
    rows = []
    for k in range(1, 6):
        n_pix = (kelas == k).sum()
        n_pt = int((kelas[h["pr"], h["pc"]] == k).sum())
        p_luas = 100 * n_pix / luas_total
        p_pt = 100 * n_pt / len(h["pr"])
        rows.append({"Kelas": LABEL_KELAS[k - 1],
                     "Luas (km2)": round(n_pix * g["res"] ** 2 / 1e6, 2),
                     "Luas (%)": round(p_luas, 1), "Titik longsor": n_pt, "Titik (%)": round(p_pt, 1),
                     "Rasio titik%/luas%": round(p_pt / p_luas, 2) if p_luas > 0 else np.nan})
    return pd.DataFrame(rows)


def fig_roc(h):
    f = go.Figure()
    f.add_trace(go.Scatter(x=h["fpr"], y=h["tpr"], mode="lines", fill="tozeroy", name=f"AUC = {h['auc_all']:.3f}",
                           line=dict(color=WARNA_P, width=3), fillcolor="rgba(30,58,95,.12)",
                           hovertemplate="FPR %{x:.3f}<br>TPR %{y:.3f}<extra></extra>"))
    f.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Acak (0,5)",
                           line=dict(color="#94a3b8", dash="dash")))
    f.update_layout(title=f"Kurva ROC - spatial block CV ({h['k']}-fold, {h['n_blok']} blok)",
                    xaxis_title="False positive rate", yaxis_title="True positive rate",
                    legend=dict(x=0.6, y=0.1))
    return tata_plotly(f)


def fig_importance(h):
    f = go.Figure(go.Bar(x=h["imp"].values, y=h["imp"].index, orientation="h",
                         marker=dict(color=h["imp"].values, colorscale=[[0, "#cbd5e1"], [1, WARNA_P]]),
                         hovertemplate="%{y}: %{x:.3f}<extra></extra>"))
    f.update_layout(title="Pentingnya variabel (Random Forest)", xaxis_title="Importance")
    return tata_plotly(f)


def fig_kelas(tab):
    f = make_subplots(specs=[[{"secondary_y": True}]])
    f.add_trace(go.Bar(x=tab["Kelas"], y=tab["Luas (%)"], name="Luas (%)", marker_color="#cbd5e1"), secondary_y=False)
    f.add_trace(go.Bar(x=tab["Kelas"], y=tab["Titik (%)"], name="Titik longsor (%)", marker_color=WARNA_KELAS),
                secondary_y=False)
    f.add_trace(go.Scatter(x=tab["Kelas"], y=tab["Rasio titik%/luas%"], name="Rasio titik%/luas%", mode="lines+markers",
                           line=dict(color=WARNA_S, width=3)), secondary_y=True)
    f.update_layout(title="Luas vs titik longsor per kelas", barmode="group", legend=dict(orientation="h", y=-0.15))
    f.update_yaxes(title_text="Persen (%)", secondary_y=False)
    f.update_yaxes(title_text="Rasio", secondary_y=True, showgrid=False)
    return tata_plotly(f)


def fig_hist(h):
    f = go.Figure(go.Histogram(x=h["prob_sample"], nbinsx=50, marker_color=WARNA_P,
                               hovertemplate="Indeks %{x}<br>Jumlah piksel %{y}<extra></extra>"))
    for b, l in zip(h["batas_kelas"], LABEL_KELAS[1:]):
        f.add_vline(x=float(b), line_dash="dash", line_color="#b9382f", annotation_text=l,
                    annotation_font_size=10, annotation_position="top")
    f.update_layout(title=f"Sebaran indeks kerawanan (batas kelas: {h['metode_kelas'].split(' (')[0]})",
                    xaxis_title="Indeks kerawanan", yaxis_title="Jumlah piksel")
    return tata_plotly(f)


def fig_box(h):
    s = h["sampel"]
    var = [("elevasi", "Elevasi (m)"), ("slope", "Slope (derajat)"), ("jarak_sungai", "Jarak ke sungai (m)")]
    f = make_subplots(rows=1, cols=3, subplot_titles=[v[1] for v in var])
    for i, (v, _) in enumerate(var, 1):
        f.add_trace(go.Box(y=s.loc[s.label == 1, v], name="Longsor", marker_color="#b9382f",
                           showlegend=(i == 1), legendgroup="a"), row=1, col=i)
        f.add_trace(go.Box(y=s.loc[s.label == 0, v], name="Pseudo-absence", marker_color="#3b6ea5",
                           showlegend=(i == 1), legendgroup="b"), row=1, col=i)
    f.update_layout(title="Distribusi variabel: lokasi longsor vs pseudo-absence")
    return tata_plotly(f, 430)


def fig_lc(h):
    s = h["sampel"]
    ct = pd.crosstab(s["lc_kode"], s["label"], normalize="columns") * 100
    f = go.Figure()
    f.add_trace(go.Bar(x=ct.index.astype(str), y=ct.get(1, 0), name="Longsor", marker_color="#b9382f"))
    f.add_trace(go.Bar(x=ct.index.astype(str), y=ct.get(0, 0), name="Pseudo-absence", marker_color="#3b6ea5"))
    f.update_layout(title="Komposisi tutupan lahan (kode kelas)", barmode="group",
                    xaxis_title="Kode tutupan lahan", yaxis_title="Persen sampel (%)")
    return tata_plotly(f, 380)


def geotiff_bytes(arr, grid, dtype, nodata):
    a = np.where(np.isnan(arr), nodata, arr) if np.issubdtype(arr.dtype, np.floating) else arr
    profile = dict(driver="GTiff", height=grid["h"], width=grid["w"], count=1, dtype=dtype,
                   crs=grid["crs"], transform=grid["transform"], nodata=nodata, compress="lzw")
    with MemoryFile() as mf:
        with mf.open(**profile) as dst:
            dst.write(a.astype(dtype), 1)
        return mf.read()


def _rgb(hex_):
    """'#1e3a5f' -> '30,58,95' (dipakai untuk rgba() di CSS kartu KPI)."""
    h = hex_.lstrip("#")
    return ",".join(str(int(h[i:i + 2], 16)) for i in (0, 2, 4))


def _angka_valid(x):
    try:
        return x is not None and math.isfinite(float(x))
    except (TypeError, ValueError):
        return False


def kpi_animasi(items):
    """Kartu KPI berefek: muncul bertahap, angka count-up + 'pop', bar terisi + kilau, titik denyut,
    orb napas, spotlight mengikuti kursor, tilt 3D, dan kilau saat hover."""
    kartu = ""
    for i, (ikon, label, nilai, desimal, warna, ket, pct) in enumerate(items):
        if _angka_valid(nilai):
            v = float(nilai)
            # teks akhir sudah ada di HTML; JS hanya menganimasikannya (aman jika JS dimatikan)
            val = f"<div class='vl' data-v='{v}' data-d='{int(desimal)}'>{v:.{int(desimal)}f}</div>"
        else:
            val = "<div class='vl'>-</div>"
        bar = ""
        if _angka_valid(pct):
            bar = f"<div class='bar'><i style='--w:{min(max(float(pct), 0), 100):.1f}%'></i></div>"
        ic = f"<span class='ic'>{html.escape(ikon)}</span>" if ikon else ""
        kartu += (f"<div class='k' style='--c:{warna};--rgb:{_rgb(warna)};--d:{i * 0.12:.2f}s'>"
                  f"<div class='orb'></div>"
                  f"<div class='lb'><span class='dot'></span>{ic}<span>{html.escape(label)}</span></div>{val}"
                  f"<div class='ket'>{html.escape(ket)}</div>{bar}</div>")
    doc = """
<style>
@import url('__FONT_URL__');
*{box-sizing:border-box}
body{margin:0;padding:10px 6px 30px;background:transparent;font-family:__F_ISI__}
.g{display:grid;grid-template-columns:repeat(4,1fr);gap:18px}

/* kartu: kaca terang di atas latar berwarna */
.k{--mx:50%;--my:50%;position:relative;overflow:hidden;border-radius:16px;padding:18px 20px 16px;
  background:linear-gradient(160deg,rgba(255,255,255,.97),rgba(238,245,251,.90));
  border:1px solid rgba(255,255,255,.95);border-top:4px solid var(--c);
  box-shadow:0 2px 6px rgba(15,39,66,.08),0 12px 26px -10px rgba(15,39,66,.22);
  animation:masuk .85s cubic-bezier(.2,.8,.2,1) var(--d) backwards;
  transition:transform .18s ease-out,box-shadow .3s ease;will-change:transform}
.k:hover{box-shadow:0 6px 14px rgba(15,39,66,.10),0 28px 46px -14px rgba(var(--rgb),.45)}
.k>*{position:relative;z-index:1}

/* spotlight mengikuti kursor + kilau saat hover */
.k::before{content:"";position:absolute;inset:0;z-index:0;opacity:0;transition:opacity .3s;pointer-events:none;
  background:radial-gradient(240px circle at var(--mx) var(--my),rgba(var(--rgb),.16),transparent 65%)}
.k:hover::before{opacity:1}
.k::after{content:"";position:absolute;z-index:0;top:0;left:-75%;width:50%;height:100%;pointer-events:none;
  background:linear-gradient(100deg,transparent,rgba(255,255,255,.75),transparent);transform:skewX(-20deg)}
.k:hover::after{left:135%;transition:left .85s ease}

/* orb sudut yang "bernapas" */
.k>.orb{position:absolute;z-index:0;right:-34px;top:-34px;width:120px;height:120px;border-radius:50%;
  background:radial-gradient(circle,rgba(var(--rgb),.20),transparent 70%);animation:napas 4.8s ease-in-out infinite}

.lb{display:flex;align-items:flex-start;gap:8px;font-size:.70rem;font-weight:600;color:#475569;line-height:1.3;
  text-transform:uppercase;letter-spacing:.08em;min-height:2.6em}
.dot{flex:none;position:relative;width:8px;height:8px;margin-top:.22em;border-radius:50%;background:var(--c)}
.dot::after{content:"";position:absolute;inset:0;border-radius:50%;background:var(--c);animation:denyut 2.2s ease-out infinite}
.ic{flex:none}

.vl{display:inline-block;transform-origin:left center;margin-top:6px;color:var(--c);
  font-size:2.4rem;font-weight:700;line-height:1.1;letter-spacing:-.015em;
  font-variant-numeric:lining-nums tabular-nums}
.vl.done{animation:pop .55s ease}
.ket{font-size:.78rem;font-weight:400;color:#475569;margin-top:3px}

.bar{height:6px;border-radius:6px;background:rgba(var(--rgb),.15);margin-top:13px;overflow:hidden}
.bar i{display:block;position:relative;overflow:hidden;height:100%;width:var(--w);border-radius:6px;
  background:linear-gradient(90deg,rgba(var(--rgb),.70),var(--c));
  animation:isi 1.5s cubic-bezier(.2,.8,.2,1) calc(var(--d) + .3s) backwards}
.bar i::after{content:"";position:absolute;inset:0;transform:translateX(-100%);
  background:linear-gradient(90deg,transparent,rgba(255,255,255,.6),transparent);
  animation:kilau 2.8s ease-in-out 2s infinite}

@keyframes masuk{from{opacity:0;transform:translateY(24px) scale(.96)}}
@keyframes isi{from{width:0}}
@keyframes denyut{0%{transform:scale(1);opacity:.55}100%{transform:scale(3.4);opacity:0}}
@keyframes napas{0%,100%{transform:scale(1);opacity:.95}50%{transform:scale(1.28);opacity:.55}}
@keyframes kilau{0%{transform:translateX(-100%)}55%,100%{transform:translateX(100%)}}
@keyframes pop{0%{transform:scale(1)}40%{transform:scale(1.09)}100%{transform:scale(1)}}
@media (max-width:760px){.g{grid-template-columns:repeat(2,1fr)}}
@media (prefers-reduced-motion:reduce){.k,.k *,.bar i,.bar i::after,.dot::after{animation:none !important}}
</style>
<div class="g">__KARTU__</div>
<script>
(function(){
  var kurang=window.matchMedia&&window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  document.querySelectorAll('.vl[data-v]').forEach(function(el,i){
    var v=parseFloat(el.dataset.v), d=parseInt(el.dataset.d,10);
    if(!isFinite(v)||kurang) return;               /* teks akhir sudah terpasang */
    el.textContent=(0).toFixed(d);
    var dur=1700, t0=null;
    function f(t){
      if(t0===null) t0=t;
      var p=Math.min((t-t0)/dur,1), e=1-Math.pow(1-p,4);
      el.textContent=(v*e).toFixed(d);
      if(p<1){ requestAnimationFrame(f); }
      else { el.textContent=v.toFixed(d); el.classList.add('done'); }
    }
    setTimeout(function(){ requestAnimationFrame(f); }, i*120+250);
  });
  document.querySelectorAll('.k').forEach(function(k){
    k.addEventListener('mousemove',function(ev){
      var r=k.getBoundingClientRect(), x=ev.clientX-r.left, y=ev.clientY-r.top;
      k.style.setProperty('--mx',x+'px'); k.style.setProperty('--my',y+'px');
      if(kurang) return;
      var rx=((y/r.height)-.5)*-9, ry=((x/r.width)-.5)*9;
      k.style.transform='perspective(800px) rotateX('+rx.toFixed(2)+'deg) rotateY('+ry.toFixed(2)+'deg) translateY(-5px)';
    });
    k.addEventListener('mouseleave',function(){
      k.style.transform='';
      k.style.setProperty('--mx','50%'); k.style.setProperty('--my','50%');
    });
  });
})();
</script>
""".replace("__KARTU__", kartu).replace("__FONT_URL__", html.escape(FONT_URL, quote=False)).replace("__F_ISI__", FONT_ISI)
    components.html(doc, height=195)


def tampilkan(h):
    it = h["info_titik"]
    auc_rata = float(np.mean(h["auc_fold"])) if h["auc_fold"] else None
    kpi_animasi([
        ("", "AUC spatial CV", h["auc_all"], 3, WARNA_P, "skor gabungan seluruh fold", h["auc_all"] * 100),
        ("", "AUC per fold (rata-rata)", auc_rata, 3, "#475569", f"{len(h['auc_fold'])} fold valid", (auc_rata or 0) * 100),
        ("", "Titik longsor dipakai", it["unik"], 0, WARNA_S, f"dari {it['awal']} titik awal", 100 * it["unik"] / max(it["awal"], 1)),
        ("", "Pseudo-absence", h["n_abs"], 0, "#b45309", f"rasio {h['n_abs'] / max(it['unik'], 1):.1f} : 1", None),
    ])

    tab1, tab2, tab3, tab4, tab5 = st.tabs(
        ["Peta interaktif", "Statistik kelas", "Evaluasi model", "Karakter variabel", "Unduh"])

    with tab1:
        a, b, c = st.columns([3, 1, 1])
        tampil_label = a.multiselect("Kelas yang ditampilkan", LABEL_KELAS, default=LABEL_KELAS)
        alpha = b.slider("Opasitas", 0.1, 1.0, 0.75, 0.05)
        c.write("")
        tampil_titik = c.checkbox("Titik longsor", value=True)
        tampil = {LABEL_KELAS.index(x) + 1 for x in tampil_label}
        peta = bangun_peta(h, tampil, alpha, tampil_titik)
        components.html(peta.get_root().render(), height=660)
        st.caption("Gunakan kontrol layer di kanan atas untuk ganti basemap dan menyalakan 'Indeks kerawanan'. "
                   "Klik titik longsor untuk melihat atribut CSV, kelas, dan indeksnya.")
        st.download_button("Unduh peta interaktif (HTML)", peta.get_root().render().encode("utf-8"),
                           "peta_kerawanan_interaktif.html", "text/html")

    tab = tabel_kelas(h)
    with tab2:
        st.plotly_chart(fig_kelas(tab), **lebar(st.plotly_chart))
        st.dataframe(tab, hide_index=True, **lebar(st.dataframe))
        st.plotly_chart(fig_hist(h), **lebar(st.plotly_chart))
        st.caption("Rasio > 1: kelas memuat lebih banyak titik longsor daripada proporsi luasnya; idealnya naik "
                   "dari Sangat Rendah ke Sangat Tinggi. Titik yang dipakai adalah titik training, sehingga "
                   "rasio ini optimistis. AUC spatial CV adalah ukuran yang lebih jujur.")

    with tab3:
        a, b = st.columns(2)
        a.plotly_chart(fig_roc(h), **lebar(st.plotly_chart))
        b.plotly_chart(fig_importance(h), **lebar(st.plotly_chart))
        if h["auc_fold"]:
            st.dataframe(pd.DataFrame({"Fold": range(1, len(h["auc_fold"]) + 1),
                                       "AUC": np.round(h["auc_fold"], 3)}), hide_index=True)
        st.caption(f"Titik: awal {it['awal']} -> dalam area & valid {it['dalam_area']} -> unik per piksel "
                   f"{it['unik']}. Importance berbasis impurity cenderung bias ke variabel kontinu; pakai "
                   "sebagai indikasi, bukan bukti kausal.")

    with tab4:
        st.plotly_chart(fig_box(h), **lebar(st.plotly_chart))
        st.plotly_chart(fig_lc(h), **lebar(st.plotly_chart))
        st.caption("Pseudo-absence adalah sampel acak lokasi yang tidak tercatat longsor, bukan lokasi yang "
                   "terbukti stabil.")

    with tab5:
        st.download_button("Indeks kerawanan (GeoTIFF)", geotiff_bytes(h["prob"], h["grid"], "float32", -9999.0),
                           "indeks_kerawanan.tif", "image/tiff")
        st.download_button("Kelas kerawanan 1-5 (GeoTIFF)", geotiff_bytes(h["kelas"], h["grid"], "uint8", 0),
                           "kelas_kerawanan.tif", "image/tiff")
        st.download_button("Tabel sampel training (CSV)", h["sampel"].to_csv(index=False).encode("utf-8"),
                           "sampel_training.csv", "text/csv")
        st.download_button("Tabel statistik kelas (CSV)", tab.to_csv(index=False).encode("utf-8"),
                           "statistik_kelas.csv", "text/csv")


# =====================================================================
# 4. TAMPILAN (CSS, LOGO)
# =====================================================================
def _kontur_uri(warna, opasitas):
    """Pola garis kontur topografi (SVG) yang bisa di-tile mulus -> data URI untuk CSS."""
    garis = ""
    for i, amp in enumerate([26, 18, 30, 22, 28, 16, 24]):
        y = 17 + i * 34
        garis += f"<path d='M0 {y} Q150 {y - amp} 300 {y} T600 {y}'/>"
    svg = (f"<svg xmlns='http://www.w3.org/2000/svg' width='600' height='238' viewBox='0 0 600 238' fill='none' "
           f"stroke='{warna}' stroke-opacity='{opasitas}' stroke-width='1.3'>{garis}</svg>")
    return "data:image/svg+xml;utf8," + quote(svg)


CSS = """
<style>
@import url('__FONT_URL__');
:root, html { color-scheme: light; }

/* ---------- LATAR: gradien berwarna + kontur topografi (tidak putih) ---------- */
.stApp {
  background:
    url("__TOPO__") 0 0 / 600px 238px repeat,
    radial-gradient(900px 520px at 6% -8%,  rgba(20,184,166,.22), transparent 62%),
    radial-gradient(800px 520px at 100% 2%, rgba(59,130,246,.20), transparent 60%),
    radial-gradient(900px 600px at 55% 110%, rgba(245,158,11,.14), transparent 62%),
    linear-gradient(155deg, #d9e7f4 0%, #cfe3ec 48%, #dbece8 100%) !important;
  background-attachment: fixed !important;
  font-family: __F_ISI__;
}
[data-testid="stAppViewContainer"], [data-testid="stMain"], section.main, .main { background: transparent !important; }
[data-testid="stHeader"] { background: transparent; }

/* ---------- FONT ---------- */
.stApp :is(p,label,li,td,th,button,input,textarea,small,summary,div[data-testid="stMarkdownContainer"]) {
        font-family: __F_ISI__ !important; }
.stApp, .stApp p, .stApp li { color:#1f2937; font-size:.95rem; }
.stApp :is(h1,h2,h3,h4) { font-family: __F_JUDUL__ !important; color:#1e3a5f; font-weight:700; letter-spacing:.002em; }
[data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] p { color:#475569; font-size:.84rem; }

/* ---------- SIDEBAR ---------- */
[data-testid="stSidebar"] {
  background:
    url("__TOPO__") 0 0 / 600px 238px repeat,
    linear-gradient(180deg, #d2e3f4 0%, #c1d8ee 52%, #b3d1e6 100%) !important;
  border-right:1px solid #a7c1dc; box-shadow:4px 0 26px rgba(30,58,95,.12); }
[data-testid="stSidebar"] > div, [data-testid="stSidebarContent"], [data-testid="stSidebarUserContent"] { background:transparent !important; }
[data-testid="stSidebar"] h2 { font-family: __F_ISI__ !important; font-size:.8rem; font-weight:700; text-transform:uppercase;
        letter-spacing:.1em; color:#1e3a5f; border-bottom:2px solid __S__; padding-bottom:6px; margin-top:.8rem; }
[data-testid="stWidgetLabel"] p, .stApp label { color:#1e293b !important; font-size:.84rem !important; font-weight:600; }

/* ---------- WIDGET ---------- */
[data-testid="stFileUploaderDropzone"] { background:rgba(255,255,255,.78) !important; border:1.5px dashed #6f8db0 !important; border-radius:12px; }
[data-testid="stFileUploaderDropzone"] * { color:#475569 !important; font-size:.82rem; }
[data-testid="stFileUploaderDropzone"] button { background:#fff !important; border:1px solid __P__ !important; border-radius:8px; }
[data-testid="stFileUploaderDropzone"] button * { color:__P__ !important; font-weight:600; }
div[data-baseweb="input"], div[data-baseweb="base-input"], div[data-baseweb="select"] > div { background:rgba(255,255,255,.92) !important; border-color:#b4c6da !important; border-radius:8px; }
div[data-baseweb="input"] input, div[data-baseweb="base-input"] input, div[data-baseweb="select"] * { color:#1f2937 !important; -webkit-text-fill-color:#1f2937 !important; }
[data-testid="stNumberInput"] button { background:#e8eff7 !important; color:#334155 !important; }
[data-testid="stAlert"] { background:rgba(255,255,255,.74) !important; border:1px solid rgba(30,58,95,.22); border-radius:12px; backdrop-filter:blur(6px); }
[data-testid="stAlert"] * { color:#1e3a5f !important; }
[data-testid="stExpander"] details { background:rgba(255,255,255,.80) !important; border:1px solid rgba(30,58,95,.16) !important; border-radius:12px; backdrop-filter:blur(6px); }
[data-testid="stExpander"] summary { background:transparent !important; border-radius:12px; }
[data-testid="stExpander"] summary * { color:#1e3a5f !important; font-weight:600; }
[data-testid="stExpander"] code { background:#e8eff7 !important; color:__P__ !important; }

/* ---------- HERO / JUDUL DASHBOARD (efek) ---------- */
.hero { position:relative; isolation:isolate; overflow:hidden; display:flex; align-items:center; flex-wrap:wrap; gap:26px;
        padding:26px 34px; border-radius:20px; margin-bottom:20px;
        background:linear-gradient(115deg, __P__ 0%, __T__ 48%, __S__ 100%); background-size:220% 220%;
        box-shadow:0 18px 40px -16px rgba(30,58,95,.55), 0 2px 8px rgba(30,58,95,.25);
        animation:hv-masuk .9s cubic-bezier(.2,.8,.2,1) both, hv-warna 16s ease-in-out infinite alternate; }
.hero, .hero * { color:#ffffff !important; }
.hero > * { position:relative; z-index:2; }
/* kontur topografi putih yang bergeser pelan */
.hero::before { content:""; position:absolute; inset:0; z-index:0; opacity:.9; pointer-events:none;
        background:url("__TOPO_W__") 0 0 / 600px 238px repeat; animation:hv-geser 60s linear infinite; }
/* kilau menyapu periodik */
.hero::after { content:""; position:absolute; z-index:1; top:0; left:-45%; width:32%; height:100%; pointer-events:none;
        background:linear-gradient(100deg, transparent, rgba(255,255,255,.22), transparent); transform:skewX(-20deg);
        animation:hv-kilau 7s ease-in-out 1.2s infinite; }
.hero-orb { position:absolute !important; z-index:0 !important; border-radius:50%; pointer-events:none; filter:blur(2px); }
.hero-orb.o1 { width:260px; height:260px; right:-60px; top:-90px;
        background:radial-gradient(circle, rgba(94,234,212,.38), transparent 68%); animation:hv-melayang 9s ease-in-out infinite; }
.hero-orb.o2 { width:200px; height:200px; right:26%; bottom:-110px;
        background:radial-gradient(circle, rgba(251,191,36,.26), transparent 68%); animation:hv-melayang 11s ease-in-out -4s infinite; }
.hero-line { position:absolute !important; z-index:3 !important; left:0; right:0; bottom:0; height:4px;
        background:linear-gradient(90deg,#14b8a6,#38bdf8,#fbbf24,#14b8a6); background-size:300% 100%; animation:hv-garis 7s linear infinite; }

.hero-logo { background:#fff; padding:9px; border-radius:18px; display:flex; align-items:center;
        animation:hv-apung 5.5s ease-in-out infinite, hv-cincin 3.2s ease-out infinite; }
.hero-logo img { display:block; height:auto; }

.hero .hero-title { font-family:__F_JUDUL__ !important; font-size:clamp(1.55rem, 2.9vw, 2.35rem); font-weight:800; line-height:1.15;
        letter-spacing:.004em; filter:drop-shadow(0 3px 8px rgba(0,0,0,.28));
        animation:hv-judul 1.1s cubic-bezier(.2,.8,.2,1) .15s both; }
@supports ((-webkit-background-clip:text) or (background-clip:text)) {
  .hero .hero-title { -webkit-text-fill-color:transparent; color:transparent !important;
        background:linear-gradient(100deg,#ffffff 0%,#ffffff 36%,#99f6e4 47%,#fde68a 53%,#ffffff 64%,#ffffff 100%);
        background-size:260% 100%; -webkit-background-clip:text; background-clip:text;
        animation:hv-judul 1.1s cubic-bezier(.2,.8,.2,1) .15s both, hv-kilap 6s ease-in-out 1.4s infinite; }
}
.hero-bar { height:3px; width:96px; border-radius:3px; margin:12px 0 12px;
        background:linear-gradient(90deg,#5eead4,#fbbf24); animation:hv-bar 1.3s cubic-bezier(.2,.8,.2,1) .45s backwards; }
.hero .chip { display:inline-block; padding:5px 14px; margin:0 9px 6px 0; border-radius:999px; font-size:.86rem; font-weight:500;
        font-family:__F_ISI__ !important; letter-spacing:.01em;
        background:rgba(255,255,255,.14); border:1px solid rgba(255,255,255,.32); backdrop-filter:blur(4px);
        animation:hv-chip .8s cubic-bezier(.2,.8,.2,1) calc(.55s + var(--i) * .16s) backwards; transition:transform .2s ease, background .2s ease; }
.hero .chip:hover { transform:translateY(-2px); background:rgba(255,255,255,.26); }

@keyframes hv-masuk  { from { opacity:0; transform:translateY(-16px) scale(.985); } }
@keyframes hv-warna  { 0% { background-position:0% 50%; } 100% { background-position:100% 50%; } }
@keyframes hv-geser  { to { background-position:600px 238px; } }
@keyframes hv-kilau  { 0% { left:-45%; } 38%,100% { left:135%; } }
@keyframes hv-melayang { 0%,100% { transform:translate(0,0); } 50% { transform:translate(-22px,16px); } }
@keyframes hv-garis  { to { background-position:300% 0; } }
@keyframes hv-apung  { 0%,100% { transform:translateY(0); } 50% { transform:translateY(-6px); } }
@keyframes hv-cincin { 0% { box-shadow:0 10px 22px rgba(0,0,0,.28), 0 0 0 0 rgba(94,234,212,.55); }
                       70%,100% { box-shadow:0 10px 22px rgba(0,0,0,.28), 0 0 0 18px rgba(94,234,212,0); } }
@keyframes hv-judul  { from { opacity:0; transform:translateY(14px); letter-spacing:.07em; } }
@keyframes hv-kilap  { 0% { background-position:100% 0; } 55%,100% { background-position:0% 0; } }
@keyframes hv-bar    { from { width:0; } }
@keyframes hv-chip   { from { opacity:0; transform:translateY(10px); } }
@media (prefers-reduced-motion:reduce) { .hero, .hero *, .hero::before, .hero::after { animation:none !important; } }

/* ---------- TAB & TOMBOL ---------- */
div[data-baseweb="tab-list"] { gap:6px; }
div[data-baseweb="tab-border"] { background-color:rgba(30,58,95,.18); }
button[data-baseweb="tab"] { font-weight:600; font-size:.92rem; border-radius:10px 10px 0 0; transition:background .2s ease; }
button[data-baseweb="tab"]:hover { background:rgba(255,255,255,.55); }
button[data-baseweb="tab"][aria-selected="true"] { background:rgba(255,255,255,.72); }
button[data-baseweb="tab"] p { color:#475569; }
button[data-baseweb="tab"][aria-selected="true"] p { color:__P__; }
div[data-baseweb="tab-highlight"] { background-color:__S__; height:3px; }
div.stButton > button, .stDownloadButton > button { background:linear-gradient(135deg, __P__ 0%, __T__ 100%); color:#fff; border:none; border-radius:10px;
        font-weight:600; padding:.55rem 1.1rem; box-shadow:0 2px 6px rgba(15,23,42,.25); transition:all .22s ease; }
div.stButton > button p, .stDownloadButton > button p { color:#fff !important; }
div.stButton > button:hover, .stDownloadButton > button:hover { background:linear-gradient(135deg, __S__ 0%, __T__ 100%); transform:translateY(-2px); color:#fff;
        box-shadow:0 10px 20px rgba(30,58,95,.35); }

/* ---------- KARTU GRAFIK / TABEL / PETA ---------- */
[data-testid="stPlotlyChart"], [data-testid="stDataFrame"] { background:rgba(255,255,255,.80); border:1px solid rgba(255,255,255,.92); border-radius:16px;
        box-shadow:0 2px 6px rgba(15,39,66,.06), 0 14px 30px -12px rgba(15,39,66,.20); padding:8px; backdrop-filter:blur(6px); }
iframe[height="660"] { border-radius:16px; border:1px solid rgba(255,255,255,.9); box-shadow:0 14px 34px -12px rgba(15,39,66,.35); }
</style>
"""


def css_final():
    return (CSS.replace("__FONT_URL__", html.escape(FONT_URL, quote=False))
               .replace("__F_JUDUL__", FONT_JUDUL).replace("__F_ISI__", FONT_ISI)
               .replace("__TOPO_W__", _kontur_uri("#ffffff", "0.10"))
               .replace("__TOPO__", _kontur_uri("#1e3a5f", "0.075"))
               .replace("__P__", WARNA_P).replace("__S__", WARNA_S).replace("__T__", WARNA_T))


def cari_logo(upload):
    """Prioritas: logo yang diunggah -> logo.png/jpg/svg di folder script."""
    if upload is not None:
        return upload.getvalue(), upload.type or "image/png"
    base = Path(__file__).resolve().parent
    for nama in LOGO_BAWAAN:
        p = base / nama
        if p.exists():
            mime = {"png": "image/png", "jpg": "image/jpeg", "jpeg": "image/jpeg",
                    "svg": "image/svg+xml"}[p.suffix[1:].lower()]
            return p.read_bytes(), mime
    return None, None


def hero(judul, sub, logo, lebar_logo):
    img = ""
    if logo[0] is not None:
        uri = f"data:{logo[1]};base64," + base64.b64encode(logo[0]).decode()
        img = f"<div class='hero-logo'><img src='{uri}' style='width:{lebar_logo}px'></div>"
    bagian = [p.strip() for p in sub.split("|") if p.strip()]
    chips = "".join(f"<span class='chip' style='--i:{i}'>{html.escape(p)}</span>" for i, p in enumerate(bagian))
    # satu baris tanpa baris kosong/indentasi: aman dari parser Markdown Streamlit
    st.markdown("<div class='hero'><div class='hero-orb o1'></div><div class='hero-orb o2'></div>"
                "<div class='hero-line'></div>" + img +
                f"<div class='hero-txt'><div class='hero-title'>{html.escape(judul)}</div>"
                f"<div class='hero-bar'></div><div class='hero-chips'>{chips}</div></div></div>",
                unsafe_allow_html=True)


# =====================================================================
# 5. ANTARMUKA STREAMLIT
# =====================================================================
def tebak_kolom(kolom, kunci, default=0):
    for i, c in enumerate(kolom):
        if any(k in c.lower() for k in kunci):
            return i
    return default


def main():
    st.set_page_config(page_title="Kerawanan Longsor", page_icon="⛰️", layout="wide")

    with st.sidebar:
        st.header("1. Data input")
        csv_f = st.file_uploader("CSV titik longsor", type=["csv"])
        kab_f = st.file_uploader("Shapefile Kabupaten Magelang (.zip)", type=["zip"])
        dem_f = st.file_uploader("DEM (GeoTIFF)", type=["tif", "tiff"])
        slope_f = st.file_uploader("Slope (GeoTIFF) - opsional, jika kosong dihitung dari DEM",
                                   type=["tif", "tiff"])
        lc_f = st.file_uploader("Tutupan lahan (GeoTIFF, kode kelas integer)", type=["tif", "tiff"])
        jarak_f = st.file_uploader("Jarak ke sungai (GeoTIFF)", type=["tif", "tiff"])

        df, xcol, ycol, epsg_csv = None, None, None, 4326
        if csv_f is not None:
            df = pd.read_csv(csv_f, sep=None, engine="python")
            kol = list(df.columns)
            xcol = st.selectbox("Kolom X / Longitude", kol, index=tebak_kolom(kol, ["lon", "long", "bujur"], 0))
            ycol = st.selectbox("Kolom Y / Latitude", kol,
                                index=tebak_kolom(kol, ["lat", "lintang"], min(1, len(kol) - 1)))
            epsg_csv = st.number_input("EPSG koordinat CSV", value=4326, step=1)

        st.header("2. Parameter")
        epsg_target = st.number_input("EPSG analisis (proyeksi metrik)", value=32749, step=1,
                                      help="32749 = UTM 49S, cocok untuk Magelang")
        res = st.slider("Resolusi grid (m)", 30, 250, 100, 10,
                        help="Makin kecil makin detail tetapi makin lambat")
        buffer_m = st.slider("Jarak minimum pseudo-absence dari titik longsor (m)", 0, 2000, 500, 100)
        rasio = st.slider("Rasio absence : presence", 1, 3, 1)
        blok_km = st.slider("Ukuran blok spatial CV (km)", 2, 15, 5)
        n_pohon = st.slider("Jumlah pohon RF", 100, 1000, 300, 50)
        max_depth = st.slider("Kedalaman maksimum pohon", 3, 30, 10)
        metode_kelas = st.selectbox("Klasifikasi 5 kelas", ["Kuantil (20% tiap kelas)", "Interval sama (0-1)"])
        seed = st.number_input("Random seed", value=42, step=1)
        tombol = st.button("Jalankan analisis", type="primary", **lebar(st.button))
        slot = st.empty()  # progress bar 0-100%

    st.markdown(css_final(), unsafe_allow_html=True)
    hero(JUDUL, SUBJUDUL, cari_logo(None), LEBAR_LOGO)

    def progress(pct, msg):
        slot.progress(min(max(pct, 0), 100) / 100, text=f"{pct}% | {msg}")

    if tombol:
        kurang = [n for n, v in [("CSV", csv_f), ("Shapefile kabupaten", kab_f), ("DEM", dem_f),
                                 ("Tutupan lahan", lc_f), ("Jarak sungai", jarak_f)] if v is None]
        if kurang:
            st.error("Data belum lengkap: " + ", ".join(kurang))
        elif xcol == ycol:
            st.error("Kolom X dan Y tidak boleh sama.")
        else:
            try:
                progress(0, "Memulai...")
                st.session_state["hasil"] = jalankan(
                    df, xcol, ycol, int(epsg_csv), kab_f, dem_f, lc_f, slope_f, jarak_f, int(epsg_target),
                    res, buffer_m, rasio, n_pohon, max_depth, blok_km, metode_kelas, int(seed), progress)
            except Exception as e:
                st.session_state.pop("hasil", None)
                slot.empty()
                st.error(f"Gagal: {e}")

    if "hasil" in st.session_state:
        st.caption("Hasil berupa indeks kerawanan RELATIF (bukan probabilitas kejadian absolut).")
        tampilkan(st.session_state["hasil"])
    else:
        st.info("Unggah data di sidebar, atur parameter, lalu klik **Jalankan analisis**.")
        with st.expander("Format data yang diharapkan", expanded=True):
            st.markdown(
                "- **CSV**: dua kolom koordinat (mis. `Longitude`, `Latitude`), satu baris = satu kejadian longsor. "
                "Kolom lain (Desa, Kecamatan, Tanggal, ...) akan muncul di popup titik pada peta.\n"
                "- **Shapefile**: ZIP berisi `.shp .shx .dbf .prj`, wajib ada CRS.\n"
                "- **Raster** (DEM, slope, tutupan lahan, jarak sungai): GeoTIFF dengan CRS; boleh beda CRS dan "
                "resolusi, diselaraskan otomatis ke grid analisis.\n"
                "- **Tutupan lahan**: nilai integer kode kelas (diperlakukan sebagai kategori). Pakai data "
                "**sebelum** periode kejadian longsor.")


if __name__ == "__main__":
    main()
