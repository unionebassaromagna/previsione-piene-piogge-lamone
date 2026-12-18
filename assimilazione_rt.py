"""
assimilazione_rt.py
Gestisce l'aggiornamento in tempo reale (assimilazione) man mano che arrivano
nuove osservazioni reali di precipitazione e livelli idrometrici ARPAE SIMC:
1. Recupera piogge orarie (B13011) e livelli idrometrici (B13215) delle 9 stazioni
   del bacino Lamone-Marzeno da Allerta Meteo Emilia-Romagna (con fallback ARPAE .json.gz).
2. Sostituisce le ore passate di pioggia con l'osservato reale.
3. Applica i livelli idrometrici osservati più recenti (con eventuale sovrascrittura
   manuale dell'utente) per l'ancoraggio dolce a monte e al nodo di Faenza.
4. Aggiorna la propagazione Peak-to-Peak verso valle fino a Mezzano preservando
   i tempi di corrivazione calibrati.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Mapping, Optional, Sequence

import pandas as pd
import requests

from meteo_arpae_rt import (
    ARPAE_STORICO_BASE_URL,
    BASE_DIR,
    LAMONE_HYDRO_STATIONS,
    build_unified_rainfall_series,
    compute_areal_rainfall,
    discover_model_json_files,
    fetch_allertameteo_levels,
    fetch_allertameteo_precip,
    fetch_arpae_observed_levels,
    fetch_arpae_observed_precip,
    load_and_compute_models,
)
from modello_pioggia_livello import (
    UPSTREAM_STATIONS,
    build_all_station_curves,
    extract_propagation_rain_context,
    load_or_train_rain_level_bundle,
    predict_upstream_levels,
    to_propagation_inputs,
)
from pesi_bacino import WEIGHTS_CACHE_PATH, load_weights_cache
from propagazione_picchi import _predict_pair_level, load_propagation_model, propagate_peaks

LOWFLOW_REF_M: Dict[str, float] = {
    "Faenza": 0.40,
    "Rivalta RA": 0.45,
    "Strada Casale": 0.35,
    "Marradi": 0.30,
    "Modigliana": 0.35,
}


def _load_or_train_rain_level_bundle() -> dict:
    return load_or_train_rain_level_bundle()


def _download_current_arpae_gz(year_month: Optional[str] = None) -> bytes:
    ym = year_month or pd.Timestamp.utcnow().strftime("%Y-%m")
    url = f"{ARPAE_STORICO_BASE_URL}/{ym}.json.gz"
    resp = requests.get(url, timeout=30)
    resp.raise_for_status()
    return resp.content


def _build_empty_hydro_latest() -> Dict[str, dict]:
    return {
        st: {
            "level_m": None,
            "time_utc": None,
            "age_hours": None,
            "is_recent": False,
            "status": "mancante",
            "source": "nessuno",
        }
        for st in LAMONE_HYDRO_STATIONS
    }


def run_realtime_assimilation(
    observed_levels_now: Optional[Dict[str, Optional[float]]] = None,
    model_paths: Optional[Mapping[str, Path]] = None,
    observed_hours: int = 48,
    forecast_hours: int = 48,
    local_observed_gz: Optional[Path] = None,
    driver_stations: Sequence[str] = ("Faenza",),
    fetch_observed: bool = True,
    stale_hours: float = 3.0,
    soil_saturation_pct: Optional[float] = 50.0,
) -> dict:
    """
    Esegue un ciclo completo di assimilazione real-time (piogge + idrometri)
    e previsione monte-valle lungo il bacino del Fiume Lamone (Lamone + Marzeno).
    """
    weights = load_weights_cache(WEIGHTS_CACHE_PATH)
    if weights is None:
        raise FileNotFoundError(
            f"File pesi bacino non trovato ({WEIGHTS_CACHE_PATH}). Esegui prima pesi_bacino.py."
        )

    stations = list(weights.get("weights", {}).keys())

    # 1. Recupera piogge (B13011) e livelli idrometrici (B13215) in tempo reale:
    #    Fonte primaria = Allerta Meteo Emilia-Romagna; fallback = archivio ARPAE YYYY-MM.json.gz
    obs_areal = pd.DataFrame()
    obs_stations_df = pd.DataFrame()
    hydro_levels_df = pd.DataFrame(columns=list(LAMONE_HYDRO_STATIONS))
    hydro_latest = _build_empty_hydro_latest()
    observed_error: Optional[str] = None
    rain_observed_source = "nessuno"

    if fetch_observed:
        need_arpae_fallback = local_observed_gz is not None and local_observed_gz.exists()
        if not need_arpae_fallback:
            try:
                obs_st = fetch_allertameteo_precip(
                    stations,
                    last_hours=int(observed_hours),
                )
                if not obs_st.empty:
                    obs_stations_df = obs_st
                    obs_areal = compute_areal_rainfall(obs_st, weights_payload=weights)
                    rain_observed_source = "allerta_meteo"

                hydro_levels_df, hydro_latest = fetch_allertameteo_levels(
                    LAMONE_HYDRO_STATIONS,
                    stale_hours=stale_hours,
                )
                for st_info in hydro_latest.values():
                    st_info["source"] = "allerta_meteo" if st_info["level_m"] is not None else "nessuno"
            except Exception as exc:
                observed_error = f"Allerta Meteo non raggiungibile ({exc}); provo fallback ARPAE."
                need_arpae_fallback = True

            if obs_areal.empty or all(v["level_m"] is None for v in hydro_latest.values()):
                need_arpae_fallback = True

        if need_arpae_fallback:
            try:
                if local_observed_gz is not None and local_observed_gz.exists():
                    gz_bytes = local_observed_gz.read_bytes()
                else:
                    gz_bytes = _download_current_arpae_gz()

                if obs_areal.empty:
                    obs_st = fetch_arpae_observed_precip(
                        stations,
                        last_hours=observed_hours,
                        raw_gz_bytes=gz_bytes,
                    )
                    if not obs_st.empty:
                        obs_stations_df = obs_st
                        obs_areal = compute_areal_rainfall(obs_st, weights_payload=weights)
                        rain_observed_source = "arpae_storico"

                if all(v["level_m"] is None for v in hydro_latest.values()):
                    hydro_levels_df, hydro_latest = fetch_arpae_observed_levels(
                        LAMONE_HYDRO_STATIONS,
                        last_hours=observed_hours,
                        raw_gz_bytes=gz_bytes,
                        stale_hours=stale_hours,
                    )
                    for st_info in hydro_latest.values():
                        st_info["source"] = "arpae_auto" if st_info["level_m"] is not None else "nessuno"
            except Exception as exc:
                observed_error = f"{observed_error + ' | ' if observed_error else ''}{exc}"

    # 2. Applica eventuale sovrascrittura manuale dell'utente sui livelli osservati
    now_utc = pd.Timestamp.utcnow().tz_localize(None).floor("min")
    effective_upstream_levels: Dict[str, float] = {}
    for st in LAMONE_HYDRO_STATIONS:
        manual_val = observed_levels_now.get(st) if observed_levels_now else None
        if manual_val is not None:
            hydro_latest[st] = {
                "level_m": round(float(manual_val), 2),
                "time_utc": now_utc,
                "age_hours": 0.0,
                "is_recent": True,
                "status": "ok",
                "source": "manuale",
            }
        info = hydro_latest[st]
        if st in UPSTREAM_STATIONS and info["level_m"] is not None and info["is_recent"]:
            effective_upstream_levels[st] = float(info["level_m"])

    # 3. Cerca o carica i JSON dei modelli meteo
    if model_paths is None:
        discovered = discover_model_json_files(BASE_DIR)
        resolved_paths: Dict[str, Path] = {p.stem: p for p in discovered}
    else:
        resolved_paths = {str(k): Path(v) for k, v in model_paths.items()}

    if not resolved_paths:
        return {
            "status": "no_model_jsons",
            "model_files": [],
            "rain_observed_source": rain_observed_source,
            "observed_areal": obs_areal,
            "observed_stations": obs_stations_df,
            "observed_hours": int(len(obs_areal)),
            "observed_last_utc": obs_areal.index.max() if not obs_areal.empty else None,
            "observed_error": observed_error,
            "hydro_levels_df": hydro_levels_df,
            "hydro_latest": hydro_latest,
            "models_areal": {},
            "unified_rainfall": pd.DataFrame(),
            "upstream_curve": pd.DataFrame(),
            "upstream_peaks": {},
            "downstream_table": [],
            "by_model_propagation": {},
        }

    # 4. Calcola pioggia areale per ciascun modello + media d'ensemble
    models_areal = load_and_compute_models(
        resolved_paths,
        weights_payload=weights,
        max_hours=forecast_hours,
    )
    bundle = _load_or_train_rain_level_bundle()
    prop_model = load_propagation_model()

    def _run_scenario(fc_df: pd.DataFrame) -> dict:
        unified_s = build_unified_rainfall_series(
            observed_areal_df=obs_areal,
            forecast_areal_df=fc_df,
            observed_hours=observed_hours,
            forecast_hours=forecast_hours,
        )
        raw_curve_s, _ = predict_upstream_levels(
            unified_s,
            bundle=bundle,
            current_levels=None,
            soil_saturation_pct=soil_saturation_pct,
        )
        anchored_curve_s, peaks_s = predict_upstream_levels(
            unified_s,
            bundle=bundle,
            current_levels=effective_upstream_levels if effective_upstream_levels else None,
            soil_saturation_pct=soil_saturation_pct,
            prop_model=prop_model,
        )

        fc_mask_s = (
            unified_s["source"] == "previsto"
            if "source" in unified_s.columns
            else pd.Series(True, index=unified_s.index)
        )
        t0_s = unified_s.index[fc_mask_s][0] if fc_mask_s.any() else unified_s.index[0]
        for st, pk in peaks_s.items():
            col = f"{st}_livello_m"
            raw_t0 = float(raw_curve_s.loc[t0_s, col]) if col in raw_curve_s.columns else None
            obs_t0 = effective_upstream_levels.get(st)
            pk["raw_at_t0_m"] = round(raw_t0, 2) if raw_t0 is not None else None
            pk["obs_at_t0_m"] = round(obs_t0, 2) if obs_t0 is not None else None
            pk["obs_source"] = hydro_latest.get(st, {}).get("source", "nessuno")
            pk["bias_correction_m"] = (
                round(obs_t0 - raw_t0, 2) if (obs_t0 is not None and raw_t0 is not None) else 0.0
            )

        obs_inputs_s = to_propagation_inputs(peaks_s, stations=driver_stations)
        fz_pk_s = peaks_s.get("Faenza", {})
        rain_ctx_s = extract_propagation_rain_context(
            unified_s,
            peak_time_utc=fz_pk_s.get("peak_time_utc"),
            faenza_peak_m=fz_pk_s.get("peak_level_m"),
        )
        ds_table_s = propagate_peaks(prop_model, obs_inputs_s, rain_context=rain_ctx_s)

        manual_driver = any(peaks_s.get(drv, {}).get("obs_source") == "manuale" for drv in driver_stations)
        wave_strengths = []
        rises_now = []
        excesses_lowflow = []
        for drv in driver_stations:
            pk_drv = peaks_s.get(drv, {})
            pk_lvl = pk_drv.get("peak_level_m")
            obs_drv = pk_drv.get("obs_at_t0_m")
            lowflow_ref = LOWFLOW_REF_M.get(drv, 0.40)
            if pk_lvl is not None:
                exc = max(0.0, float(pk_lvl) - lowflow_ref)
                excesses_lowflow.append(exc)
                if obs_drv is not None:
                    r_now = max(0.0, float(pk_lvl) - float(obs_drv))
                    rises_now.append(r_now)
                    wave_strengths.append(max(exc, r_now))
                else:
                    wave_strengths.append(exc)

        is_dry_stable = (
            bool(rises_now)
            and max(rises_now) < 0.05
            and (max(excesses_lowflow) if excesses_lowflow else 0.0) < 0.20
        )
        max_wave = max(wave_strengths) if wave_strengths else None
        blend_w = 1.0 if max_wave is None else min(1.0, max_wave / 0.55)

        for row in ds_table_s:
            st_name = row["stazione"]
            h_info = hydro_latest.get(st_name, {})
            obs_lvl = h_info.get("level_m")
            row["livello_osservato_m"] = obs_lvl
            row["orario_osservato_utc"] = h_info.get("time_utc")
            row["stato_sensore"] = h_info.get("status", "mancante")
            row["fonte_osservato"] = h_info.get("source", "nessuno")

            if row["livello_m"] is None and st_name in peaks_s:
                pk_st = peaks_s[st_name]
                row["livello_m"] = pk_st["peak_level_m"]
                row["orario"] = pk_st["peak_time_utc"]
                row["stato"] = (
                    "Stabile (nessuna piena)"
                    if (obs_lvl is not None and abs(float(pk_st["peak_level_m"]) - float(obs_lvl)) < 0.05)
                    else "Stimato (ML)"
                )
                row["stazioni_guida"] = "Modello pioggia → livello"
                continue

            if row["livello_m"] is None and st_name == "Sarna" and "Strada Casale" in peaks_s:
                sc_pk = peaks_s["Strada Casale"]
                rel_sc = prop_model.get("relations", {}).get("Strada Casale", {}).get("Sarna", {})
                if rel_sc and sc_pk.get("peak_level_m") is not None:
                    raw_sarna = round(float(_predict_pair_level(rel_sc, float(sc_pk["peak_level_m"]))), 2)
                    if is_dry_stable and obs_lvl is not None:
                        row["livello_m"] = round(float(obs_lvl), 2)
                        row["stato"] = "Stabile (nessuna piena)"
                    elif obs_lvl is not None:
                        target_flood = max(float(obs_lvl), raw_sarna)
                        row["livello_m"] = round(float((1.0 - blend_w) * float(obs_lvl) + blend_w * target_flood), 2)
                        row["stato"] = "Stimato"
                    else:
                        row["livello_m"] = raw_sarna
                        row["stato"] = "Stimato"
                    if sc_pk.get("peak_time_utc") is not None:
                        lag_m_sc = int(rel_sc.get("lag_minutes", 90))
                        row["orario"] = pd.Timestamp(sc_pk["peak_time_utc"]) + pd.Timedelta(minutes=lag_m_sc)
                        row["delta_t_min"] = lag_m_sc
                    row["stazioni_guida"] = "Strada Casale (100%)"
                    continue

            if st_name in driver_stations:
                if is_dry_stable:
                    row["stato"] = "Stabile (nessuna piena)"
                elif manual_driver and obs_lvl is not None and abs(float(row["livello_m"]) - float(obs_lvl)) < 0.05:
                    row["stato"] = "Osservato (manuale)"
                else:
                    row["stato"] = "Stimato (ML)"
                row["stazioni_guida"] = "Modello pioggia → livello"
            elif obs_lvl is not None and row["livello_m"] is not None:
                raw_prop = float(row["livello_m"])
                if is_dry_stable:
                    row["livello_m"] = round(float(obs_lvl), 2)
                    row["stato"] = "Stabile (nessuna piena)"
                else:
                    target_flood = max(float(obs_lvl), raw_prop)
                    anchored_val = (1.0 - blend_w) * float(obs_lvl) + blend_w * target_flood
                    row["livello_m"] = round(float(anchored_val), 2)

        full_curve_s = build_all_station_curves(
            anchored_curve_s,
            ds_table_s,
            prop_model,
            driver_station=driver_stations[0] if driver_stations else "Faenza",
            t0_anchor=t0_s,
        )

        return {
            "unified_rainfall": unified_s,
            "upstream_curve": full_curve_s,
            "upstream_peaks": peaks_s,
            "downstream_table": ds_table_s,
        }

    by_model_propagation: Dict[str, dict] = {}
    for m_name, m_df in models_areal.items():
        by_model_propagation[m_name] = _run_scenario(m_df)

    ens_scenario = by_model_propagation["ensemble_mean"]

    return {
        "status": "ok",
        "soil_saturation_pct": soil_saturation_pct,
        "model_files": [str(p) for p in resolved_paths.values()],
        "rain_observed_source": rain_observed_source,
        "observed_areal": obs_areal,
        "observed_stations": obs_stations_df,
        "observed_hours": int(len(obs_areal)),
        "observed_last_utc": obs_areal.index.max() if not obs_areal.empty else None,
        "observed_error": observed_error,
        "hydro_levels_df": hydro_levels_df,
        "hydro_latest": hydro_latest,
        "models_areal": models_areal,
        "unified_rainfall": ens_scenario["unified_rainfall"],
        "upstream_curve": ens_scenario["upstream_curve"],
        "upstream_peaks": ens_scenario["upstream_peaks"],
        "downstream_table": ens_scenario["downstream_table"],
        "by_model_propagation": by_model_propagation,
    }
