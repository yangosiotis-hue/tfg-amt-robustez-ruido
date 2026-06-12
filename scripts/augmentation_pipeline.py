"""
augmentation_pipeline.py
========================
Pipeline de data augmentation para el TFG sobre robustez al ruido en
transcripción automática de piano (Onsets & Frames adaptado a ambientes
ruidosos reales tipo bar/concierto y captura con móvil).

ORDEN DE LAS 6 ETAPAS (físicamente coherente con la cadena de captura):
    1. EQ paramétrico       — coloración de la grabación original (fuente)
    2. Pitch shift ±10 cents — variabilidad de afinación entre pianos
    3. Ruido categorizado    — interferencia del ambiente
    4. Reverb (RIR)          — acústica del local
    5. Simulación móvil      — HPF + AGC + codec MP3 (cadena de captura)
    6. Normalización peak    — evitar clipping al guardar

Esta cadena modela: piano real → variabilidad de afinación → ruido
ambiental → reverberación de la sala → grabación con teléfono → fichero.

Versión audiomentations: 0.35.0 (la 0.38.0+ usa sintaxis Python 3.9+).
"""

from __future__ import annotations

import os
import random
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import soundfile as sf
from audiomentations import (
    ApplyImpulseResponse,
    Compose,
    HighPassFilter,
    Mp3Compression,
    Normalize,
    PitchShift,
    SevenBandParametricEQ,
)
from audiomentations.core.transforms_interface import BaseWaveformTransform


# ============================================================================
# Configuración por defecto (recalibrada 2026-05 con categoría 'ambiente')
# ============================================================================

DEFAULT_NOISE_CATEGORY_WEIGHTS: Dict[str, float] = {
    "aplausos":     0.30,   # escenario concierto
    "vitoreos":     0.20,   # escenario concierto
    "conversacion": 0.20,   # escenario bar/cafetería
    "ambiente":     0.15,   # ruido de fondo continuo (HVAC, tráfico, room tone)
    "transitorio":  0.15,   # eventos puntuales (tos, golpe, clink)
}
# Concierto (aplausos+vítores)     = 50%
# Bar (conversación)                = 20%
# Ambiente continuo                 = 15%
# Eventos puntuales como primario   = 15%
#
# Cuando la categoría primaria NO es transitorio, los transitorios pueden
# superponerse como overlay con probabilidad `p_overlay_transitorio`.


# ============================================================================
# Custom transform: ruido categorizado con muestreo ponderado y composición
# por capas (continuo + overlay de eventos)
# ============================================================================

class CategorizedBackgroundNoise(BaseWaveformTransform):
    """
    Transform de ruido aditivo con dos modos por categoría:

    1) **Modo continuo** (conversación, aplausos, vítores, ambiente):
       el clip se cicla/recorta para cubrir todo el fragmento. El ruido
       resultante está siempre sonando.

    2) **Modo eventos** (transitorio):
       se colocan N eventos puntuales (cada uno un clip distinto) en
       instantes aleatorios del fragmento. El resto del tiempo, esa capa
       está en silencio.

    Además, cuando la categoría primaria es CONTINUA, se pueden añadir
    transitorios superpuestos con probabilidad `p_overlay_transitorio`,
    a un SNR `snr_offset_overlay_db` dB *por debajo* del primario (los
    transitorios suenan más fuertes que el bed durante el evento).

    El SNR para capas en modo continuo se computa sobre el fragmento entero.
    Para capas en modo eventos se computa SOLO sobre las regiones donde hay
    evento (escala local), de modo que el SNR etiquetado refleja el solape
    real entre evento y señal.

    Categorías clasificadas como eventos están en EVENT_CATEGORIES (atributo
    de clase, override si añades nuevas categorías event-like).
    """

    supports_multichannel = False

    # Categorías que reciben tratamiento de eventos puntuales.
    # El resto se trata como ruido continuo (ciclado para cubrir el fragmento).
    EVENT_CATEGORIES = ("transitorio",)

    def __init__(
        self,
        noise_dir: str,
        category_weights: Dict[str, float] = None,
        min_snr_db: float = -2.0,
        max_snr_db: float = 25.0,
        # --- Parámetros modo eventos (cuando primario es transitorio) ---
        n_events_primary_range: tuple = (1, 4),
        # --- Parámetros overlay (transitorios sobre primario continuo) ---
        p_overlay_transitorio: float = 0.4,
        n_events_overlay_range: tuple = (1, 3),
        snr_offset_overlay_db: float = -5.0,
        # --- Probabilidad de aplicar el transform entero ---
        p: float = 0.8,
    ):
        super().__init__(p=p)
        if category_weights is None:
            category_weights = DEFAULT_NOISE_CATEGORY_WEIGHTS

        self.noise_dir = Path(noise_dir)
        self.min_snr_db = float(min_snr_db)
        self.max_snr_db = float(max_snr_db)
        self.n_events_primary_range = tuple(n_events_primary_range)
        self.p_overlay_transitorio = float(p_overlay_transitorio)
        self.n_events_overlay_range = tuple(n_events_overlay_range)
        self.snr_offset_overlay_db = float(snr_offset_overlay_db)

        # Escanear noise_dir y validar.
        self.clips_by_category: Dict[str, list] = {}
        for cat in category_weights.keys():
            cat_dir = self.noise_dir / cat
            if not cat_dir.is_dir():
                raise FileNotFoundError(
                    f"Categoría '{cat}' no encontrada en {self.noise_dir}"
                )
            wavs = sorted(cat_dir.glob("*.wav"))
            if not wavs:
                raise FileNotFoundError(f"No hay .wav en {cat_dir}")
            self.clips_by_category[cat] = [str(w) for w in wavs]

        total = sum(category_weights.values())
        self.categories = list(category_weights.keys())
        self.cat_probs = np.array(
            [category_weights[c] / total for c in self.categories]
        )

    # ------------------------------------------------------------------
    # Sorteo de parámetros (descripción de la composición)
    # ------------------------------------------------------------------

    def randomize_parameters(self, samples, sample_rate):
        super().randomize_parameters(samples, sample_rate)
        if not self.parameters["should_apply"]:
            return

        cat = str(np.random.choice(self.categories, p=self.cat_probs))
        primary_snr_db = float(np.random.uniform(self.min_snr_db, self.max_snr_db))

        composition: Dict = {
            "primary_category": cat,
            "primary_snr_db": primary_snr_db,
            "primary_mode": None,
            "primary_clip_path": None,
            "primary_events": [],   # lista de {clip_path, start_frac}
            "overlay_events": [],   # lista de {clip_path, start_frac, snr_db}
        }

        if cat in self.EVENT_CATEGORIES:
            # ---- Modo eventos: 1..N transitorios como capa primaria ----
            composition["primary_mode"] = "events"
            lo, hi = self.n_events_primary_range
            n_events = int(np.random.randint(lo, hi + 1))
            clips = self.clips_by_category[cat]
            for _ in range(n_events):
                clip_path = str(np.random.choice(clips))
                # start_frac en [0, 1) → el evento empieza en esa fracción
                # del fragmento. Si el clip se sale por el final, se trunca.
                start_frac = float(np.random.uniform(0.0, 1.0))
                composition["primary_events"].append({
                    "clip_path": clip_path,
                    "start_frac": start_frac,
                })
        else:
            # ---- Modo continuo: clip único ciclado al fragmento ----
            composition["primary_mode"] = "continuous"
            clip_path = str(np.random.choice(self.clips_by_category[cat]))
            composition["primary_clip_path"] = clip_path

            # Posible overlay de transitorios sobre el primario continuo.
            if (
                "transitorio" in self.clips_by_category
                and np.random.random() < self.p_overlay_transitorio
            ):
                lo, hi = self.n_events_overlay_range
                n_overlay = int(np.random.randint(lo, hi + 1))
                overlay_snr_db = primary_snr_db + self.snr_offset_overlay_db
                t_clips = self.clips_by_category["transitorio"]
                for _ in range(n_overlay):
                    composition["overlay_events"].append({
                        "clip_path": str(np.random.choice(t_clips)),
                        "start_frac": float(np.random.uniform(0.0, 1.0)),
                        "snr_db": overlay_snr_db,
                    })

        self.parameters["composition"] = composition

    # ------------------------------------------------------------------
    # Helpers de carga y escalado
    # ------------------------------------------------------------------

    @staticmethod
    def _load_clip(clip_path: str, target_sr: int, dtype=np.float32) -> np.ndarray:
        noise, noise_sr = sf.read(clip_path)
        if noise_sr != target_sr:
            import librosa
            noise = librosa.resample(
                noise.astype(np.float32), orig_sr=noise_sr, target_sr=target_sr
            )
        if noise.ndim > 1:
            noise = noise.mean(axis=1)
        return noise.astype(dtype)

    @staticmethod
    def _fit_noise_to_length(noise: np.ndarray, target_len: int) -> np.ndarray:
        """Cicla o recorta el ruido para que dure exactamente target_len."""
        if len(noise) == target_len:
            return noise
        if len(noise) > target_len:
            offset = np.random.randint(0, len(noise) - target_len + 1)
            return noise[offset : offset + target_len]
        n_repeats = int(np.ceil(target_len / len(noise)))
        return np.tile(noise, n_repeats)[:target_len]

    @staticmethod
    def _scale_continuous_to_snr(signal, noise, target_snr_db: float):
        """Escala 'noise' (cubre todo el fragmento) para alcanzar el SNR
        objetivo computado sobre la potencia media del fragmento entero."""
        ps = np.mean(signal ** 2) + 1e-12
        pn = np.mean(noise ** 2) + 1e-12
        pn_target = ps / (10.0 ** (target_snr_db / 10.0))
        return noise * float(np.sqrt(pn_target / pn))

    @staticmethod
    def _scale_events_to_local_snr(signal, event_track, event_regions,
                                   target_snr_db: float):
        """Escala 'event_track' para que el SNR local en las regiones de
        evento alcance el objetivo. SNR local = potencia(signal en regiones) /
        potencia(eventos en regiones)."""
        if not event_regions:
            return event_track
        sig_concat = np.concatenate([signal[s:e] for s, e in event_regions])
        ev_concat = np.concatenate([event_track[s:e] for s, e in event_regions])
        ps = np.mean(sig_concat ** 2) + 1e-12
        pe = np.mean(ev_concat ** 2) + 1e-12
        pe_target = ps / (10.0 ** (target_snr_db / 10.0))
        return event_track * float(np.sqrt(pe_target / pe))

    # ------------------------------------------------------------------
    # Aplicación
    # ------------------------------------------------------------------

    def apply(self, samples, sample_rate):
        composition = self.parameters["composition"]
        n_samples = len(samples)
        noise_track = np.zeros_like(samples)

        # ---- Capa primaria ----
        primary_snr_db = composition["primary_snr_db"]
        if composition["primary_mode"] == "continuous":
            clip = self._load_clip(
                composition["primary_clip_path"], sample_rate, samples.dtype
            )
            clip = self._fit_noise_to_length(clip, n_samples)
            clip = self._scale_continuous_to_snr(samples, clip, primary_snr_db)
            noise_track += clip
        else:  # events
            event_track = np.zeros_like(samples)
            event_regions = []
            for ev in composition["primary_events"]:
                clip = self._load_clip(ev["clip_path"], sample_rate, samples.dtype)
                if len(clip) == 0:
                    continue
                start = int(ev["start_frac"] * n_samples)
                end = min(n_samples, start + len(clip))
                if end > start:
                    event_track[start:end] += clip[: end - start]
                    event_regions.append((start, end))
            event_track = self._scale_events_to_local_snr(
                samples, event_track, event_regions, primary_snr_db
            )
            noise_track += event_track

        # ---- Capa overlay (transitorios sobre primario continuo) ----
        if composition["overlay_events"]:
            overlay_track = np.zeros_like(samples)
            overlay_regions = []
            overlay_snr_db = composition["overlay_events"][0]["snr_db"]  # mismo para todos
            for ev in composition["overlay_events"]:
                clip = self._load_clip(ev["clip_path"], sample_rate, samples.dtype)
                if len(clip) == 0:
                    continue
                start = int(ev["start_frac"] * n_samples)
                end = min(n_samples, start + len(clip))
                if end > start:
                    overlay_track[start:end] += clip[: end - start]
                    overlay_regions.append((start, end))
            overlay_track = self._scale_events_to_local_snr(
                samples, overlay_track, overlay_regions, overlay_snr_db
            )
            noise_track += overlay_track

        return samples + noise_track


# ============================================================================
# Custom transform: AGC / compresión dinámica con parámetros aleatorios
# ============================================================================

class RandomAGC(BaseWaveformTransform):
    """
    Compresión dinámica suave con threshold y ratio aleatorios.
    Modela el AGC característico de los micros de móvil.

    Implementación pura numpy (envelope follower + soft-knee compressor).
    Originalmente probamos pedalboard.Compressor, pero en Windows+Py3.8
    daba segfaults intermitentes al llamarse repetidamente dentro de
    audiomentations.Compose. La versión numpy es algo más lenta pero
    estable y suficientemente precisa para data augmentation.
    """

    supports_multichannel = False

    def __init__(
        self,
        min_threshold_db: float = -25.0,
        max_threshold_db: float = -15.0,
        min_ratio: float = 2.0,
        max_ratio: float = 4.0,
        attack_ms: float = 5.0,
        release_ms: float = 50.0,
        p: float = 0.5,
    ):
        super().__init__(p=p)
        self.min_threshold_db = float(min_threshold_db)
        self.max_threshold_db = float(max_threshold_db)
        self.min_ratio = float(min_ratio)
        self.max_ratio = float(max_ratio)
        self.attack_ms = float(attack_ms)
        self.release_ms = float(release_ms)

    def randomize_parameters(self, samples, sample_rate):
        super().randomize_parameters(samples, sample_rate)
        if not self.parameters["should_apply"]:
            return
        self.parameters["threshold_db"] = float(
            np.random.uniform(self.min_threshold_db, self.max_threshold_db)
        )
        self.parameters["ratio"] = float(
            np.random.uniform(self.min_ratio, self.max_ratio)
        )

    def apply(self, samples, sample_rate):
        from scipy.signal import lfilter

        threshold_db = self.parameters["threshold_db"]
        ratio = self.parameters["ratio"]

        x = samples.astype(np.float32, copy=False)
        abs_x = np.abs(x)

        # Envelope follower simplificado: IIR de primer orden con la
        # constante de release (la attack es muy rápida, ~5ms a 16kHz son
        # 80 muestras, el sesgo introducido es aceptable para data
        # augmentation). lfilter es vectorizado en C => ~50x más rápido
        # que un bucle Python.
        release_coeff = float(np.exp(-1.0 / (self.release_ms * 1e-3 * sample_rate)))
        b = [1.0 - release_coeff]
        a = [1.0, -release_coeff]
        env = lfilter(b, a, abs_x).astype(np.float32)

        # Ganancia por muestra según envelope (en dB)
        env_db = 20.0 * np.log10(np.maximum(env, 1e-10))
        excess_db = np.maximum(env_db - threshold_db, 0.0)
        gain_reduction_db = excess_db * (1.0 - 1.0 / ratio)
        gain = np.power(10.0, -gain_reduction_db / 20.0).astype(np.float32)

        return (x * gain).astype(samples.dtype)


# ============================================================================
# Custom transform: MP3 con corrección del desfase de cabecera del códec
# ============================================================================

class AlignedMp3Compression(Mp3Compression):
    """Mp3Compression que CORRIGE el retardo de cabecera del códec.

    El (de)codificador MP3 inserta un retardo fijo al PRINCIPIO del audio
    (encoder delay + decoder delay). Medido empíricamente con el backend
    lameenc a 16 kHz es de 1105 muestras (~69 ms), y es CONSTANTE para todo
    el rango de bitrate usado (96-192 kbps), toda longitud y todo contenido
    (verificado en scripts/experiments/verify_mp3_lag_constant.py: el lag de
    cabecera siempre sale 1105; solo varía el relleno de cola).

    Sin corregirlo, el audio comprimido queda DESPLAZADO ~69 ms respecto a las
    etiquetas MIDI: los onsets caen en frames equivocados y el onset-F1 (cuya
    tolerancia es 50 ms) se degrada. Recortando esas muestras de cabecera la
    etapa queda neutra en alineación; del relleno de cola se encarga el
    reajuste final de longitud en TrainingAugmentation.__call__.

    NOTA: el valor 1105 corresponde a sample_rate=16000 Hz (el del pipeline).
    A otra frecuencia habría que re-medirlo.
    """

    # Retardo de cabecera del códec a 16 kHz (verificado, invariante al bitrate).
    HEAD_DELAY_SAMPLES = 1105

    def apply(self, samples, sample_rate):
        out = super().apply(samples, sample_rate)
        if sample_rate == 16000 and len(out) > self.HEAD_DELAY_SAMPLES:
            out = out[self.HEAD_DELAY_SAMPLES:]
        return out


# ============================================================================
# Pipeline completo
# ============================================================================

class TrainingAugmentation:
    """
    Pipeline completo de data augmentation para training.
    Cadena físicamente coherente: fuente → ambiente → captura.
    """

    def __init__(
        self,
        noise_dir: str = "Ruidos/Ruidos_canonical_train",
        rir_dir: str = "RIR/RIRs_training",
        sample_rate: int = 16000,
        noise_category_weights: Optional[Dict[str, float]] = None,
        mp3_backend: str = "lameenc",
        seed: Optional[int] = None,
    ):
        if noise_category_weights is None:
            noise_category_weights = DEFAULT_NOISE_CATEGORY_WEIGHTS

        self.sample_rate = sample_rate
        # NOTA (reproducibilidad): NO sembramos el RNG global aquí a propósito.
        # Hacerlo en __init__ tenía dos efectos indeseados:
        #   1) Contaminaba el estado RNG global del proceso (afectaba a shuffles,
        #      init de pesos, etc.) como efecto colateral de CONSTRUIR el objeto.
        #   2) Con DataLoader(num_workers>0) todos los workers heredaban el mismo
        #      estado al hacer fork => augmentations IDÉNTICAS entre workers
        #      (menos diversidad real de la que parece).
        # La reproducibilidad se gestiona de forma centralizada: set_determinism()
        # en el proceso principal + worker_init_fn=seed_worker en cada worker.
        # Ver training_dataloader.py. (Receta oficial de PyTorch, docs
        # "Reproducibility" / "DataLoader".)
        if seed is not None:
            import warnings
            warnings.warn(
                "TrainingAugmentation(seed=...) está obsoleto y se ignora: "
                "sembrar el RNG global aquí correlacionaba los workers y "
                "contaminaba el estado global. Usa set_determinism() + "
                "worker_init_fn=seed_worker (ver training_dataloader.py).",
                DeprecationWarning,
                stacklevel=2,
            )

        # Construir lista de etapas (referencias mantenidas para benchmark/repro)
        # Probabilidades recalibradas 2026-05 para fine-tuning del checkpoint Kong:
        # subimos las etapas que el checkpoint NO ha visto (reverb, móvil) y
        # mantenemos bajas las que ya conoce o que son artificiales (MP3) o
        # caras (PitchShift). Detalle en el doc 'pipeline_augmentation_informe'.

        # EQ paramétrico: p=0.7 (era 0.5). Toda grabación real tiene coloración
        # espectral por la sala + micro + posición. El checkpoint apenas la ha
        # visto. Subir es coherente con el objetivo del fine-tuning.
        self.eq = SevenBandParametricEQ(min_gain_db=-10.0, max_gain_db=5.0, p=0.7)
        # PitchShift: p=0.5 (mantener). Es un estresor secundario (variabilidad
        # inter-piano) y, sobre todo, es el CUELLO DE BOTELLA del pipeline
        # (62% del tiempo total según benchmark). Subirlo penaliza throughput
        # sin ganancia clara.
        self.pitch = PitchShift(min_semitones=-0.1, max_semitones=0.1, p=0.5)
        # Ruido categorizado con composición por capas (continuo + overlay
        # de transitorios). Rango SNR ampliado a [-2, +25] dB para excede
        # ligeramente el rango del test set (0-20 dB), garantizando que el
        # modelo ve la región completa de SNRs durante training.
        self.noise = CategorizedBackgroundNoise(
            noise_dir=noise_dir,
            category_weights=noise_category_weights,
            min_snr_db=-2.0,
            max_snr_db=25.0,
            n_events_primary_range=(1, 4),
            p_overlay_transitorio=0.4,
            n_events_overlay_range=(1, 3),
            snr_offset_overlay_db=-5.0,
            p=0.8,
        )
        # Reverb: p=0.8 (era 0.5). El checkpoint Kong está saturado en datos
        # MAESTRO secos. Cualquier grabación real tiene RT60 >= 0.2 s. Subir
        # al 0.8 desplaza la distribución de training hacia escenarios reales.
        # El 20% sin reverb se mantiene para evitar catastrophic forgetting
        # sobre la distribución original del checkpoint.
        # ApplyImpulseResponse busca recursivamente en RIR/RIRs_training:
        # descargadas/, small_room/, medium_room/, concert_hall_small/
        self.reverb = ApplyImpulseResponse(
            ir_path=rir_dir, p=0.8, leave_length_unchanged=True
        )
        # HPF: p=0.8 (era 0.7). El "móvil" es uno de los dos escenarios
        # objetivo del TFG; el HPF aproximadamente modela la respuesta del
        # micro de móvil. Subir es coherente con la narrativa.
        self.hpf = HighPassFilter(
            min_cutoff_freq=80.0, max_cutoff_freq=150.0, p=0.8
        )
        # AGC: p=0.6 (era 0.5). La mayoría de móviles aplican AGC pero no
        # agresivamente. Subida pequeña para reflejar prevalencia real.
        self.agc = RandomAGC(
            min_threshold_db=-25.0,
            max_threshold_db=-15.0,
            min_ratio=2.0,
            max_ratio=4.0,
            p=0.6,
        )
        # MP3: p=0.3 (mantener). Las grabaciones modernas son WAV/AAC
        # mayoritariamente; MP3 es cada vez más residual. Sobreentrenar
        # artefactos MP3 sería un sesgo no físico.
        # AlignedMp3Compression corrige el desfase de cabecera del códec
        # (1105 muestras @16kHz) para no desalinear el audio del MIDI.
        self.mp3 = AlignedMp3Compression(
            min_bitrate=96, max_bitrate=192, backend=mp3_backend, p=0.3
        )
        self.norm = Normalize(p=1.0)  # peak por defecto

        # Compose para uso normal
        self.pipeline = Compose(
            [
                self.eq,        # 1. Coloración fuente
                self.pitch,     # 2. Variabilidad afinación
                self.noise,     # 3. Ruido ambiental
                self.reverb,    # 4. Acústica del local
                self.hpf,       # 5a. HPF del micro de móvil
                self.agc,       # 5b. Compresión dinámica del móvil
                self.mp3,       # 5c. Codec MP3 (compresión perceptual)
                self.norm,      # 6. Normalización peak final
            ]
        )

    def __call__(self, audio: np.ndarray) -> np.ndarray:
        # audiomentations espera float32 contiguo
        audio = np.ascontiguousarray(audio, dtype=np.float32)
        out = self.pipeline(samples=audio, sample_rate=self.sample_rate)
        # Recortar a la longitud original (lameenc puede añadir ~80 ms)
        if len(out) > len(audio):
            out = out[: len(audio)]
        elif len(out) < len(audio):
            pad = np.zeros(len(audio) - len(out), dtype=out.dtype)
            out = np.concatenate([out, pad])
        return out

    def stage_names(self) -> list:
        return [
            "EQ",
            "PitchShift",
            "CategorizedNoise",
            "Reverb",
            "HighPassFilter",
            "RandomAGC",
            "Mp3Compression",
            "Normalize",
        ]

    def stages(self) -> list:
        return [
            self.eq,
            self.pitch,
            self.noise,
            self.reverb,
            self.hpf,
            self.agc,
            self.mp3,
            self.norm,
        ]


# ============================================================================
# Smoke test
# ============================================================================

if __name__ == "__main__":
    print("Smoke test del pipeline...")
    aug = TrainingAugmentation(
        noise_dir="Ruidos/Ruidos_canonical_train",
        rir_dir="RIR/RIRs_training",
        sample_rate=16000,
        seed=0,
    )
    print("RIRs encontradas:", len(aug.reverb.ir_files))
    print("Categorías de ruido:")
    for cat, clips in aug.noise.clips_by_category.items():
        print(f"  {cat}: {len(clips)} clips")
    # Generar 1 s de ruido blanco y pasarlo
    x = (np.random.randn(16000) * 0.05).astype(np.float32)
    y = aug(x)
    print(f"input shape: {x.shape}, output shape: {y.shape}")
    print(f"input peak: {np.max(np.abs(x)):.3f}, output peak: {np.max(np.abs(y)):.3f}")
    print("OK")
