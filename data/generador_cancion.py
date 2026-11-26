import os
import numpy as np
import pandas as pd


def generar_cancion_compleja(n_compases: int = 32, seed: int = 42, guardar_csv: bool = True, ruta_csv: str | None = None) -> pd.DataFrame:
    """
    Genera una canción polifónica compleja sintética (melodía, bajo y acordes densos)
    y extrae un dataset tabular de notas musicales listo para modelos de Machine Learning.

    Variables objetivo generadas:
    - difficulty_score (Regresión): puntaje continuo de dificultad local de ejecución.
    - keep_note (Clasificación): 1 = Conservar nota en la reducción, 0 = Eliminar nota.
    """
    rng = np.random.default_rng(seed)

    # Progresión armónica base en DO Mayor / LA menor (se repite y varía por compás)
    progresion = [
        (36, [48, 52, 55, 60, 64, 67], [72, 74, 76, 79, 81, 79, 76, 74]),  # C
        (33, [45, 48, 52, 57, 60, 64], [76, 79, 81, 84, 81, 79, 76, 72]),  # Am7
        (29, [41, 45, 48, 53, 57, 60], [69, 72, 76, 77, 81, 77, 76, 72]),  # FMaj7
        (31, [43, 47, 50, 55, 59, 62], [71, 74, 77, 79, 83, 79, 77, 74]),  # G7
    ]

    registros = []
    prev_pitch_hand = {"L": 48, "R": 72}

    for compas in range(n_compases):
        t_compas = compas * 2.0  # 2 segundos por compás (120 BPM en 4/4)
        bajo_base, notas_acorde, notas_melodia = progresion[compas % len(progresion)]
        # Variación de intensidad/densidad por sección de la canción
        seccion_intensa = 1 if (compas % 8) >= 4 else 0

        # 1. Notas de Bajo (en tiempo 1 y 3, a veces octavado)
        for beat_idx, offset in enumerate([0.0, 1.0]):
            t = t_compas + offset
            p = bajo_base + (12 if (beat_idx == 1 and seccion_intensa) else 0)
            registros.append({
                "bar": compas + 1,
                "onset_s": round(t, 3),
                "duration_s": 0.9,
                "pitch_midi": int(p),
                "hand": "L",
                "is_melody": 0,
                "is_bass": 1,
                "multiplicity": int(rng.integers(1, 4)),
                "strong_beat": 1 if offset == 0.0 else 0,
            })

        # 2. Notas de Relleno Armónico (acordes en bloque cada 0.5s)
        for beat in range(4):
            t = t_compas + beat * 0.5
            n_voces = rng.integers(3, len(notas_acorde) + 1) if seccion_intensa else rng.integers(2, 5)
            seleccion = rng.choice(notas_acorde, size=n_voces, replace=False)
            for p in seleccion:
                p_shift = int(p + rng.choice([0, 0, 0, 12]))  # Ocasionalmente salto de octava
                registros.append({
                    "bar": compas + 1,
                    "onset_s": round(t, 3),
                    "duration_s": 0.45,
                    "pitch_midi": p_shift,
                    "hand": "L" if p_shift < 60 else "R",
                    "is_melody": 0,
                    "is_bass": 0,
                    "multiplicity": int(rng.integers(0, 3)),
                    "strong_beat": 1 if beat in (0, 2) else 0,
                })

        # 3. Melodía Principal (corcheas/semicorcheas)
        paso_mel = 0.25 if seccion_intensa else 0.5
        n_mel = len(notas_melodia) if seccion_intensa else 4
        for i in range(n_mel):
            t = t_compas + i * paso_mel
            p = int(notas_melodia[i % len(notas_melodia)] + rng.choice([0, 0, 0, 2, -2]))
            registros.append({
                "bar": compas + 1,
                "onset_s": round(t, 3),
                "duration_s": round(paso_mel * 0.9, 3),
                "pitch_midi": p,
                "hand": "R",
                "is_melody": 1,
                "is_bass": 0,
                "multiplicity": int(rng.integers(1, 4)),
                "strong_beat": 1 if (i % 2 == 0) else 0,
            })

    df = pd.DataFrame(registros).sort_values(by=["onset_s", "pitch_midi"]).reset_index(drop=True)

    # Calcular características ergonómicas y de contexto (saltos, apertura de mano, densidad)
    pitch_jumps = []
    hand_spans = []
    local_densities = []

    onsets = df["onset_s"].values
    hands = df["hand"].values
    pitches = df["pitch_midi"].values

    for idx in range(len(df)):
        h = hands[idx]
        p = pitches[idx]
        t = onsets[idx]

        # Salto en semitonos respecto a la nota anterior de la misma mano
        jump = abs(p - prev_pitch_hand[h])
        pitch_jumps.append(jump)
        prev_pitch_hand[h] = p

        # Apertura de mano en acordes simultáneos (misma mano, mismo instante)
        mask_simul = (np.abs(onsets - t) < 1e-3) & (hands == h)
        simul_pitches = pitches[mask_simul]
        span = int(simul_pitches.max() - simul_pitches.min()) if len(simul_pitches) > 1 else 0
        hand_spans.append(span)

        # Densidad local: cuántas notas ocurren en una ventana de 1 segundo
        mask_win = np.abs(onsets - t) <= 0.5
        local_densities.append(int(mask_win.sum()))

    df["pitch_jump"] = pitch_jumps
    df["hand_span"] = hand_spans
    df["local_density"] = local_densities
    df["hand_right"] = (df["hand"] == "R").astype(int)

    # 1) Variable objetivo continua para REGRESIÓN: difficulty_score
    # Modela esfuerzo ergonómico basado en densidad, saltos, apertura de mano y ruido realista
    ruido_reg = rng.normal(0, 2.2, size=len(df))
    df["difficulty_score"] = np.clip(
        4.5
        + 1.35 * df["local_density"]
        + 0.85 * df["pitch_jump"]
        + 1.15 * np.maximum(0, df["hand_span"] - 7)
        - 1.8 * df["strong_beat"]
        + ruido_reg,
        a_min=1.0,
        a_max=None,
    ).round(2)

    # 2) Variable objetivo binaria para CLASIFICACIÓN: keep_note (1 = Conservar, 0 = Eliminar)
    # Combina importancia musical (melodía, bajo, multiplicidad, pulso fuerte) vs. costo ergonómico
    logit = (
        2.6 * df["is_melody"]
        + 2.3 * df["is_bass"]
        + 0.75 * df["multiplicity"]
        + 0.85 * df["strong_beat"]
        - 0.085 * df["difficulty_score"]
        - 0.14 * np.maximum(0, df["hand_span"] - 10)
        - 0.06 * df["pitch_jump"]
        + 0.9
        + rng.normal(0, 0.75, size=len(df))
    )
    prob_keep = 1.0 / (1.0 + np.exp(-logit))
    df["keep_note"] = (prob_keep >= 0.5).astype(int)

    if guardar_csv:
        if ruta_csv is None:
            ruta_csv = os.path.join(os.path.dirname(__file__), "dataset_cancion_compleja.csv")
        os.makedirs(os.path.dirname(ruta_csv), exist_ok=True)
        df.to_csv(ruta_csv, index=False)

    return df


if __name__ == "__main__":
    df_gen = generar_cancion_compleja()
    print(f"Dataset generado con {len(df_gen)} notas.")
    print("Distribución de keep_note (1=Conservar, 0=Eliminar):")
    print(df_gen["keep_note"].value_counts(normalize=True).round(3))
