# Лабораторная работа №3. Вариант 4 — ресторанный шум
# Над кодом работали: Илья Ермолин (МТ-202), Иван Шатров (МТ-202), Артур Ахмадеев (МТ-202), Артём Вильгаук (МТ-202), Подгайко (МТ-201);
from pathlib import Path
import re
import pandas as pd
import numpy as np
import soundfile as sf
from scipy.signal import butter, correlate, correlation_lags, sosfiltfilt, spectrogram
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
BASE_DIR = Path(__file__).resolve().parent
CLEAN_DIR = BASE_DIR / "dataset" / "clean"
NOISY_DIR = BASE_DIR / "dataset" / "noisy" / "restaurant"
RESULTS_DIR = BASE_DIR / "results"
GRAPHS_DIR = RESULTS_DIR / "graphs"
AUDIO_OUT_DIR = RESULTS_DIR / "processed_audio"
SNR_LEVELS = [0, 5, 10, 15]
TARGET_PHRASES = ["sp01", "sp02", "sp03"]# Полосовой фильтр Баттерворта (250–3400 Гц, 4-й порядок)
LOW_CUT_HZ = 250.0
HIGH_CUT_HZ = 3400.0
FILTER_ORDER = 4
def get_phrase_id(path: Path) -> str | None:# Достаёт идентификатор фразы вида sp01 из имени файла.
    match = re.match(r"^(sp\d+)", path.stem, re.IGNORECASE)
    return match.group(1).lower() if match else None
def get_snr_level(path: Path) -> int | None:# Определяет номинальный SNR по имени файла (sn5) или названию папки (5dB).
    match = re.search(r"(?:^|[_-])sn(\d+)", path.stem, re.IGNORECASE)
    if match:
        return int(match.group(1))
    for part in reversed(path.parts):
        m_db = re.fullmatch(r"(\d+)\s*dB", part, re.IGNORECASE)
        if m_db:
            return int(m_db.group(1))
    return None
def get_bit_depth(subtype: str) -> str:# Переводит подтип WAV в строку разрядности.
    mapping = {
        "PCM_S8": "8",
        "PCM_16": "16",
        "PCM_24": "24",
        "PCM_32": "32",
        "FLOAT": "32",
        "DOUBLE": "64",
    }
    return mapping.get(subtype, subtype)
def read_mono_wav(path: Path) -> tuple[np.ndarray, int, int, str]:# Читает WAV в float64, усредняет каналы в моно и возвращает данные, Fs, каналы и подтип.
    info = sf.info(path)
    data, sr = sf.read(path, dtype="float64", always_2d=True)
    channels = data.shape[1]
    mono = np.mean(data, axis=1)
    return mono, int(sr), channels, info.subtype
def calc_rms(signal: np.ndarray) -> float:# Считает среднеквадратичное значение (RMS) сигнала.
    if signal.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(signal ** 2)))
def scan_dataset() -> tuple[pd.DataFrame, dict[str, Path], dict[tuple[str, int], Path]]:
    # Сканирует чистые и шумные WAV, проверяет состав датасета и собирает таблицу параметров.
    if not CLEAN_DIR.exists():
        raise FileNotFoundError(f"Не найдена папка чистых записей: {CLEAN_DIR}")
    if not NOISY_DIR.exists():
        raise FileNotFoundError(f"Не найдена папка шумных записей: {NOISY_DIR}")
    clean_map: dict[str, Path] = {}
    for path in sorted(CLEAN_DIR.rglob("*.wav")):
        pid = get_phrase_id(path)
        if pid:
            clean_map[pid] = path
    noisy_map: dict[tuple[str, int], Path] = {}
    for path in sorted(NOISY_DIR.rglob("*.wav")):
        pid = get_phrase_id(path)
        snr = get_snr_level(path)
        if pid and snr is not None:
            noisy_map[(pid, snr)] = path
    expected_ids = [f"sp{i:02d}" for i in range(1, 31)]
    missing_clean = [pid for pid in expected_ids if pid not in clean_map]
    if missing_clean:
        print("Предупреждение: нет чистых записей для:", ", ".join(missing_clean))
    missing_noisy = []
    for pid in expected_ids:
        for snr in SNR_LEVELS:
            if (pid, snr) not in noisy_map:
                missing_noisy.append(f"{pid}_{snr}dB")
    if missing_noisy:
        print(f"Предупреждение: не хватает шумных файлов ({len(missing_noisy)} шт.).")
    total_found = len(clean_map) + len(noisy_map)
    if total_found != 150:
        print(f"Предупреждение: найдено {total_found} файлов вместо ожидаемых 150.")
    rows = []
    for pid, path in sorted(clean_map.items()):
        audio, sr, channels, subtype = read_mono_wav(path)
        rows.append({
            "filename": path.name,
            "filepath": str(path.relative_to(BASE_DIR)),
            "record_type": "clean",
            "phrase_id": pid,
            "nominal_snr_db": np.nan,
            "duration_sec": len(audio) / sr if sr else 0.0,
            "sample_rate_hz": sr,
            "channels": channels,
            "bit_depth": get_bit_depth(subtype),
            "min_amplitude": float(np.min(audio)) if audio.size else 0.0,
            "max_amplitude": float(np.max(audio)) if audio.size else 0.0,
            "peak_amplitude": float(np.max(np.abs(audio))) if audio.size else 0.0,
            "rms": calc_rms(audio),
        })
    for (pid, snr), path in sorted(noisy_map.items()):
        audio, sr, channels, subtype = read_mono_wav(path)
        rows.append({
            "filename": path.name,
            "filepath": str(path.relative_to(BASE_DIR)),
            "record_type": "noisy",
            "phrase_id": pid,
            "nominal_snr_db": snr,
            "duration_sec": len(audio) / sr if sr else 0.0,
            "sample_rate_hz": sr,
            "channels": channels,
            "bit_depth": get_bit_depth(subtype),
            "min_amplitude": float(np.min(audio)) if audio.size else 0.0,
            "max_amplitude": float(np.max(audio)) if audio.size else 0.0,
            "peak_amplitude": float(np.max(np.abs(audio))) if audio.size else 0.0,
            "rms": calc_rms(audio),
        })
    return pd.DataFrame(rows), clean_map, noisy_map
def align_signals(clean: np.ndarray, noisy: np.ndarray, sr: int) -> tuple[np.ndarray, np.ndarray, int]:
    # Совмещает чистый и зашумлённый сигналы по максимуму взаимной корреляции и обрезает до общей длины.
    if clean.size == 0 or noisy.size == 0:
        raise ValueError("Пустой аудиосигнал при выравнивании.")
    corr = correlate(noisy, clean, mode="full", method="fft")
    lags = correlation_lags(noisy.size, clean.size, mode="full")
    max_lag = int(0.25 * sr)
    mask = np.abs(lags) <= max_lag
    best_lag = int(lags[mask][np.argmax(corr[mask])])
    if best_lag > 0:
        noisy_part = noisy[best_lag:]
        clean_part = clean[: len(noisy_part)]
    elif best_lag < 0:
        clean_part = clean[-best_lag:]
        noisy_part = noisy[: len(clean_part)]
    else:
        clean_part = clean
        noisy_part = noisy
    n = min(len(clean_part), len(noisy_part))
    return clean_part[:n], noisy_part[:n], best_lag
def apply_bandpass_filter(signal: np.ndarray, sr: int) -> np.ndarray:# Применяет полосовой фильтр Баттерворта без фазового сдвига через sosfiltfilt.
    nyquist = sr / 2.0
    high = min(HIGH_CUT_HZ, 0.95 * nyquist)
    if LOW_CUT_HZ <= 0 or high <= LOW_CUT_HZ:
        raise ValueError(f"Некорректные частоты фильтра для Fs={sr} Гц.")
    sos = butter(FILTER_ORDER, [LOW_CUT_HZ, high], btype="bandpass", fs=sr, output="sos")
    return sosfiltfilt(sos, signal)
def calc_snr(clean: np.ndarray, test: np.ndarray) -> float:# Считает SNR в дБ по формуле 10*log10(sum(clean^2) / sum((clean - test)^2)).
    signal_power = float(np.sum(clean ** 2))
    error_power = float(np.sum((clean - test) ** 2))
    if error_power <= 1e-20:
        return 999.0
    if signal_power <= 1e-20:
        return float("-inf")
    return float(10.0 * np.log10(signal_power / error_power))

def evaluate_all_noisy_snr(clean_map: dict[str, Path], noisy_map: dict[tuple[str, int], Path]) -> pd.DataFrame:
    # Вычисляет исходный SNR для всех доступных зашумлённых записей датасета.
    cache_clean: dict[str, tuple[np.ndarray, int]] = {}
    records = []
    for (pid, snr), noisy_path in sorted(noisy_map.items()):
        if pid not in clean_map:
            continue
        if pid not in cache_clean:
            c_sig, c_sr, _, _ = read_mono_wav(clean_map[pid])
            cache_clean[pid] = (c_sig, c_sr)
        clean_raw, clean_sr = cache_clean[pid]
        noisy_raw, noisy_sr, _, _ = read_mono_wav(noisy_path)
        if clean_sr != noisy_sr:
            records.append({
                "phrase_id": pid,
                "snr_level_db": snr,
                "snr_before_db": np.nan,
                "lag_samples": np.nan,
                "status": f"sr_mismatch ({clean_sr}!={noisy_sr})",
            })
            continue
        clean_al, noisy_al, lag = align_signals(clean_raw, noisy_raw, clean_sr)
        snr_val = calc_snr(clean_al, noisy_al)
        records.append({
            "phrase_id": pid,
            "snr_level_db": snr,
            "snr_before_db": round(snr_val, 4),
            "lag_samples": lag,
            "status": "ok",
        })
    return pd.DataFrame(records)
def calc_fft(signal: np.ndarray, sr: int) -> tuple[np.ndarray, np.ndarray]:# Строит амплитудный спектр одностороннего БПФ с окном Хэннинга.
    window = np.hanning(len(signal))
    spec = np.fft.rfft(signal * window)
    freqs = np.fft.rfftfreq(len(signal), d=1.0 / sr)
    amp = np.abs(spec) / max(float(np.sum(window)), 1e-12)
    return freqs, amp
def plot_phrase_analysis(
    pid: str,
    sr: int,
    variants: list[tuple[str, np.ndarray]],
    out_path: Path,
) -> None:# Сохраняет общий график (waveform, FFT, спектрограммы) для чистой и шумных версий фразы.
    n_var = len(variants)
    fig, axes = plt.subplots(3, n_var, figsize=(4.2 * n_var, 9.5))
    for col, (label, sig) in enumerate(variants):
        ax = axes[0, col]
        t = np.arange(len(sig)) / sr
        ax.plot(t, sig, linewidth=0.6)
        ax.set_title(label, fontsize=10)
        ax.set_xlabel("Время, с")
        if col == 0:
            ax.set_ylabel("Амплитуда")
        ax.grid(True, alpha=0.25)
    max_amp = max(float(np.max(calc_fft(sig, sr)[1])) for _, sig in variants)
    for col, (label, sig) in enumerate(variants):
        ax = axes[1, col]
        freqs, amp = calc_fft(sig, sr)
        ax.plot(freqs, amp, linewidth=0.7)
        ax.set_xlim(0, sr / 2)
        ax.set_ylim(0, max_amp * 1.05 if max_amp > 0 else 1.0)
        ax.set_xlabel("Частота, Гц")
        if col == 0:
            ax.set_ylabel("Амплитуда FFT")
        ax.grid(True, alpha=0.25)
    specs = []
    db_min, db_max = float("inf"), float("-inf")
    for label, sig in variants:
        nperseg = min(256, len(sig))
        noverlap = min(192, max(0, nperseg - 1))
        f, t_spec, sxx = spectrogram(
            sig, fs=sr, window="hann", nperseg=nperseg, noverlap=noverlap, scaling="density"
        )
        db = 10.0 * np.log10(sxx + 1e-12)
        db_min = min(db_min, float(np.min(db)))
        db_max = max(db_max, float(np.max(db)))
        specs.append((f, t_spec, db))
    mesh = None
    for col, (f, t_spec, db) in enumerate(specs):
        ax = axes[2, col]
        mesh = ax.pcolormesh(t_spec, f, db, shading="auto", vmin=db_min, vmax=db_max, cmap="viridis")
        ax.set_ylim(0, sr / 2)
        ax.set_xlabel("Время, с")
        if col == 0:
            ax.set_ylabel("Частота, Гц")
    fig.suptitle(f"Анализ фразы {pid} (ресторанный шум)", fontsize=12)
    fig.tight_layout(rect=(0, 0, 0.93, 0.96))
    if mesh is not None:
        cbar_ax = fig.add_axes([0.94, 0.08, 0.015, 0.23])
        fig.colorbar(mesh, cax=cbar_ax, label="дБ/Гц")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
def plot_before_after_phrase(
    pid: str,
    sr: int,
    filtered_by_snr: dict[int, tuple[np.ndarray, np.ndarray]],
    out_path: Path,
) -> None:# Сохраняет график сравнения FFT до/после и спектрограммы после фильтрации для 4 уровней SNR.
    fig, axes = plt.subplots(2, len(SNR_LEVELS), figsize=(4.4 * len(SNR_LEVELS), 6.8))
    for col, snr in enumerate(SNR_LEVELS):
        noisy_sig, filt_sig = filtered_by_snr[snr]
        f_n, a_n = calc_fft(noisy_sig, sr)
        f_f, a_f = calc_fft(filt_sig, sr)
        ax_fft = axes[0, col]
        ax_fft.plot(f_n, a_n, linewidth=0.7, alpha=0.75, label="До")
        ax_fft.plot(f_f, a_f, linewidth=0.7, label="После")
        ax_fft.set_xlim(0, sr / 2)
        ax_fft.set_title(f"{snr} dB", fontsize=10)
        ax_fft.set_xlabel("Частота, Гц")
        if col == 0:
            ax_fft.set_ylabel("Амплитуда FFT")
            ax_fft.legend(fontsize=8)
        ax_fft.grid(True, alpha=0.25)
        ax_sp = axes[1, col]
        nperseg = min(256, len(filt_sig))
        noverlap = min(192, max(0, nperseg - 1))
        f_s, t_s, sxx = spectrogram(
            filt_sig, fs=sr, window="hann", nperseg=nperseg, noverlap=noverlap, scaling="density"
        )
        db = 10.0 * np.log10(sxx + 1e-12)
        ax_sp.pcolormesh(t_s, f_s, db, shading="auto", cmap="viridis")
        ax_sp.set_ylim(0, sr / 2)
        ax_sp.set_xlabel("Время, с")
        if col == 0:
            ax_sp.set_ylabel("Частота после, Гц")
    fig.suptitle(f"{pid}: до и после фильтрации Баттерворта", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
def main() -> None:# Запускает анализ датасета, построение графиков, фильтрацию 12 записей и сохранение таблиц.
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    GRAPHS_DIR.mkdir(parents=True, exist_ok=True)
    AUDIO_OUT_DIR.mkdir(parents=True, exist_ok=True)
    df_chars, clean_map, noisy_map = scan_dataset()
    df_chars.to_csv(RESULTS_DIR / "file_characteristics.csv", index=False, encoding="utf-8-sig")
    print(f"Этап 1 завершён: записей в таблице — {len(df_chars)}")
    df_all_snr = evaluate_all_noisy_snr(clean_map, noisy_map)
    df_all_snr.to_csv(RESULTS_DIR / "all_noisy_snr.csv", index=False, encoding="utf-8-sig")
    print(f"Рассчитан исходный SNR для записей: {len(df_all_snr)}")
    experiment_rows = []
    summary_rows = []
    for pid in TARGET_PHRASES:
        if pid not in clean_map:
            raise FileNotFoundError(f"Не найден чистый файл для фразы {pid}")
        clean_raw, clean_sr, _, _ = read_mono_wav(clean_map[pid])
        plot_variants: list[tuple[str, np.ndarray]] = [("clean", clean_raw)]
        filtered_by_snr: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        for snr_level in SNR_LEVELS:
            if (pid, snr_level) not in noisy_map:
                raise FileNotFoundError(f"Не найден файл для {pid} при {snr_level} dB")
            noisy_raw, noisy_sr, _, _ = read_mono_wav(noisy_map[(pid, snr_level)])
            if clean_sr != noisy_sr:
                raise ValueError(
                    f"Несовпадение частоты дискретизации для {pid} ({snr_level} dB): "
                    f"{clean_sr} vs {noisy_sr} Гц"
                )
            clean_aligned, noisy_aligned, lag = align_signals(clean_raw, noisy_raw, clean_sr)
            plot_variants.append((f"{snr_level} dB", noisy_aligned))
            filtered = apply_bandpass_filter(noisy_aligned, clean_sr)
            filtered_by_snr[snr_level] = (noisy_aligned, filtered)
            out_wav = AUDIO_OUT_DIR / f"{pid}_restaurant_{snr_level}dB_filtered.wav"
            sf.write(out_wav, filtered, clean_sr, subtype="PCM_16")
            snr_before = calc_snr(clean_aligned, noisy_aligned)
            snr_after = calc_snr(clean_aligned, filtered)
            delta_snr = snr_after - snr_before
            clipping = bool(np.max(np.abs(filtered)) >= 0.999)
            common_fields = {
                "phrase_id": pid,
                "snr_level_db": snr_level,
                "filter_type": "butterworth_bandpass",
                "low_cut_hz": LOW_CUT_HZ,
                "high_cut_hz": HIGH_CUT_HZ,
                "filter_order": FILTER_ORDER,
                "lag_samples": lag,
                "sample_rate_hz": clean_sr,
                "num_samples": len(clean_aligned),
            }
            experiment_rows.append({
                **common_fields,
                "stage": "before",
                "snr_db": round(snr_before, 4),
                "delta_snr_db": np.nan,
                "clipping": False,
                "output_file": "",
            })
            experiment_rows.append({
                **common_fields,
                "stage": "after",
                "snr_db": round(snr_after, 4),
                "delta_snr_db": round(delta_snr, 4),
                "clipping": clipping,
                "output_file": str(out_wav.relative_to(BASE_DIR)),
            })
            summary_rows.append({
                "phrase_id": pid,
                "snr_level_db": snr_level,
                "snr_before_db": round(snr_before, 4),
                "snr_after_db": round(snr_after, 4),
                "delta_snr_db": round(delta_snr, 4),
                "clipping_after_filter": clipping,
                "lag_samples": lag,
                "output_file": str(out_wav.relative_to(BASE_DIR)),
            })
        plot_phrase_analysis(pid, clean_sr, plot_variants, GRAPHS_DIR / f"{pid}_analysis.png")
        plot_before_after_phrase(pid, clean_sr, filtered_by_snr, GRAPHS_DIR / f"{pid}_before_after.png")
        print(f"Обработана фраза {pid}: графики и 4 записи готовы.")

    pd.DataFrame(experiment_rows).to_csv(
        RESULTS_DIR / "experiment_results.csv", index=False, encoding="utf-8-sig"
    )
    pd.DataFrame(summary_rows).to_csv(
        RESULTS_DIR / "snr_summary.csv", index=False, encoding="utf-8-sig"
    )
    print("Готово. Все результаты сохранены в папке results/.")
if __name__ == "__main__":
    main()