"""
media_movil_ray.py
==================
Versión Ray de media_movil_eficiente.py con medición de:
  - Tiempo de ejecución
  - CPU (%)
  - RAM del sistema (MB)
  - Consumo eléctrico estimado (Joules y Wh)

Parámetros (CLI):
    --n           Tamaño del array de datos  (default: 200_000_000)
    --ventana     Tamaño de la ventana       (default: 1_000_000)
    --output-dir  Carpeta donde guardar .txt (default: ./resultados)

Ejecutar en Patagón (via SLURM):
    sbatch run_media_movil_ray.sh

Ejecutar local (con venv activado):
    python media_movil_ray.py --n 10000000 --ventana 50000
"""

import argparse
import os
import sys
import time
import threading

import numpy as np
import psutil
import ray

# ─────────────────────────────────────────────────────────────
# CONFIGURACIÓN (defaults; se sobreescriben con args CLI)
# ─────────────────────────────────────────────────────────────
TAMANO_DATA  = 200_000_000
VENTANA      = 1_000_000
TDP_OVERRIDE = None   # None = autodetectar | número = forzar watts


# ─────────────────────────────────────────────────────────────
# SALIDA DUAL — stdout + archivo .txt
# ─────────────────────────────────────────────────────────────
class TeeOutput:
    """Duplica toda la salida a stdout Y a un archivo de texto."""
    def __init__(self, filepath: str):
        self.terminal = sys.stdout
        os.makedirs(os.path.dirname(os.path.abspath(filepath)), exist_ok=True)
        self.logfile  = open(filepath, "w", encoding="utf-8")

    def write(self, message):
        self.terminal.write(message)
        self.logfile.write(message)

    def flush(self):
        self.terminal.flush()
        self.logfile.flush()

    def close(self):
        self.logfile.close()


# ─────────────────────────────────────────────────────────────
# DETECCIÓN AUTOMÁTICA DE TDP
# ─────────────────────────────────────────────────────────────
_TDP_TABLA: dict[str, float] = {
    # Intel Core Ultra
    "core ultra 9 285": 125.0, "core ultra 7 265": 125.0, "core ultra 5 245": 125.0,
    # Intel 13ª/14ª gen desktop
    "i9-14": 125.0, "i9-13": 125.0,
    "i7-14":  65.0, "i7-13":  65.0,
    "i5-14":  65.0, "i5-13":  65.0,
    "i3-14":  60.0, "i3-13":  60.0,
    # Intel 12ª gen
    "i9-12": 125.0, "i7-12": 65.0, "i5-12": 65.0, "i3-12": 60.0,
    # Intel laptop
    "i9-13h": 55.0, "i7-13h": 45.0, "i5-13h": 45.0,
    "i9-12h": 55.0, "i7-12h": 45.0, "i5-12h": 45.0,
    "i7-12p": 28.0, "i5-12p": 28.0,
    "i7-11":  45.0, "i5-11":  15.0,
    "i7-10":  45.0, "i5-10":  15.0,
    # AMD Ryzen desktop
    "ryzen 9 79": 170.0, "ryzen 9 78": 120.0, "ryzen 9 77": 170.0, "ryzen 9 76": 65.0,
    "ryzen 9 59": 105.0, "ryzen 9 58": 105.0,
    "ryzen 7 78":  65.0, "ryzen 7 77":  65.0, "ryzen 7 76": 65.0, "ryzen 7 58": 65.0,
    "ryzen 5 77":  65.0, "ryzen 5 76":  65.0, "ryzen 5 56": 65.0,
    # AMD Ryzen laptop
    "ryzen 9 7945hx": 55.0, "ryzen 9 7940hs": 35.0,
    "ryzen 7 7745hx": 55.0, "ryzen 7 7745hs": 35.0,
    "ryzen 5 7640hs": 35.0,
    "ryzen 7 6800h":  45.0,  "ryzen 5 6600h":  45.0,
    # AMD EPYC (servidor — Patagón usa EPYC 9534)
    "epyc 9534":  280.0,
    "epyc 9654":  360.0,
    "epyc 9554":  360.0,
    "epyc 9474":  360.0,
    "epyc 9374":  320.0,
    "epyc 9254":  200.0,
    "epyc 7763":  280.0,
    "epyc 7742":  225.0,
    "epyc 7713":  225.0,
    "epyc 7543":  225.0,
    "epyc 7453":  225.0,
}


def _tdp_desde_rapl() -> "float | None":
    candidatos = [
        "/sys/class/powercap/intel-rapl/intel-rapl:0/constraint_0_max_power_uw",
        "/sys/class/powercap/intel-rapl:0/constraint_0_max_power_uw",
    ]
    for path in candidatos:
        try:
            with open(path) as f:
                uw = int(f.read().strip())
            if uw > 0:
                return round(uw / 1_000_000, 1)
        except (FileNotFoundError, PermissionError, ValueError):
            continue
    return None


def _modelo_cpu() -> str:
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip().lower()
    except (FileNotFoundError, PermissionError):
        pass
    return ""


def _tdp_desde_tabla(modelo: str) -> "float | None":
    for clave, tdp in _TDP_TABLA.items():
        if clave in modelo:
            return tdp
    return None


def _tdp_por_nucleos() -> float:
    nucleos = psutil.cpu_count(logical=False) or psutil.cpu_count() or 4
    if nucleos <=  2: return  15.0
    if nucleos <=  4: return  45.0
    if nucleos <=  8: return  65.0
    if nucleos <= 12: return  95.0
    if nucleos <= 32: return 225.0
    return 280.0   # EPYC/Xeon de muchos núcleos


def detectar_tdp() -> "tuple[float, str]":
    if TDP_OVERRIDE is not None:
        return float(TDP_OVERRIDE), "override manual"
    tdp = _tdp_desde_rapl()
    if tdp is not None:
        return tdp, "RAPL (/sys/class/powercap)"
    modelo = _modelo_cpu()
    if modelo:
        tdp = _tdp_desde_tabla(modelo)
        if tdp is not None:
            return tdp, f"tabla interna ({modelo[:50]})"
    tdp = _tdp_por_nucleos()
    nucleos = psutil.cpu_count(logical=False) or psutil.cpu_count() or 4
    return tdp, f"estimación por núcleos ({nucleos} físicos)"


# ─────────────────────────────────────────────────────────────
# MONITOR DE MÉTRICAS
# ─────────────────────────────────────────────────────────────
class MetricsMonitor:
    def __init__(self, tdp_watts: float, interval: float = 0.2):
        self.tdp_watts = tdp_watts
        self.interval  = interval
        self._running  = False
        self._thread   = None
        self._cpu: list[float] = []
        self._ram: list[float] = []
        self._t0 = self._t1 = 0.0

    def _loop(self):
        psutil.cpu_percent()
        while self._running:
            self._cpu.append(psutil.cpu_percent(interval=self.interval))
            self._ram.append(psutil.virtual_memory().used / 1024**2)

    def start(self):
        self._cpu.clear(); self._ram.clear()
        self._running = True
        self._t0 = time.perf_counter()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop(self):
        self._t1 = time.perf_counter()
        self._running = False
        self._thread.join(timeout=self.interval * 2)

    def results(self) -> dict:
        elapsed    = self._t1 - self._t0
        cpu_avg    = float(np.mean(self._cpu))  if self._cpu else 0.0
        cpu_peak   = float(np.max(self._cpu))   if self._cpu else 0.0
        ram_peak   = float(np.max(self._ram))   if self._ram else 0.0
        power_w    = self.tdp_watts * (cpu_avg / 100.0)
        energia_j  = power_w * elapsed
        energia_wh = energia_j / 3600.0
        return {
            "tiempo_s"    : round(elapsed,    4),
            "cpu_avg_pct" : round(cpu_avg,    1),
            "cpu_peak_pct": round(cpu_peak,   1),
            "ram_peak_mb" : round(ram_peak,   1),
            "potencia_w"  : round(power_w,    2),
            "energia_j"   : round(energia_j,  4),
            "energia_wh"  : round(energia_wh, 8),
        }


# ─────────────────────────────────────────────────────────────
# ALGORITMOS
# ─────────────────────────────────────────────────────────────
def media_movil_eficiente(datos: np.ndarray, ventana: int) -> np.ndarray:
    cumsum = np.cumsum(np.insert(datos, 0, 0))
    return (cumsum[ventana:] - cumsum[:-ventana]) / ventana


@ray.remote
def _mm_chunk(datos: np.ndarray, in_start: int, in_end: int, ventana: int) -> np.ndarray:
    import numpy as _np
    chunk  = datos[in_start:in_end]
    cumsum = _np.cumsum(_np.insert(chunk, 0, 0))
    return (cumsum[ventana:] - cumsum[:-ventana]) / ventana


def media_movil_ray(datos: np.ndarray, ventana: int, n_workers: int) -> np.ndarray:
    output_size = len(datos) - ventana + 1
    base_len    = output_size // n_workers
    datos_ref   = ray.put(datos)
    futures = []
    for i in range(n_workers):
        out_start = i * base_len
        out_end   = (i + 1) * base_len if i < n_workers - 1 else output_size
        futures.append(_mm_chunk.remote(datos_ref, out_start, out_end + ventana - 1, ventana))
    return np.concatenate(ray.get(futures))


# ─────────────────────────────────────────────────────────────
# PRESENTACIÓN
# ─────────────────────────────────────────────────────────────
def print_diagnostico(tdp: float, fuente_tdp: str, n_cpus_slurm: int):
    modelo    = _modelo_cpu() or "no disponible"
    ram_total = psutil.virtual_memory().total / 1024**2
    n_logicos = psutil.cpu_count(logical=True)
    n_fisicos = psutil.cpu_count(logical=False)
    print(f"  CPU modelo      : {modelo[:60]}")
    print(f"  Núcleos nodo    : {n_fisicos} físicos / {n_logicos} lógicos")
    print(f"  CPUs SLURM      : {n_cpus_slurm}  (SLURM_CPUS_PER_TASK)")
    print(f"  RAM total nodo  : {ram_total:.0f} MB")
    print(f"  TDP usado       : {tdp} W   ← {fuente_tdp}")
    if "estimación" in fuente_tdp:
        print("  ⚠️  TDP estimado — ajusta TDP_OVERRIDE si quieres mayor precisión")


def print_metrics(nombre: str, m: dict, tdp: float):
    barra = "  " + "─" * 50
    print(barra)
    print(f"  📌 {nombre}")
    print(barra)
    print(f"  ⏱  Tiempo           : {m['tiempo_s']:.4f} s")
    print(f"  🖥  CPU promedio     : {m['cpu_avg_pct']:.1f}%   (pico: {m['cpu_peak_pct']:.1f}%)")
    print(f"  🧠 RAM sistema pico : {m['ram_peak_mb']:.1f} MB")
    print(f"  ⚡ Potencia estim.  : {m['potencia_w']:.2f} W   (TDP {tdp}W × {m['cpu_avg_pct']:.1f}%)")
    print(f"  🔋 Energía          : {m['energia_j']:.4f} J  |  {m['energia_wh']*1000:.5f} mWh")


def print_tabla_comparativa(m_seq: dict, m_ray: dict, n_cpus: int, tdp: float):
    speedup    = m_seq["tiempo_s"] / m_ray["tiempo_s"]
    ahorro_j   = m_seq["energia_j"] - m_ray["energia_j"]
    ahorro_pct = ahorro_j / m_seq["energia_j"] * 100 if m_seq["energia_j"] else 0

    print("\n" + "═" * 62)
    print("  TABLA COMPARATIVA  —  Secuencial vs Ray")
    print("═" * 62)
    print(f"  {'Métrica':<26} {'Secuencial':>16} {'Ray':>16}")
    print("  " + "─" * 58)
    print(f"  {'Tiempo (s)':<26} {m_seq['tiempo_s']:>16.4f} {m_ray['tiempo_s']:>16.4f}")
    print(f"  {'Speedup':<26} {'1.00×':>16} {speedup:>15.2f}×")
    print(f"  {'CPU promedio (%)':<26} {m_seq['cpu_avg_pct']:>16.1f} {m_ray['cpu_avg_pct']:>16.1f}")
    print(f"  {'CPU pico (%)':<26} {m_seq['cpu_peak_pct']:>16.1f} {m_ray['cpu_peak_pct']:>16.1f}")
    print(f"  {'RAM sistema pico (MB)':<26} {m_seq['ram_peak_mb']:>16.1f} {m_ray['ram_peak_mb']:>16.1f}")
    print(f"  {'Potencia estim. (W)':<26} {m_seq['potencia_w']:>16.2f} {m_ray['potencia_w']:>16.2f}")
    print(f"  {'Energía (J)':<26} {m_seq['energia_j']:>16.4f} {m_ray['energia_j']:>16.4f}")
    print(f"  {'Energía (mWh)':<26} {m_seq['energia_wh']*1000:>16.5f} {m_ray['energia_wh']*1000:>16.5f}")
    print("  " + "─" * 58)
    print(f"\n  🏁 Speedup Ray       : {speedup:.2f}×  ({n_cpus} workers)")
    if ahorro_j >= 0:
        print(f"  ⚡ Ahorro energético : {ahorro_j:.4f} J  ({ahorro_pct:.1f}% menos que secuencial)")
    else:
        print(f"  ⚡ Overhead Ray      : {-ahorro_j:.4f} J extra (overhead Object Store)")

    print(f"""
  ⚠️  NOTA: Electricidad ESTIMADA — fórmula usada:
        Potencia [W] = {tdp}W × (cpu_promedio% / 100)
        Energía  [J] = Potencia × tiempo_s
      Para medición real se necesita acceso root a RAPL.
""")


# ─────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────
if __name__ == "__main__":

    # ── Argumentos CLI ────────────────────────────────────────
    parser = argparse.ArgumentParser(
        description="Benchmark Media Móvil — Secuencial vs Ray"
    )
    parser.add_argument("--n",          type=int, default=TAMANO_DATA,
                        metavar="N",    help="Tamaño del array de datos")
    parser.add_argument("--ventana",    type=int, default=VENTANA,
                        metavar="Z",    help="Tamaño de la ventana móvil")
    parser.add_argument("--output-dir", type=str, default="./resultados",
                        metavar="DIR",  help="Carpeta donde guardar el .txt (default: ./resultados)")
    args = parser.parse_args()

    TAMANO_DATA = args.n
    VENTANA     = args.ventana
    output_dir  = args.output_dir

    # ── Configurar salida dual ────────────────────────────────
    output_file = os.path.join(output_dir, f"resultado_N{TAMANO_DATA}_V{VENTANA}.txt")
    os.makedirs(output_dir, exist_ok=True)
    tee = TeeOutput(output_file)
    sys.stdout = tee

    try:
        # ── Detección de entorno SLURM ────────────────────────
        slurm_cpus = int(os.environ.get("SLURM_CPUS_PER_TASK", 0))

        # ── Detección de TDP ──────────────────────────────────
        TDP_WATTS, fuente_tdp = detectar_tdp()

        print("\n" + "═" * 62)
        print("  Media Móvil Eficiente — Benchmark Secuencial vs Ray")
        print("═" * 62)
        print(f"  Datos    : {TAMANO_DATA:,} elementos")
        print(f"  Ventana  : {VENTANA:,}")
        print(f"  Salida   : {output_file}")
        print()
        print_diagnostico(TDP_WATTS, fuente_tdp, slurm_cpus)

        # ── 1. Generar datos ──────────────────────────────────
        ram_mb = (TAMANO_DATA * 8) / 1024**2
        print(f"\n📦 Generando {TAMANO_DATA:,} datos  ({ram_mb:.0f} MB)...")
        rng      = np.random.default_rng(42)
        datos_np = rng.random(TAMANO_DATA)

        # ── 2. Versión secuencial ─────────────────────────────
        print("\n🐌 Ejecutando versión SECUENCIAL...")
        mon_seq = MetricsMonitor(TDP_WATTS)
        mon_seq.start()
        res_seq = media_movil_eficiente(datos_np, VENTANA)
        mon_seq.stop()
        m_seq = mon_seq.results()
        print_metrics("Secuencial (sin Ray)", m_seq, TDP_WATTS)

        # ── 3. Inicializar Ray ────────────────────────────────
        print("\n🚀 Inicializando Ray...")
        ray_kwargs = dict(include_dashboard=False, ignore_reinit_error=True)
        if slurm_cpus > 0:
            ray_kwargs["num_cpus"] = slurm_cpus   # respetar asignación SLURM
        ray.init(**ray_kwargs)
        n_cpus = max(1, int(ray.cluster_resources().get("CPU", slurm_cpus or os.cpu_count() or 1)))
        print(f"   ✅ Ray listo — {n_cpus} CPUs disponibles")

        # ── 4. Versión Ray paralela ───────────────────────────
        print(f"\n🚀 Ejecutando versión RAY ({n_cpus} workers)...")
        mon_ray = MetricsMonitor(TDP_WATTS)
        mon_ray.start()
        res_ray = media_movil_ray(datos_np, VENTANA, n_cpus)
        mon_ray.stop()
        m_ray = mon_ray.results()
        print_metrics(f"Ray paralelo ({n_cpus} workers)", m_ray, TDP_WATTS)

        # ── 5. Validar ────────────────────────────────────────
        print("\n🔍 Validando resultados...")
        max_diff = float(np.max(np.abs(res_seq - res_ray)))
        if np.allclose(res_seq, res_ray, rtol=1e-10):
            print(f"   ✔  Resultados CORRECTOS  (error máximo: {max_diff:.2e})")
        else:
            print(f"   ✗  ¡DIFERENCIAS detectadas!  (error máximo: {max_diff:.2e})")

        # ── 6. Tabla comparativa ──────────────────────────────
        print_tabla_comparativa(m_seq, m_ray, n_cpus, TDP_WATTS)

        ray.shutdown()
        print(f"✅ Finalizado. Resultado guardado en: {output_file}\n")

    finally:
        sys.stdout = tee.terminal
        tee.close()
