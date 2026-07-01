#!/bin/bash
# ============================================================
#  run_media_movil_ray.sh  —  Job SLURM para Patagón
#  Ejecuta los 7 experimentos de media móvil (Secuencial vs Ray)
#  con los pares (N, ventana) de la tabla del enunciado.
#
#  Enviar a la cola:
#      sbatch run_media_movil_ray.sh
# ============================================================

# ── PARÁMETROS SLURM ────────────────────────────────────────
#SBATCH -p cpu                          # Partición CPU: 64x AMD EPYC 9534
#SBATCH --ntasks=1                      # Un proceso principal
#SBATCH -c 32                           # 32 CPUs para Ray (la mitad del nodo)
#SBATCH --mem=80G                       # RAM: cubre hasta N=1B (array ~8GB + Ray ~3×)
#SBATCH -J media_movil_ray              # Nombre del job
#SBATCH -o media_movil_ray-%j.out       # Stdout del job
#SBATCH -e media_movil_ray-%j.err       # Stderr del job

# ── CONFIGURACIÓN ────────────────────────────────────────────
CONTAINER_IMAGE="rayproject/ray:2.9.3-py311"   # Ray + numpy ya incluidos
CONTAINER_NAME="ray_mm_${SLURM_JOB_ID}"        # Nombre único por job

# Tabla (N, ventana) — imagen del enunciado
declare -a NS=( 10000000  100000000  200000000  300000000  400000000  500000000  1000000000 )
declare -a ZS=(    50000     500000    1000000    1500000    2000000    2500000      5000000 )

# ── INICIO ───────────────────────────────────────────────────
echo "============================================================"
echo "  Job:       ${SLURM_JOB_ID}"
echo "  Nodo:      $(hostname)"
echo "  Imagen:    ${CONTAINER_IMAGE}"
echo "  CPUs:      ${SLURM_CPUS_PER_TASK}"
echo "  Inicio:    $(date)"
echo "============================================================"
pwd

# Crear carpeta de resultados (visible desde el nodo)
mkdir -p "${PWD}/resultados"

# ── STEP 0: instalar psutil en el contenedor nombrado ────────
# (Ray y numpy ya vienen en la imagen; psutil es el único extra)
echo ""
echo ">>> Setup: instalando psutil en el contenedor..."
srun --container-image="${CONTAINER_IMAGE}" \
     --container-name="${CONTAINER_NAME}" \
     --container-workdir="${PWD}" \
     pip install --quiet psutil
echo ">>> Setup completado."

# ── EXPERIMENTOS ─────────────────────────────────────────────
TOTAL=${#NS[@]}

for i in "${!NS[@]}"; do
    N="${NS[$i]}"
    Z="${ZS[$i]}"
    NUM=$((i + 1))

    echo ""
    echo "========================================"
    echo "  Experimento ${NUM}/${TOTAL}"
    echo "  N=${N}   ventana=${Z}"
    echo "  Inicio: $(date)"
    echo "========================================"

    srun --container-name="${CONTAINER_NAME}" \
         --container-workdir="${PWD}" \
         python3 media_movil_ray.py \
             --n       "${N}" \
             --ventana "${Z}" \
             --output-dir "${PWD}/resultados"

    EXIT_CODE=$?
    if [ "${EXIT_CODE}" -ne 0 ]; then
        echo "  ⚠️  Experimento ${NUM} finalizó con error (código ${EXIT_CODE})."
        echo "      Revisa RAM disponible para N=${N}."
    fi
done

# ── RESUMEN FINAL ─────────────────────────────────────────────
echo ""
echo "============================================================"
echo "  TODOS LOS EXPERIMENTOS COMPLETADOS"
echo "  Fin: $(date)"
echo "============================================================"
echo "  Archivos generados en ${PWD}/resultados/:"
ls -lh "${PWD}/resultados/"
echo "============================================================"
