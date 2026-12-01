#!/bin/bash

# FHEB Docker helper: build the image and run the training experiments in a container

IMAGE_NAME="fheb"
CONTAINER_NAME="fheb_container"

show_help() {
    echo "FHEB Docker Execution Helper"
    echo "============================"
    echo "Usage: $0 <command> [options]"
    echo ""
    echo "Commands:"
    echo "  build            Build the Docker image (compiles OpenFHE and FHEB)"
    echo "  build-nocache    Build the Docker image without the cache"
    echo "  run              Start an interactive bash session in the container"
    echo "  run-modules      Run the per-module forward/backward validation (trainModules)"
    echo "  run-reference    Run the plaintext NumPy reference of the modules (validate_modules.py)"
    echo "  run-finetune     Run one encrypted ResNet-20 fine-tuning step on 16 images (tuneResNet20)"
    echo "  clean            Remove the FHEB container if it is still present"
    echo "  clean-image      Remove the FHEB container, image and the Docker build cache"
    echo "  help             Show this help message"
    echo ""
    echo "Options (run-modules, run-finetune):"
    echo "  --threads <n>    Cap the worker threads (and with them the peak memory)"
    echo "  --index <n>      First image of the batch in exported_samples/ (run-finetune, default 0)"
    echo ""
}

THREADS=""
INDEX=""
args=("$@")
for ((i = 1; i < ${#args[@]}; i++)); do
    case "${args[$i]}" in
        --threads)   THREADS="${args[$((i + 1))]}" ;;
        --threads=*) THREADS="${args[$i]#*=}" ;;
        --index)     INDEX="${args[$((i + 1))]}" ;;
        --index=*)   INDEX="${args[$i]#*=}" ;;
    esac
done

RUN_ARGS=(--rm -it --init)

case "$1" in
    build)
        docker build -t "$IMAGE_NAME" .
        ;;
    build-nocache)
        docker build --no-cache -t "$IMAGE_NAME" .
        ;;
    run)
        docker run "${RUN_ARGS[@]}" --name "$CONTAINER_NAME" "$IMAGE_NAME"
        ;;
    run-modules)
        docker run "${RUN_ARGS[@]}" "$IMAGE_NAME" \
            /usr/bin/time -v ./trainModules ${THREADS:+--threads "$THREADS"}
        ;;
    run-reference)
        docker run "${RUN_ARGS[@]}" "$IMAGE_NAME" python3 ../python/training/validate_modules.py
        ;;
    run-finetune)
        docker run "${RUN_ARGS[@]}" "$IMAGE_NAME" \
            /usr/bin/time -v ./tuneResNet20 ${THREADS:+--threads "$THREADS"} ${INDEX:+--index-value "$INDEX"}
        ;;
    clean)
        docker rm -f "$CONTAINER_NAME" 2>/dev/null || true
        ;;
    clean-image)
        docker rm -f "$CONTAINER_NAME" 2>/dev/null || true
        docker rmi -f "$IMAGE_NAME" 2>/dev/null || true
        docker builder prune -f
        ;;
    help|*)
        show_help
        ;;
esac
