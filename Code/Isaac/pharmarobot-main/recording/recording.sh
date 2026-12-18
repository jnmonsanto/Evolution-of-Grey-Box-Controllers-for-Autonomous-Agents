#!/bin/bash

# --- 1. CONFIGURAÇÃO ---
PASTA_DESTINO="$1"

if [ -z "$PASTA_DESTINO" ]; then
    echo "⚠️  ERRO: Tens de indicar o caminho!"
    exit 1
fi

# O TRUQUE ESTÁ AQUI: '-p' cria todas as subpastas necessárias
mkdir -p "$PASTA_DESTINO"

# ... resto do código de trap e roslaunch ...

# Preparar limpeza
cleanup() {
    echo "🛑 A parar tudo..."
    kill $LAUNCH_PID
    exit
}
trap cleanup SIGINT

# Iniciar Sensores
echo "🚀 A iniciar sensores..."
roslaunch pharma_bringup pharma_sensors.launch &
LAUNCH_PID=$!
sleep 5

# Ir para a pasta e gravar
cd "$PASTA_DESTINO"

echo "🔴 A GRAVAR EM: $(pwd)"
rosbag record -a --split --size=1024