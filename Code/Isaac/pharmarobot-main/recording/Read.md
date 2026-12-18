# 🤖Sensor Acquisition System

Este pacote contém os scripts de inicialização (drivers) e gravação de datasets.  
O sistema está configurado para operar com **Ouster LiDAR**, **FLIR Boson**, **RealSense D455** e **Câmaras Ximea**.

---

## 🚀 Como Usar (Modo Automático)

O sistema utiliza um **Script** que automatiza todo o processo: liga os sensores, cria a pasta de destino e inicia a gravação.

### 1. Ligar e Gravar

# Exemplo: Gravar no projeto PHARMA, mês Janeiro, Teste 1  
- `cd ~/catkin_ws/src/pharma_bringup/launch` 
- `./recording.sh ~/ros1_bags/PHARMA/Janeiro/Teste1`  

O que o script faz:  
- Cria a árvore de pastas: `~/ros1_bags/PHARMA/Janeiro/Teste1` 
- Inicia os drivers dos sensores em background  
- Espera 5 segundos para estabilização  
- Começa a gravar todos os tópicos (-a) nessa pasta  
- Divide os ficheiros automaticamente a cada 1GB  

### 2. Parar a Gravação

Para parar a gravação, basta pressionar Ctrl + C no terminal.  
O script possui um sistema de segurança (trap) que encerra automaticamente os drivers dos sensores, evitando processos "zombie". 

