import cv2
import numpy as np

def calibracao_final():
    path_ref = '/home/antonio/zero-to-slam/my_map_final.pgm'
    path_real = '/home/antonio/zero-to-slam/my_real_map.pgm'
    
    img_ref = cv2.imread(path_ref, cv2.IMREAD_GRAYSCALE)
    img_real = cv2.imread(path_real, cv2.IMREAD_GRAYSCALE)
    
    if img_ref is None or img_real is None:
        print("Erro: Ficheiros não encontrados!")
        return

    # Binarizar para destacar as paredes
    _, bin_ref = cv2.threshold(img_ref, 200, 255, cv2.THRESH_BINARY_INV)
    _, bin_real = cv2.threshold(img_real, 200, 255, cv2.THRESH_BINARY_INV)

    # Variáveis de ajuste inicial
    off_x, off_y = 0, 0
    angle = 45.0 
    passo = 2 # Pixels por clique

    print("--- COMANDOS DE AJUSTE ---")
    print("W/S: Cima/Baixo | A/D: Esquerda/Direita")
    print("Q/E: Rodar | ENTER: Salvar | ESC: Sair")

    while True:
        h_r, w_r = bin_real.shape
        h_ref, w_ref = bin_ref.shape
        
        # 1. Rotacionar o mapa real
        M_rot = cv2.getRotationMatrix2D((w_r // 2, h_r // 2), angle, 1.0)
        real_rot = cv2.warpAffine(bin_real, M_rot, (w_r, h_r))

        # 2. Aplicar Translação (Movimento para cima/baixo/lados)
        M_trans = np.float32([[1, 0, off_x], [0, 1, off_y]])
        real_final = cv2.warpAffine(real_rot, M_trans, (w_r, h_r))

        # 3. Criar a sobreposição colorida
        h_max, w_max = max(h_ref, h_r), max(w_ref, w_r)
        canvas = np.zeros((h_max, w_max, 3), dtype=np.uint8)
        
        # Mapa Simulado em VERDE
        canvas[0:h_ref, 0:w_ref, 1] = bin_ref
        # Mapa Real em AZUL
        canvas[0:h_r, 0:w_r, 0] = real_final

        # Mostrar com zoom para facilitar o ajuste
        cv2.imshow("Ajuste de Sobreposicao", cv2.resize(canvas, (0,0), fx=0.8, fy=0.8))
        
        key = cv2.waitKey(20) & 0xFF
        
        if key == 13: # ENTER
            cv2.imwrite('/home/antonio/zero-to-slam/mapa_alinhado_final.png', canvas)
            print(f"Salvo! X:{off_x} Y:{off_y} Ang:{angle}")
            break
        elif key == ord('w'): off_y -= passo
        elif key == ord('s'): off_y += passo
        elif key == ord('a'): off_x -= passo
        elif key == ord('d'): off_x += passo
        elif key == ord('q'): angle += 0.5
        elif key == ord('e'): angle -= 0.5
        elif key == 27: # ESC
            break

    cv2.destroyAllWindows()

if __name__ == "__main__":
    calibracao_final()