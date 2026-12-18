import cv2
import numpy as np
import subprocess

def comparar_alinhado_branco():
    path_ref = '/home/antonio/zero-to-slam/my_map_final.pgm'
    path_real = '/home/antonio/zero-to-slam/my_real_map.pgm'
    output_path = '/home/antonio/zero-to-slam/resultado_perfeito_branco.png'
    
    img_ref = cv2.imread(path_ref, cv2.IMREAD_GRAYSCALE)
    img_real = cv2.imread(path_real, cv2.IMREAD_GRAYSCALE)

    if img_ref is None or img_real is None: return

    # 1. Binarizar
    _, bin_ref = cv2.threshold(img_ref, 200, 255, cv2.THRESH_BINARY_INV)
    _, bin_real = cv2.threshold(img_real, 200, 255, cv2.THRESH_BINARY_INV)

    # 2. CANVAS GIGANTE (Fundo Branco)
    H, W = max(bin_ref.shape, bin_real.shape)
    H, W = H * 3, W * 3
    canvas = np.full((H, W, 3), 255, dtype=np.uint8)

    # --- AJUSTES MANUAIS (Altera aqui os valores que encontraste) ---
    ajuste_x = 350   # Se o azul está à direita do verde, usa valores negativos
    ajuste_y = -345   # Se o azul está abaixo do verde, usa valores negativos
    ajuste_angulo = 42.2
    # ----------------------------------------------------------------

    # 3. Posicionar Simulação (Verde)
    tx, ty = W // 3, H // 3
    M_sim = np.float32([[1, 0, tx], [0, 1, ty]])
    sim_t = cv2.warpAffine(bin_ref, M_sim, (W, H))

    # 4. Posicionar Real (Azul) com os teus ajustes
    centro_r = (bin_real.shape[1] // 2, bin_real.shape[0] // 2)
    M_rot = cv2.getRotationMatrix2D(centro_r, ajuste_angulo, 1.0)
    M_rot[0, 2] += tx + ajuste_x
    M_rot[1, 2] += ty + ajuste_y
    real_t = cv2.warpAffine(bin_real, M_rot, (W, H))

    # 5. Pintar
    canvas[sim_t > 100] = [0, 180, 0]   # Verde
    canvas[real_t > 100] = [255, 0, 0] # Azul
    
    # Sobreposição (Preto)
    match = cv2.bitwise_and(sim_t, real_t)
    canvas[match > 100] = [0, 0, 0]

    # 6. AUTO-CROP (Remover bordas brancas inúteis)
    gray = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY)
    coords = cv2.findNonZero(cv2.bitwise_not(gray))
    if coords is not None:
        x, y, w, h = cv2.boundingRect(coords)
        canvas = canvas[y:y+h, x:x+w]

    # Salvar e Abrir
    cv2.imwrite(output_path, canvas)
    print(f"Imagem salva. X:{ajuste_x}, Y:{ajuste_y}, Ang:{ajuste_angulo}")
    subprocess.run(['xdg-open', output_path])

if __name__ == "__main__":
    comparar_alinhado_branco()