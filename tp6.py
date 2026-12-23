# -*- coding: utf-8 -*-
"""
TP N°6 - Vision par ordinateur : Extraction des caractéristiques et Classification
Solution complète (Parties 1 à 5)
"""
import sys
import numpy as np
import cv2
import matplotlib
import matplotlib.pyplot as plt
from skimage.feature import graycomatrix, local_binary_pattern
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Passer "--no-show" pour ne pas ouvrir les fenêtres (sauvegarde des figures seulement)
SHOW = "--no-show" not in sys.argv
if not SHOW:
    matplotlib.use("Agg")

# =====================================================================
# Partie 1 : Descripteur de Texture LBP
# =====================================================================
print("=" * 70)
print("PARTIE 1 : LBP")
print("=" * 70)

patch_lbp = np.array([
    [30, 80, 45],
    [20, 45, 90],
    [45, 10, 55]
])


def calculer_lbp(fenetre):
    # 1. Récupérer la valeur du pixel central
    centre = fenetre[1, 1]

    # Coordonnées des 8 voisins dans le sens horaire (départ : haut-gauche)
    coords = [(0, 0), (0, 1), (0, 2), (1, 2), (2, 2), (2, 1), (2, 0), (1, 0)]

    code_binaire = ""
    for r, c in coords:
        # 2. Ajouter "1" si le voisin >= centre, sinon "0"
        if fenetre[r, c] >= centre:
            code_binaire += "1"
        else:
            code_binaire += "0"

    # 3. Convertir la chaîne binaire en entier décimal (base 2)
    valeur_decimale = int(code_binaire, 2)

    return code_binaire, valeur_decimale


binaire, decimal = calculer_lbp(patch_lbp)
print(f"Code binaire : {binaire} | Valeur décimale : {decimal}")

# Question d'analyse : luminosité +20
binaire2, decimal2 = calculer_lbp(patch_lbp + 20)
print(f"Après +20     : {binaire2} | Valeur décimale : {decimal2}")
print("=> Code identique : le LBP est invariant aux changements monotones de luminosité.")

# =====================================================================
# Partie 2 : Matrice de Cooccurrence (GLCM)
# =====================================================================
print("\n" + "=" * 70)
print("PARTIE 2 : GLCM")
print("=" * 70)

image_glcm = np.array([
    [0, 0, 1, 1],
    [1, 1, 2, 2],
    [0, 1, 2, 2]
], dtype=np.uint8)


def calculer_glcm_horizontale(img, nb_niveaux=3):
    # Initialiser une matrice de zéros de taille (nb_niveaux, nb_niveaux)
    P = np.zeros((nb_niveaux, nb_niveaux), dtype=int)
    hauteur, largeur = img.shape

    # Parcourir chaque pixel ayant un voisin de droite
    for y in range(hauteur):
        for x in range(largeur - 1):
            pixel_courant = img[y, x]
            voisin_droite = img[y, x + 1]

            # Incrémenter la case correspondante dans P
            P[pixel_courant, voisin_droite] += 1

    return P


P_manuel = calculer_glcm_horizontale(image_glcm)
print("Matrice GLCM (implémentation manuelle) :\n", P_manuel)

P_skimage = graycomatrix(image_glcm, distances=[1], angles=[0], levels=3,
                         symmetric=False, normed=False)
print("\nMatrice GLCM (Scikit-Image) :\n", P_skimage[:, :, 0, 0])
print("\nIdentiques :", np.array_equal(P_manuel, P_skimage[:, :, 0, 0]))
print("Nombre total de paires :", P_manuel.sum())

# =====================================================================
# Partie 3 : Gradients et Descripteur SIFT simplifié
# =====================================================================
print("\n" + "=" * 70)
print("PARTIE 3 : Gradients / SIFT")
print("=" * 70)

img_sift = np.array([
    [62, 73, 83, 101, 110, 98],
    [78, 88, 82, 120, 126, 110],
    [81, 89, 94, 130, 127, 124],
    [92, 78, 87, 141, 135, 119],
    [88, 86, 103, 136, 133, 129],
    [79, 97, 109, 123, 136, 142]
], dtype=np.float64)

# 1. Vecteurs 1D de Sobel
hy = np.array([[1], [2], [1]], dtype=np.float64)   # lissage (colonne 3x1)
hx = np.array([[-1, 0, 1]], dtype=np.float64)      # dérivée (ligne 1x3)

# Reconstruire Mx (3x3) et My (3x3) par produit matriciel (@)
Mx = hy @ hx        # (3x1)@(1x3) -> [[-1,0,1],[-2,0,2],[-1,0,1]]
My = hx.T @ hy.T    # (3x1)@(1x3) -> [[-1,-2,-1],[0,0,0],[1,2,1]]
print("Mx =\n", Mx)
print("My =\n", My)

# 2. Convolution 2D
Ix_full = cv2.filter2D(img_sift, -1, np.flip(Mx))
Iy_full = cv2.filter2D(img_sift, -1, np.flip(My))

# Zone centrale 4x4 (indices 1 à 4) : pas d'effet de bord
Ix = Ix_full[1:5, 1:5]
Iy = Iy_full[1:5, 1:5]
print("\nIx (4x4) :\n", Ix)
print("\nIy (4x4) :\n", Iy)

# 3. Module et orientation
Ig = np.sqrt(Ix ** 2 + Iy ** 2)
Ior = np.degrees(np.arctan2(Iy, Ix)) % 360

print("\nModule Ig (4x4) :\n", np.round(Ig, 2))
print("\nOrientation Ior (4x4) :\n", np.round(Ior, 1))

# Bonus : histogramme d'orientations SIFT (8 bins de 45°, pondéré par le module)
hist_sift, _ = np.histogram(Ior, bins=8, range=(0, 360), weights=Ig)
print("\nHistogramme SIFT 8 bins (pondéré par Ig) :\n", np.round(hist_sift, 2))
print("Orientation dominante : bin", np.argmax(hist_sift),
      f"=> [{np.argmax(hist_sift) * 45}°, {np.argmax(hist_sift) * 45 + 45}°[")

# =====================================================================
# Partie 4 : Détecteur de coins de Harris
# =====================================================================
print("\n" + "=" * 70)
print("PARTIE 4 : Harris")
print("=" * 70)

I_harris = np.array([
    [0, 0, 0, 0, 0],
    [0, 200, 200, 200, 200],
    [0, 200, 200, 200, 200],
    [0, 200, 200, 200, 200],
    [0, 200, 200, 200, 200]
], dtype=np.float64)

Sx = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float64)
Sy = np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=np.float64)

Ix_h = cv2.filter2D(I_harris, -1, np.flip(Sx))
Iy_h = cv2.filter2D(I_harris, -1, np.flip(Sy))

Ix_W = Ix_h[1:4, 1:4]
Iy_W = Iy_h[1:4, 1:4]
print("Ix_W :\n", Ix_W)
print("Iy_W :\n", Iy_W)

# 1. Matrice de structure M
M11 = np.sum(Ix_W ** 2)
M22 = np.sum(Iy_W ** 2)
M12 = np.sum(Ix_W * Iy_W)

M = np.array([[M11, M12],
              [M12, M22]])

# 2. det, trace, R
k = 0.05
det_M = np.linalg.det(M)
trace_M = np.trace(M)
R = det_M - k * trace_M ** 2

print("Matrice M :\n", M)
print(f"det(M)   : {det_M:.2f}")
print(f"trace(M) : {trace_M:.2f}")
print(f"Score R : {R:.2f}")
print("Valeurs propres :", np.round(np.linalg.eigvalsh(M), 2))

# 3. Conclusion
seuil = 1e-6 * trace_M ** 2 if trace_M > 0 else 1e-6   # tolérance numérique
if R > seuil:
    print("Conclusion : pixel (2,2) = COIN (R >> 0, deux valeurs propres grandes)")
elif R < -seuil:
    print("Conclusion : pixel (2,2) = CONTOUR (R < 0, une seule valeur propre grande)")
else:
    print("Conclusion : pixel (2,2) = RÉGION HOMOGÈNE (|R| ≈ 0)")

# =====================================================================
# Partie 5 : Classification LBP + SVM sur Digits
# =====================================================================
print("\n" + "=" * 70)
print("PARTIE 5 : LBP + SVM (Digits)")
print("=" * 70)

digits = load_digits()
images = digits.images
labels = digits.target
print(f"Dataset chargé : {images.shape[0]} images de taille "
      f"{images.shape[1]}x{images.shape[2]}")


def extraire_descripteur_lbp(image, P=8, R=1):
    # Conversion en entier (valeurs 0..16) : évite l'avertissement float de skimage
    lbp = local_binary_pattern(image.astype(np.uint8), P=P, R=R, method='uniform')
    n_bins = P + 2
    hist, _ = np.histogram(lbp.ravel(), bins=n_bins, range=(0, n_bins))
    hist = hist.astype("float")
    hist /= (hist.sum() + 1e-7)
    return hist


X = np.array([extraire_descripteur_lbp(img) for img in images])
y = labels
print("Forme de X :", X.shape)

indices = np.arange(len(y))   # pour retrouver l'image d'origine de chaque test
X_train, X_test, y_train, y_test, idx_train, idx_test = train_test_split(
    X, y, indices, test_size=0.2, random_state=42, stratify=y
)

modele_svm = SVC(kernel='rbf', C=10.0, gamma='scale', random_state=42)
modele_svm.fit(X_train, y_train)

y_pred = modele_svm.predict(X_test)

precision = accuracy_score(y_test, y_pred)
print(f"\nPrécision globale du SVM sur descripteurs LBP : {precision * 100:.2f} %\n")
print("Rapport de classification :\n", classification_report(y_test, y_pred))

cm = confusion_matrix(y_test, y_pred)
print("Matrice de confusion (LBP) :\n", cm)

# --- Question d'analyse : comparaison avec les 64 pixels bruts ---
X_brut = digits.data   # (1797, 64)
Xb_train, Xb_test, yb_train, yb_test = train_test_split(
    X_brut, y, test_size=0.2, random_state=42, stratify=y
)
svm_brut = SVC(kernel='rbf', C=10.0, gamma='scale', random_state=42)
svm_brut.fit(Xb_train, yb_train)
yb_pred = svm_brut.predict(Xb_test)
precision_brut = accuracy_score(yb_test, yb_pred)
print(f"Précision SVM sur 64 pixels bruts : {precision_brut * 100:.2f} %")

# --- Classe la plus confondue ---
erreurs = cm.sum(axis=1) - np.diag(cm)          # erreurs par classe réelle
rappel = np.diag(cm) / cm.sum(axis=1)
cm_off = cm.copy()
np.fill_diagonal(cm_off, 0)
i, j = np.unravel_index(np.argmax(cm_off), cm_off.shape)
print("Erreurs par classe réelle :", erreurs)
print("Rappel par classe :", np.round(rappel, 2))
print(f"Classe la plus mal reconnue : {np.argmax(erreurs)} "
      f"({erreurs.max()} erreurs / {cm.sum(axis=1)[np.argmax(erreurs)]})")
print(f"Confusion la plus fréquente : {i} prédit comme {j} ({cm_off[i, j]} fois)")

# 6. Visualisation
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
im = axes[0].imshow(cm, cmap='Greens')
axes[0].set_title("Matrice de Confusion (LBP + SVM)")
axes[0].set_xlabel("Classe Prédite")
axes[0].set_ylabel("Classe Réelle")
axes[0].set_xticks(range(10))
axes[0].set_yticks(range(10))
for a in range(10):
    for b in range(10):
        axes[0].text(b, a, cm[a, b], ha="center", va="center",
                     color="white" if cm[a, b] > cm.max() / 2 else "black", fontsize=8)
plt.colorbar(im, ax=axes[0])

idx = 0
# CORRECTION : le code d'origine images[y_test == ...] plante (masque de 360
# appliqué à un tableau de 1797). On utilise l'indice d'origine de l'échantillon.
axes[1].imshow(images[idx_test[idx]], cmap='gray')
axes[1].set_title(f"Exemple Test - Réel: {y_test[idx]} | Prédit: {y_pred[idx]}")
axes[1].axis('off')

plt.tight_layout()
plt.savefig("confusion_lbp_svm.png", dpi=130)
if SHOW:
    plt.show()
