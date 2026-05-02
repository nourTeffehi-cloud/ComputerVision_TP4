import os
import numpy as np
from PyQt5 import QtWidgets, uic
from PyQt5.QtWidgets import QFileDialog, QMessageBox
from PyQt5.QtGui import QPixmap, QImage
import cv2
import sys
from scipy.io import wavfile
from scipy.fft import fft, ifft
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

qtcreator_file = "design.ui"
Ui_MainWindow, QtBaseClass = uic.loadUiType(qtcreator_file)


# ─────────────────────────────────────────────────────────
#  Fenêtre principale
# ─────────────────────────────────────────────────────────
class DesignWindow(QtWidgets.QMainWindow, Ui_MainWindow):
    def __init__(self):
        super(DesignWindow, self).__init__()
        self.setupUi(self)
        self.btn_load_wav.clicked.connect(self.handle_load_audio)
        self.btn_validate_resample.clicked.connect(self.handle_resampling)
        self.btn_compress_audio.clicked.connect(self.handle_audio_compression)
        self.btn_load_video.clicked.connect(self.handle_load_video)
        self.btn_compress_video.clicked.connect(self.handle_video_compression)

        self.audio_signal = None
        self.fe = None

    def get_audio_info(self,file_path):
        """
        Lit un fichier audio .wav et retourne ses caractéristiques principales.

        Paramètres
        ----------
        file_path : str
            Chemin vers le fichier audio (.wav)

        Retour
        ------
        info : dict
            Dictionnaire contenant :
            - type : 'Mono' ou 'Stéréo'
            - fe : fréquence d’échantillonnage (Hz)
            - nb_echantillons : nombre total d’échantillons
            - duree : durée totale en secondes
            - signal : données du signal audio (numpy array)
        """

        # Lecture du fichier audio
        fe, signal = wavfile.read(file_path)

        # Nombre d'échantillons
        if signal.ndim == 1:
            nb_echantillons = signal.shape[0]
            signal_type = "Mono"
        else:
            nb_echantillons = signal.shape[0]
            signal_type = "Stéréo"

        # Durée du signal (en secondes)
        duree = nb_echantillons / fe

        # Création du dictionnaire de sortie
        info = {
            "type": signal_type,
            "frequence_echantillonnage": fe,
            "nb_echantillons": nb_echantillons,
            "duree": round(duree, 2),
            "signal": signal
        }

        return info


    def plot_to_pixmap(self,signal, fe, filename="temp_signal.png"):
        """
        Convertit un signal numérique en image affichable (QPixmap).

        Paramètres
        ----------
        signal : numpy.ndarray
            Signal audio (mono de préférence)
        fe : int
            Fréquence d'échantillonnage (Hz)
        filename : str
            Nom du fichier image temporaire

        Retour
        ------
        pixmap : QPixmap
            Image du signal prête à être affichée dans un QLabel
        """

        # Désactiver le mode interactif (important pour PyQt)
        plt.ioff()

        # Création de l'axe temporel
        temps = np.arange(len(signal)) / fe

        # Tracé du signal
        plt.figure(figsize=(6, 2))
        plt.plot(temps, signal, color="blue", linewidth=0.8)
        plt.xlabel("Temps (secondes)")
        plt.ylabel("Amplitude")
        plt.title("Représentation temporelle du signal")
        plt.tight_layout()

        # Sauvegarde de l'image
        plt.savefig(filename)
        plt.close()

        # Chargement de l'image pour PyQt
        pixmap = QPixmap(filename)

        return pixmap

    def handle_load_audio(self):
        """
        Gestionnaire d'événement du bouton 'Charger le fichier .wav'
        """

        # 1. Ouvrir la boîte de dialogue (filtrée .wav)
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "Charger un fichier audio",
            "",
            "Fichiers audio (*.wav)"
        )

        # Si l'utilisateur annule
        if not file_path:
            return

        try:
            # 2. Lecture et extraction des informations audio
            audio_info = self.get_audio_info(file_path)

            # Sauvegarde pour les traitements futurs
            self.audio_signal = audio_info["signal"]
            self.fe = audio_info["frequence_echantillonnage"]

            # 3. Mise à jour des caractéristiques dans l'interface
            self.audio_features.setText(
                f"Type : {audio_info['type']}\n"
                f"Fréquence d’échantillonnage : {audio_info['frequence_echantillonnage']} Hz\n"
                f"Nombre d’échantillons : {audio_info['nb_echantillons']}\n"
                f"Durée : {audio_info['duree']} s"
            )

            # 4. Conversion en mono si le signal est stéréo
            if self.audio_signal.ndim > 1:
                mono_signal = self.audio_signal[:, 0]
            else:
                mono_signal = self.audio_signal

            # 5. Génération du graphique et affichage
            pixmap = self.plot_to_pixmap(mono_signal, self.fe)
            self.label_signal_temporel.setPixmap(pixmap)
            self.label_signal_temporel.setScaledContents(True)

        except Exception as error:
            QMessageBox.critical(
                self,
                "Erreur",
                f"Erreur lors du chargement du fichier audio :\n{error}"
            )

    def resample_signal(self,signal, factor):
        """
        Réduit la fréquence d’échantillonnage d’un signal
        en conservant un échantillon sur 'factor'.

        Paramètres
        ----------
        signal : numpy.ndarray
            Signal audio original
        factor : int
            Facteur de sous-échantillonnage (ex : 2, 4, 8)

        Retour
        ------
        signal_resampled : numpy.ndarray
            Signal sous-échantillonné
        """

        # 1. Vérification de l’existence des données
        if signal is None or factor <= 0:
            return None

        # 2. Sous-échantillonnage par slicing
        signal_resampled = signal[::factor]

        return signal_resampled

    def plot_comparison_to_pixmap(self, original, resampled, factor):
        """
        Génère un graphique comparatif :
        Signal original (bleu) vs signal sous-échantillonné (rouge)
        """
        plt.ioff()
        plt.figure(figsize=(6, 2))

        # 1. Tracer le signal original (limité à 10000 points)
        plt.plot(original[:10000],
                 color='blue',
                 linewidth=0.8,
                 label="Original")

        # 2. Tracer le signal sous-échantillonné
        indices = np.arange(0, len(resampled[:10000 // factor])) * factor
        plt.plot(indices,
                 resampled[:10000 // factor],
                 color='red',
                 linewidth=0.6,
                 label=f"Fe/{factor}")

        plt.legend()
        plt.tight_layout()

        temp_filename = "temp_resample.png"
        plt.savefig(temp_filename)
        plt.close()

        return QPixmap(temp_filename)

    def handle_resampling(self):
        """
        Gestionnaire du bouton 'Valider' de la section Échantillonnage
        """

        # 1. Vérifier qu'un fichier audio a été chargé
        if self.audio_signal is None:
            QMessageBox.warning(
                self,
                "Avertissement",
                "Veuillez d'abord charger un fichier audio."
            )
            return

        # 2. Déterminer le facteur de division
        if self.radio_fe2.isChecked():
            factor = 2
        elif self.radio_fe4.isChecked():
            factor = 4
        elif self.radio_fe8.isChecked():
            factor = 8
        else:
            QMessageBox.warning(
                self,
                "Avertissement",
                "Veuillez sélectionner une fréquence d’échantillonnage."
            )
            return

        # 3. Extraire un signal mono
        if self.audio_signal.ndim > 1:
            original_signal = self.audio_signal[:, 0]
        else:
            original_signal = self.audio_signal

        # 4. Sous-échantillonnage
        resampled_signal = self.resample_signal(original_signal, factor)

        # 5. Mise à jour de l'affichage
        pixmap = self.plot_comparison_to_pixmap(
            original_signal,
            resampled_signal,
            factor
        )

        self.label_signal_echantillonne.setPixmap(pixmap)
        self.label_signal_echantillonne.setScaledContents(True)

    def compress_audio_logic(self, signal, r=128):
        """
        Compression audio par seuillage dans le domaine fréquentiel.

        Paramètres
        ----------
        signal : numpy.ndarray
            Signal audio temporel (mono)
        r : int
            Facteur de compression (par défaut 128)

        Retour
        ------
        signal_compressed : numpy.ndarray
            Signal temporel compressé
        spectrum : numpy.ndarray
            Module du spectre de Fourier après compression
        """

        # ───────── i. Transformation (FFT) ─────────
        z = fft(signal)
        N = len(z)

        # ───────── ii. Calcul du seuil s ─────────
        modules = np.abs(z)
        modules_sorted = np.sort(modules)

        # Conserver seulement 100/r % des composantes
        index_seuil = int(N * (1 - 1 / r))
        seuil = modules_sorted[index_seuil]

        # ───────── iii. Filtrage (seuillage) ─────────
        z_compressed = z.copy()
        z_compressed[modules < seuil] = 0

        # ───────── iv. Reconstruction (IFFT) ─────────
        signal_compressed = ifft(z_compressed).real

        return signal_compressed, np.abs(z_compressed)

    def handle_audio_compression(self):
        """
        Gestionnaire du bouton 'Compresser' (compression audio FFT)
        """

        # 1. Vérifier qu'un signal est chargé
        if self.audio_signal is None:
            QMessageBox.warning(
                self,
                "Avertissement",
                "Veuillez d'abord charger un fichier audio."
            )
            return

        # 2. Extraire un canal mono si nécessaire
        if self.audio_signal.ndim > 1:
            mono_signal = self.audio_signal[:, 0]
        else:
            mono_signal = self.audio_signal

        # 3. Appeler la fonction de compression (r = 128)
        compressed_signal, spectrum = self.compress_audio_logic(
            mono_signal,
            r=128
        )

        # 4. Affichage du spectre fréquentiel (modules FFT)
        plt.ioff()
        plt.figure(figsize=(6, 2))
        plt.plot(spectrum, color='purple', linewidth=0.8)
        plt.title("Spectre du signal après compression")
        plt.xlabel("Indice fréquentiel")
        plt.ylabel("Amplitude")
        plt.tight_layout()

        temp_filename = "temp_spectre.png"
        plt.savefig(temp_filename)
        plt.close()

        # Mise à jour du QLabel
        self.label_spectre.setPixmap(QPixmap(temp_filename))
        self.label_spectre.setScaledContents(True)

    def handle_load_video(self):
        """
        Gestionnaire du bouton 'Charger la vidéo'
        """

        # 1. Boîte de dialogue (formats .avi et .mp4)
        video_path, _ = QFileDialog.getOpenFileName(
            self,
            "Charger une vidéo",
            "",
            "Fichiers vidéo (*.avi *.mp4)"
        )

        if not video_path:
            return

        # Sauvegarder le chemin pour la compression ultérieure
        self.video_path = video_path

        # 2. Ouverture du flux vidéo
        cap = cv2.VideoCapture(video_path)

        if not cap.isOpened():
            QMessageBox.critical(
                self,
                "Erreur",
                "Impossible d'ouvrir le fichier vidéo."
            )
            return

        # 3. Extraction des métadonnées
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        nb_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        # Affichage des caractéristiques
        self.video_features.setText(
            f"Fichier : {os.path.basename(video_path)}\n"
            f"Résolution : {width} x {height}\n"
            f"FPS : {fps:.2f}\n"
            f"Nombre de trames : {nb_frames}"
        )

        # 4. Lecture de la première trame
        ret, frame = cap.read()
        if ret:
            self.display_frame(frame)

        cap.release()

    def display_frame(self, frame):
        """
        Affiche une trame vidéo dans le QLabel 'label_video_preview'
        """

        # Conversion BGR (OpenCV) → RGB
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        h, w, ch = frame_rgb.shape
        bytes_per_line = ch * w

        qimg = QImage(
            frame_rgb.data,
            w,
            h,
            bytes_per_line,
            QImage.Format_RGB888
        )

        pixmap = QPixmap.fromImage(qimg)
        self.label_video_preview.setPixmap(pixmap)
        self.label_video_preview.setScaledContents(True)

    def handle_video_compression(self):
        """
        Génère une version compressée de la vidéo chargée
        """

        # 1. Vérifier qu'une vidéo est chargée
        if not hasattr(self, "video_path") or self.video_path is None:
            QMessageBox.warning(
                self,
                "Avertissement",
                "Veuillez d'abord charger une vidéo."
            )
            return

        # 2. Récupération des paramètres utilisateur
        try:
            new_fps = float(self.edit_fps.toPlainText())
            new_width = int(self.edit_width.toPlainText())
            new_height = int(self.edit_height.toPlainText())
        except ValueError:
            QMessageBox.warning(
                self,
                "Erreur",
                "Veuillez entrer des valeurs numériques valides (FPS, Width, Height)."
            )
            return

        # Codec sélectionné
        codec_item = self.list_codec.currentItem()
        if codec_item is None:
            QMessageBox.warning(
                self,
                "Erreur",
                "Veuillez sélectionner un codec."
            )
            return

        codec_name = codec_item.text()
        fourcc = cv2.VideoWriter_fourcc(*codec_name)

        # 3. Ouverture de la vidéo originale
        cap = cv2.VideoCapture(self.video_path)

        if not cap.isOpened():
            QMessageBox.critical(
                self,
                "Erreur",
                "Impossible d'ouvrir la vidéo."
            )
            return

        # Nom de la vidéo compressée
        output_path = "video_compressed.avi"

        # Initialisation du VideoWriter
        out = cv2.VideoWriter(
            output_path,
            fourcc,
            new_fps,
            (new_width, new_height)
        )

        # 4. Traitement trame par trame
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            resized_frame = cv2.resize(frame, (new_width, new_height))
            out.write(resized_frame)

        cap.release()
        out.release()

        # 5. Analyse comparative des tailles
        original_size = os.path.getsize(self.video_path) / (1024 * 1024)  # MB
        compressed_size = os.path.getsize(output_path) / (1024 * 1024)  # MB

        # Mise à jour de l'interface
        self.video_results.setText(
            f"Ancienne taille : {original_size:.2f} MB\n"
            f"Nouvelle taille : {compressed_size:.2f} MB\n"
            f"Résolution : {new_width} x {new_height}\n"
            f"FPS : {new_fps}\n"
            f"Codec : {codec_name}"
        )
# ─────────────────────────────────────────────────────────
if __name__ == "__main__":
    app = QtWidgets.QApplication(sys.argv)
    window = DesignWindow()
    window.show()
    sys.exit(app.exec_())