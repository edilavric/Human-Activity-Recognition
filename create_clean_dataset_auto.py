import cv2
import os
import numpy as np
import shutil
from tqdm import tqdm
import tensorflow as tf


def create_clean_dataset_auto(input_dir, output_dir, target_classes=['walk', 'jump', 'wave'],
                              max_videos_per_class=50):
    """
    Creează automat un dataset curat selectând cele mai bune videoclipuri

    Args:
        input_dir: Directorul care conține setul de date HMDB51
        output_dir: Directorul pentru setul de date curățat
        target_classes: Clasele care vor fi procesate
        max_videos_per_class: Numărul maxim de videoclipuri per clasă în output
    """
    # Creează directorul principal pentru output dacă nu există
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    # Creează subdirectoarele pentru clasele țintă
    for class_name in target_classes:
        class_output_dir = os.path.join(output_dir, class_name)
        if not os.path.exists(class_output_dir):
            os.makedirs(class_output_dir)

    print("Inițializare evaluare automată...")

    # Procesează fiecare clasă țintă
    for class_name in target_classes:
        class_dir = os.path.join(input_dir, class_name)

        if not os.path.exists(class_dir):
            print(f"AVERTISMENT: Directorul {class_dir} nu există!")
            continue

        print(f"\n=== Evaluare videoclipuri pentru clasa: {class_name} ===")

        # Obține lista de videoclipuri din director
        video_files = [f for f in os.listdir(class_dir)
                       if f.endswith(('.avi', '.mp4', '.mov'))]

        print(f"Găsite {len(video_files)} videoclipuri pentru evaluare.")

        # Calculează scorurile de calitate pentru fiecare videoclip
        video_scores = []

        for video_file in tqdm(video_files, desc=f"Evaluare {class_name}"):
            video_path = os.path.join(class_dir, video_file)

            # Evaluează calitatea videoclipului
            quality_score = evaluate_video_quality(video_path)

            if quality_score > 0:  # Verifică dacă videoclipul a putut fi procesat
                video_scores.append((video_path, quality_score))

        # Sortează videoclipurile după scor și selectează pe cele mai bune
        video_scores.sort(key=lambda x: x[1], reverse=True)
        selected_videos = video_scores[:max_videos_per_class]

        print(f"Selectate {len(selected_videos)} din {len(video_scores)} videoclipuri procesate.")

        # Copiază videoclipurile selectate în directorul de output
        for video_path, score in selected_videos:
            video_file = os.path.basename(video_path)
            output_path = os.path.join(output_dir, class_name, video_file)

            print(f"Copiere {video_file} (scor {score:.2f}) în {output_dir}/{class_name}/")
            shutil.copy2(video_path, output_path)

    # Afișează statisticile finale
    print("\n=== Statistici dataset curățat ===")
    total_videos = 0

    for class_name in target_classes:
        class_output_dir = os.path.join(output_dir, class_name)
        num_videos = len([f for f in os.listdir(class_output_dir)
                          if f.endswith(('.avi', '.mp4', '.mov'))])
        total_videos += num_videos
        print(f"Clasa {class_name}: {num_videos} videoclipuri")

    print(f"Total videoclipuri în dataset-ul curățat: {total_videos}")


def evaluate_video_quality(video_path):
    """
    Evaluează automat calitatea unui videoclip pentru recunoașterea activităților

    Args:
        video_path: Calea către videoclipul de evaluat

    Returns:
        float: Scorul de calitate (0-5, unde 5 este cel mai bun)
              Returnează 0 pentru videoclipuri care nu pot fi procesate
    """
    try:
        # Deschide videoclipul
        cap = cv2.VideoCapture(video_path)

        if not cap.isOpened():
            print(f"EROARE: Nu s-a putut deschide {os.path.basename(video_path)}")
            return 0

        # Obține proprietățile videoclipului
        width = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
        height = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
        fps = cap.get(cv2.CAP_PROP_FPS)
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        # Verificări de bază
        if width <= 0 or height <= 0 or fps <= 0 or frame_count <= 0:
            print(f"EROARE: Proprietăți invalide pentru {os.path.basename(video_path)}")
            cap.release()
            return 0

        # Scoruri componente
        resolution_score = min(5, max(1, (width * height) / (320 * 240)))  # Rezoluție
        duration_score = min(5, max(1, frame_count / (fps * 3)))  # Durata (ideal 3+ secunde)

        # Extrage frame-uri pentru analiza mișcării
        num_samples = min(30, frame_count)  # Numărul de frame-uri de analizat
        frame_indices = np.linspace(0, frame_count - 1, num_samples, dtype=int)

        frames = []
        for idx in frame_indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ret, frame = cap.read()
            if ret:
                # Convertește la grayscale pentru analiza mișcării
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                frames.append(gray)

        cap.release()

        if len(frames) < 2:
            return 0

        # Calculează fluxul optic sau diferența între frame-uri
        motion_scores = []
        for i in range(1, len(frames)):
            # Calculează diferența dintre frame-uri consecutive
            diff = cv2.absdiff(frames[i], frames[i - 1])
            motion_score = np.mean(diff) / 255.0 * 5  # Normalizare la 0-5
            motion_scores.append(motion_score)

        # Calculează deviația standard a mișcării pentru a identifica mișcări consistente
        motion_std = np.std(motion_scores)
        consistency_score = 5 - min(5, motion_std * 10)  # O valoare mică a std indică mișcare uniformă

        # Verifică dacă există prea puțină mișcare
        avg_motion = np.mean(motion_scores)
        if avg_motion < 0.1:  # Aproape statică
            motion_score = 1  # Scor scăzut pentru videoclipuri statice
        else:
            motion_score = min(5, avg_motion * 10)  # Scor ridicat pentru mișcare suficientă

        # Calculează scorul final (media ponderată)
        weights = {
            'resolution': 0.1,
            'duration': 0.2,
            'motion': 0.5,
            'consistency': 0.2
        }

        final_score = (
                weights['resolution'] * resolution_score +
                weights['duration'] * duration_score +
                weights['motion'] * motion_score +
                weights['consistency'] * consistency_score
        )

        return final_score

    except Exception as e:
        print(f"EROARE la procesarea {os.path.basename(video_path)}: {e}")
        return 0


if __name__ == "__main__":
    # Configurare
    input_dataset = "full_dataset"
    output_dataset = "hmdb_dataset_clean"
    classes_to_process = ["walk", "jump", "wave"]
    max_videos = 120  # Numărul maxim de videoclipuri selectate pentru fiecare clasă

    print(f"Începe crearea automată a dataset-ului curățat din {input_dataset} în {output_dataset}")
    create_clean_dataset_auto(input_dataset, output_dataset, classes_to_process, max_videos)

    print("\nProcesul a fost finalizat cu succes!")
    print(f"Dataset-ul curățat a fost creat în directorul: {output_dataset}")