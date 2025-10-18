import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
import time
import os


# Configurare GPU memory
def configurare_gpu():
    gpus=tf.config.experimental.list_physical_devices('GPU')
    if gpus:
        try:
            for gpu in gpus:
                tf.config.experimental.set_memory_growth(gpu, True)
            print(f"GPU:{gpus}")
        except RuntimeError as e:
            print(f"Eroare la config GPU:{e}")

# Fct pentru incarcare model antrenat
def incarca_model(model_path):
    """
    Incarca modelul din fisierul specificat

    Args:
        model_path: calea catre model

    Returns:
        model: model ales
    """
    print(f"Incarcare model de la calea: {model_path}")


    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Modelul nu a fost gasit la calea: {model_path}")


    model = load_model(model_path)
    print("Model incarcat")

    return model


# Fct pentru gasire cel mai recent model
def gaseste_model_recent(director="models"):
    """
    Cel mai nou model salvat

    Args:
        director: Directorul modelelor

    Returns:
        model_path: Calea pentru cel mai recent model
    """
    # verificare director
    if not os.path.exists(director):
        raise FileNotFoundError(f"Directorul {director} nu exista")

    # Toate modelele
    model_files = [f for f in os.listdir(director) if f.endswith('.h5')]

    if not model_files:
        raise FileNotFoundError(f"Nu s-a gasit niciun model in directorul {director}!")


    model_files.sort(key=lambda x: os.path.getmtime(os.path.join(director, x)), reverse=True)
    model_path = os.path.join(director, model_files[0])

    print(f"Se va folosi modelul: {model_path}")
    return model_path


# Fct pentru preprocesarea unui  frame
def preprocesare_frame(frame, img_size):
    """
    procesare un singur frame pt predict (redimensionare si normalizare)

    Args:
        frame: Frame-ul capturat de la camera web
        img_size: Dimensiunea la care trebuie redimensionat frame-ul

    Returns:
        frame_procesat: frame-ul preprocesat
    """
    #redimensionare
    frame_procesat = cv2.resize(frame, (img_size, img_size))

    #normalizare
    frame_procesat = frame_procesat / 255.0

    return frame_procesat


# Fct principala
def detectie_timp_real(model, class_names, seq_length=16, img_size=96, display_confidence=True):
    """
    Detectia in timp real

    Args:
        model: Modelul incarcat
        class_names: Lista cu numele claselor
        seq_length: Nr de frame-uri in secvența
        img_size: Dimensiunea frame-urilor
        display_confidence: bara de confidence
    """
    # cam web
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("Eroare: Camera web nu poate fi deschisa")
        return

    print("Camera web deschisa cu succes!")

    # Buffer pt a stoca frame-urile
    frame_buffer = []

    # Variabile pt medierea predictiilor (pentru stabilitate)
    pred_scores = np.zeros(len(class_names))
    smooth_factor = 0.4  # Factor de netezire (0-1)

    print("Detectie in timp real. Apasa 'Q' pentru a iesi")


    prev_time = time.time()
    fps_counter = 0
    fps = 0

    while True:
        # capt frames
        ret, frame = cap.read()

        if not ret:
            print("Eroare la citirea frame-ului de la camera web!")
            break


        fps_counter += 1
        if (time.time() - prev_time) > 1:
            fps = fps_counter
            fps_counter = 0
            prev_time = time.time()

        # Preprocesare frame
        processed_frame = preprocesare_frame(frame, img_size)


        frame_buffer.append(processed_frame)

        # Mentinere buffer la dimensiunea corecta
        if len(frame_buffer) > seq_length:
            frame_buffer.pop(0)

        # Predictie cand avem nr corect de frames (16)=seq_length
        if len(frame_buffer) == seq_length:
            # Pregătire input pentru model
            input_data = np.expand_dims(np.array(frame_buffer), axis=0)

            # Predictie
            prediction = model.predict(input_data, verbose=0)[0]

            # Netezire predictii pt stabilitate
            pred_scores = smooth_factor * prediction + (1 - smooth_factor) * pred_scores

            # clasa prezisa
            pred_class_idx = np.argmax(pred_scores)
            activity = class_names[pred_class_idx]
            confidence = pred_scores[pred_class_idx]

            # Afisare predictie
            text = f"{activity.upper()}: {confidence:.2f}"
            cv2.putText(frame, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

            #Afisare FPS
            fps_text = f"FPS: {fps}"
            # FPS-urile in partea dreapta
            fps_text_size = cv2.getTextSize(fps_text, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)[0]
            fps_x = frame.shape[1] - fps_text_size[0] - 10
            cv2.putText(frame, fps_text, (fps_x, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

            #afisare bare de confidentialitate in partea stanga
            if display_confidence:
                for i, (act, score) in enumerate(zip(class_names, pred_scores)):
                    # Calcul lungime bara in functie de confidence
                    bar_length = int(score * 200)

                    # Pozitia Y pentru bara curenta
                    y_pos = 60 + i * 30

                    # Culoarea barei (verde pentru clasa prezisa, albastru pt restul)
                    color = (0, 255, 0) if i == pred_class_idx else (255, 0, 0)

                    # Desenare bara
                    cv2.rectangle(frame, (10, y_pos), (10 + bar_length, y_pos + 20), color, -1)

                    # Txt pentru clasa si confidence
                    cv2.putText(frame, f"{act}: {score:.2f}", (220, y_pos + 15),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

        # Afisare
        cv2.imshow('Recunoastere activitati{pushup,wave,climb_stairs}', frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    # Eliberare resurse
    cap.release()
    cv2.destroyAllWindows()
    print("Detectie finalizata.")


# Fct pentru testare model pe video
def test_cu_videoclip(model, video_path, class_names, seq_length=16, img_size=96):
    """
    testare model pe video

    Args:
        model: Modelul incarcat
        video_path:calea catre video
        class_names: Lista cu numele claselor
        seq_length: Nr de frame-uri in secvența
        img_size: Dimensiunea frame-urilor
    """

    if not os.path.exists(video_path):
        print(f"Eroare: Videoclipul {video_path} nu există!")
        return

    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        print(f"Eroare: Videoclipul {video_path} nu poate fi deschis")
        return

    print(f"Videoclip deschis: {video_path}")


    frame_buffer = []

    # Variabile pentru medierea predictiilor
    pred_scores = np.zeros(len(class_names))
    smooth_factor = 0.6



    prev_time = time.time()
    fps_counter = 0
    fps = 0

    while True:
        # Citire frame
        ret, frame = cap.read()

        if not ret:
            break

        # Preprocesare frame
        processed_frame = preprocesare_frame(frame, img_size)

        # Add buffer
        frame_buffer.append(processed_frame)

        # buffer la dim corecta
        if len(frame_buffer) > seq_length:
            frame_buffer.pop(0)

        # Pred la suficiente frame-uri
        if len(frame_buffer) == seq_length:

            input_data = np.expand_dims(np.array(frame_buffer), axis=0)

            # predictie
            prediction = model.predict(input_data, verbose=0)[0]

            # Netezire predictii
            pred_scores = smooth_factor * prediction + (1 - smooth_factor) * pred_scores

            # Clasa prezisa
            pred_class_idx = np.argmax(pred_scores)
            activity = class_names[pred_class_idx]
            confidence = pred_scores[pred_class_idx]

            # afisare predictie
            text = f"{activity.upper()}: {confidence:.2f}"
            cv2.putText(frame, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)


            fps_text = "Test Video"

            fps_text_size = cv2.getTextSize(fps_text, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)[0]
            fps_x = frame.shape[1] - fps_text_size[0] - 10
            cv2.putText(frame, fps_text, (fps_x, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)


            for i, (act, score) in enumerate(zip(class_names, pred_scores)):
                bar_length = int(score * 200)
                y_pos = 60 + i * 30
                color = (0, 255, 0) if i == pred_class_idx else (255, 0, 0)
                cv2.rectangle(frame, (10, y_pos), (10 + bar_length, y_pos + 20), color, -1)
                cv2.putText(frame, f"{act}: {score:.2f}", (220, y_pos + 15),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)


        cv2.imshow('Test Videoclip', frame)


        if cv2.waitKey(25) & 0xFF == ord('q'):
            break


    cap.release()
    cv2.destroyAllWindows()
    print("Test finalizat.")


# Fct principala modul
def detect_activity(model_path=None, test_video=None):
    """
    Control process

    Args:
        model_path: Calea pt model daca nu se alege folosesc cel mai nou model
        test_video: calea pt video daca nu se alege se foloseste camea web
    """
    # Importul parametrilor din modulul de preprocesare
    try:
        from preprocesare import IMG_SIZE, SEQ_LENGTH, CLASSES
    except ImportError:
        IMG_SIZE = 96
        SEQ_LENGTH = 16
        CLASSES = ['wave','climb_stairs','pushup']

    # Configurare GPU
    configurare_gpu()

    # gasesc si incarc modelul
    if model_path is None:
        try:
            model_path = gaseste_model_recent()
        except FileNotFoundError as e:
            print(f"Eroare: {e}")
            return

    model = incarca_model(model_path)


    if test_video is not None:
        test_cu_videoclip(model, test_video, CLASSES, SEQ_LENGTH, IMG_SIZE)
    else:
        detectie_timp_real(model, CLASSES, SEQ_LENGTH, IMG_SIZE)


