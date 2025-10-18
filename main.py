# main.py4
import os
import tensorflow as tf
import numpy as np
import time


def clear_screen():
    """Curăță ecranul terminalului."""
    # Pentru Windows
    if os.name == 'nt':
        os.system('cls')
    # Pentru Mac și Linux
    else:
        os.system('clear')


def print_header(title):
    """Afișează un header formatat pentru meniu."""
    clear_screen()
    print("\n" + "=" * 60)
    print(f"{title:^60}")
    print("=" * 60 + "\n")


def print_step_header(step_name):
    """Afișează un header pentru pași."""
    print("\n" + "=" * 60)
    print(f"{step_name:^60}")
    print("=" * 60 + "\n")


def wait_for_user():
    """Așteaptă ca utilizatorul să apese Enter pentru a continua."""
    input("\nApasă Enter pentru a continua...")


def create_directories():
    """Creează directoarele necesare pentru proiect."""
    directories = ["models", "plots", "processed_data"]
    for directory in directories:
        if not os.path.exists(directory):
            os.makedirs(directory)
            print(f"Directorul '{directory}' a fost creat.")


def main():
    """Funcția principală care coordonează întregul proces prin meniu interactiv."""
    # Creează directoarele necesare
    create_directories()

    while True:
        print_header("SISTEM DE RECUNOAȘTERE A ACTIVITĂȚILOR")

        print("Selectează o opțiune:")
        print("1. Preprocesare date")
        print("2. Antrenare model")
        print("3. Detecție activități în timp real (camera web)")
        print("4. Testare model pe un videoclip")
        print("5. Vizualizare informații model")
        print("6. Rulează tot procesul (preprocesare -> antrenare -> detecție)")
        print("0. Ieșire")

        choice = input("\nOpțiunea ta: ")

        if choice == '0':
            print("\nLa revedere!")
            break

        elif choice == '1':
            # Pasul 1: Preprocesarea datelor
            print_step_header("PASUL 1: PREPROCESARE DATE")

            try:
                from preprocesare import preprocess_data
                X_train, X_val, y_train, y_val = preprocess_data()

                # Salvează datele preprocesate pentru utilizare ulterioară
                np.save("processed_data/X_train.npy", X_train)
                np.save("processed_data/X_val.npy", X_val)
                np.save("processed_data/y_train.npy", y_train)
                np.save("processed_data/y_val.npy", y_val)
                print("\nDatele preprocesate au fost salvate în directorul 'processed_data'")
                print("\nPreprocesarea datelor a fost finalizată cu succes!")

            except Exception as e:
                print(f"\nEroare în timpul preprocesării: {e}")

            wait_for_user()

        elif choice == '2':
            # Pasul 2: Antrenarea modelului
            print_step_header("PASUL 2: ANTRENARE MODEL")

            try:
                # Încarcă datele preprocesate
                if os.path.exists("processed_data/X_train.npy"):
                    X_train = np.load("processed_data/X_train.npy")
                    X_val = np.load("processed_data/X_val.npy")
                    y_train = np.load("processed_data/y_train.npy")
                    y_val = np.load("processed_data/y_val.npy")
                    print("Date preprocesate încărcate cu succes!")
                else:
                    print("Nu s-au găsit date preprocesate. Rulează mai întâi pasul de preprocesare.")
                    wait_for_user()
                    continue

                from preprocesare import CLASSES, IMG_SIZE, SEQ_LENGTH, NUM_CLASSES, BATCH_SIZE, EPOCHS
                from train import antrenare

                model_path = antrenare(
                    X_train, X_val, y_train, y_val,
                    CLASSES, SEQ_LENGTH, IMG_SIZE, NUM_CLASSES,
                    BATCH_SIZE, EPOCHS
                )

                print(f"\nModelul a fost antrenat și salvat la: {model_path}")
                print("\nAntrenarea modelului a fost finalizată cu succes!")

            except Exception as e:
                print(f"\nEroare în timpul antrenării: {e}")

            wait_for_user()

        elif choice == '3':
            # Pasul 3: Detecția activităților în timp real cu camera web
            print_step_header("PASUL 3: DETECȚIE ACTIVITĂȚI ÎN TIMP REAL")

            try:
                # Selectează modelul pentru detecție
                model_path = select_model()
                if not model_path:
                    wait_for_user()
                    continue

                from activity_detection import detect_activity
                detect_activity(model_path)

            except Exception as e:
                print(f"\nEroare în timpul detecției: {e}")

            wait_for_user()

        elif choice == '4':
            # Testare model pe un videoclip
            print_step_header("TESTARE MODEL PE VIDEOCLIP")

            try:
                # Selectează modelul pentru detecție
                model_path = select_model()
                if not model_path:
                    wait_for_user()
                    continue

                # Solicită calea către videoclip
                video_path = input("\nIntroduceți calea către videoclipul de testat: ")
                if not os.path.exists(video_path):
                    print(f"Eroare: Fișierul {video_path} nu există!")
                    wait_for_user()
                    continue

                from activity_detection import detect_activity
                detect_activity(model_path, video_path)

            except Exception as e:
                print(f"\nEroare în timpul testării: {e}")

            wait_for_user()

        elif choice == '5':
            # Vizualizare informații model
            print_step_header("VIZUALIZARE INFORMAȚII MODEL")

            try:
                # Selectează modelul pentru a vizualiza informații
                model_path = select_model()
                if not model_path:
                    wait_for_user()
                    continue

                from tensorflow.keras.models import load_model
                model = load_model(model_path)

                print("\nStructura modelului:")
                model.summary()

                # Afișează data creării modelului
                creation_time = os.path.getmtime(model_path)
                creation_time_str = time.ctime(creation_time)
                file_size = os.path.getsize(model_path) / (1024 * 1024)  # Conversie la MB

                print(f"\nInformații model:")
                print(f"- Cale: {model_path}")
                print(f"- Data creării: {creation_time_str}")
                print(f"- Dimensiune: {file_size:.2f} MB")

            except Exception as e:
                print(f"\nEroare la vizualizarea informațiilor modelului: {e}")

            wait_for_user()

        elif choice == '6':
            # Rulează tot procesul
            print_step_header("RULEAZĂ TOT PROCESUL")

            # Confirmă că utilizatorul vrea să ruleze tot procesul
            confirm = input("Acest proces va rula toți pașii: preprocesare, antrenare și detecție. Continuați? (d/n): ")
            if confirm.lower() != 'd':
                wait_for_user()
                continue

            try:
                # Pasul 1: Preprocesare
                print_step_header("PASUL 1: PREPROCESARE DATE")
                from preprocesare import preprocess_data
                X_train, X_val, y_train, y_val = preprocess_data()

                # Salvează datele preprocesate
                np.save("processed_data/X_train.npy", X_train)
                np.save("processed_data/X_val.npy", X_val)
                np.save("processed_data/y_train.npy", y_train)
                np.save("processed_data/y_val.npy", y_val)
                print("\nDatele preprocesate au fost salvate.")

                # Pasul 2: Antrenare
                print_step_header("PASUL 2: ANTRENARE MODEL")
                from preprocesare import CLASSES, IMG_SIZE, SEQ_LENGTH, NUM_CLASSES, BATCH_SIZE, EPOCHS
                from train import antrenare

                model_path = antrenare(
                    X_train, X_val, y_train, y_val,
                    CLASSES, SEQ_LENGTH, IMG_SIZE, NUM_CLASSES,
                    BATCH_SIZE, EPOCHS
                )

                # Pasul 3: Detecție
                print_step_header("PASUL 3: DETECȚIE ACTIVITĂȚI ÎN TIMP REAL")
                from activity_detection import detect_activity

                detect_activity(model_path)

            except Exception as e:
                print(f"\nEroare în timpul procesului: {e}")

            wait_for_user()

        else:
            print("\nOpțiune invalidă. Te rog să selectezi o opțiune validă.")
            wait_for_user()


def select_model():
    """Funcție pentru a selecta un model din directorul 'models'."""
    models_dir = "models"

    # Verifică dacă directorul există
    if not os.path.exists(models_dir):
        print(f"Eroare: Directorul {models_dir} nu există!")
        return None

    # Găsește toate fișierele .h5 (modele)
    model_files = [f for f in os.listdir(models_dir) if f.endswith('.h5')]

    if not model_files:
        print(f"Eroare: Nu s-a găsit niciun model în directorul {models_dir}!")
        return None

    # Sortează după data de creare (de la cel mai recent)
    model_files.sort(key=lambda x: os.path.getmtime(os.path.join(models_dir, x)), reverse=True)

    print("\nModele disponibile:")
    for i, model in enumerate(model_files, 1):
        creation_time = os.path.getmtime(os.path.join(models_dir, model))
        creation_time_str = time.ctime(creation_time)
        print(f"{i}. {model} (creat la: {creation_time_str})")

    try:
        choice = int(input("\nSelectează numărul modelului (0 pentru a specifica o cale manuală): "))

        if choice == 0:
            custom_path = input("Introdu calea completă către model: ")
            if not os.path.exists(custom_path):
                print(f"Eroare: Fișierul {custom_path} nu există!")
                return None
            return custom_path
        elif 1 <= choice <= len(model_files):
            return os.path.join(models_dir, model_files[choice - 1])
        else:
            print("Selecție invalidă.")
            return None
    except ValueError:
        print("Te rog să introduci un număr valid.")
        return None


# Execută funcția principală dacă script-ul este rulat direct
if __name__ == "__main__":
    main()