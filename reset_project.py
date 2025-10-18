# reset_project.py
import os
import shutil
import sys


def reset_project():
    """
    Sterge toate directoarele si fisierele generate de proiect,
    pentru a o lua de la zero cu preprocesarea, antrenarea si testarea.
    """
    print("\n" + "=" * 60)
    print("RESETARE PROIECT".center(60))
    print("=" * 60 + "\n")

    # Directoarele care vor fi sterse
    dirs_to_delete = [
        "models",  # Modele salvate
        "plots",  # Grafice si vizualizari
        "processed_data"  # Date preprocesate
    ]

    # Fisiere de log care ar trebui sterse
    files_to_delete = [
        "preprocessing.log",
        "training.log",
        "*.log",  # Orice alt fisier log
        "*.h5"  # Modele suplimentare salvate in directorul principal
    ]

    # Cere confirmare de la utilizator
    print("ATENTIE: Aceasta actiune va sterge urmatoarele directoare si fisiere:")
    for d in dirs_to_delete:
        print(f"  - {d}/")
    for f in files_to_delete:
        print(f"  - {f}")

    confirmation = input("\nEsti sigur ca vrei sa stergi toate aceste date? (da/nu): ")

    if confirmation.lower() != "da":
        print("\nOperatiunea a fost anulata.")
        return

    # Sterge directoarele
    for directory in dirs_to_delete:
        if os.path.exists(directory):
            try:
                shutil.rmtree(directory)
                print(f"✓ Directorul '{directory}' a fost sters cu succes.")
            except Exception as e:
                print(f"✗ Eroare la stergerea directorului '{directory}': {e}")
        else:
            print(f"- Directorul '{directory}' nu exista, se ignora.")

    # Sterge fisiere
    import glob
    for file_pattern in files_to_delete:
        for file_path in glob.glob(file_pattern):
            try:
                os.remove(file_path)
                print(f"✓ Fisierul '{file_path}' a fost sters cu succes.")
            except Exception as e:
                print(f"✗ Eroare la stergerea fisierului '{file_path}': {e}")

    print("\nResetarea proiectului a fost finalizata.")
    print("Acum poti reincepe procesul de preprocesare, antrenare si testare.")


def clean_pycache():
    """Sterge fisierele cache Python pentru a curata complet proiectul"""
    pycache_dirs = []

    # Cauta toate directoarele __pycache__
    for root, dirs, files in os.walk('.'):
        for dir in dirs:
            if dir == "__pycache__":
                pycache_dirs.append(os.path.join(root, dir))

    # Sterge directoarele __pycache__
    if pycache_dirs:
        print("\nStergere fisiere cache Python...")
        for cache_dir in pycache_dirs:
            try:
                shutil.rmtree(cache_dir)
                print(f"✓ Sters {cache_dir}")
            except Exception as e:
                print(f"✗ Eroare la stergerea {cache_dir}: {e}")

    # Sterge fisierele .pyc
    pyc_files = []
    for root, dirs, files in os.walk('.'):
        for file in files:
            if file.endswith('.pyc'):
                pyc_files.append(os.path.join(root, file))

    if pyc_files:
        print("\nStergere fisiere .pyc...")
        for pyc in pyc_files:
            try:
                os.remove(pyc)
                print(f"✓ Sters {pyc}")
            except Exception as e:
                print(f"✗ Eroare la stergerea {pyc}: {e}")


if __name__ == "__main__":
    # Adauga argumente optionale pentru a include curatarea cache-urilor
    if len(sys.argv) > 1 and sys.argv[1] == "--all":
        reset_project()
        clean_pycache()
    else:
        reset_project()
        print("\nSfat: Ruleaza cu argumentul '--all' pentru a sterge si fisierele cache Python:")
        print("python reset_project.py --all")