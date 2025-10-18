import os
import tensorflow as tf
import numpy as np
import time
import tkinter as tk
from tkinter import ttk, filedialog, scrolledtext, messagebox


def create_directories():
    """ directoarele necesare pentru proiect."""
    directories = ["models", "plots", "processed_data"]
    for directory in directories:
        if not os.path.exists(directory):
            os.makedirs(directory)
            print(f"Directorul '{directory}' a fost creat.")


class ActivityRecognitionApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Sistem de Recunoastere a Activitatilor")
        self.root.geometry("800x600")
        self.root.minsize(800, 600)


        create_directories()


        self.create_widgets()

    def create_widgets(self):
        """ elementele interfetei grafice"""
        # Titlu principal
        title_frame = ttk.Frame(self.root)
        title_frame.pack(fill=tk.X, padx=10, pady=10)

        title_label = ttk.Label(title_frame, text="SISTEM DE RECUNOASTERE A ACTIVITATILOR",
                                font=("Arial", 16, "bold"))
        title_label.pack()

        # Cadru pentru butoane si consola
        main_frame = ttk.Frame(self.root)
        main_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

        # Cadru pt butoane
        button_frame = ttk.Frame(main_frame)
        button_frame.pack(side=tk.LEFT, fill=tk.Y, padx=(0, 10))

        # Stil pentru butoane
        style = ttk.Style()
        style.configure("TButton", padding=10, font=("Arial", 10))

        # Butoane pt diferitele functionalitati
        ttk.Button(button_frame, text="1. Preprocesare date",
                   command=self.preprocess_data).pack(fill=tk.X, pady=5)

        ttk.Button(button_frame, text="2. Antrenare model",
                   command=self.train_model).pack(fill=tk.X, pady=5)

        ttk.Button(button_frame, text="3. Detectie activitati (camera web)",
                   command=self.detect_activity_webcam).pack(fill=tk.X, pady=5)

        ttk.Button(button_frame, text="4. Testare model pe videoclip",
                   command=self.test_on_video).pack(fill=tk.X, pady=5)

        ttk.Button(button_frame, text="5. Informatii model",
                   command=self.view_model_info).pack(fill=tk.X, pady=5)

        ttk.Button(button_frame, text="6. Ruleaza tot procesul",
                   command=self.run_all).pack(fill=tk.X, pady=5)

        ttk.Separator(button_frame, orient=tk.HORIZONTAL).pack(fill=tk.X, pady=10)

        ttk.Button(button_frame, text="Iesire",
                   command=self.root.destroy).pack(fill=tk.X, pady=5)

        # Consola pt afisare mesaje
        console_frame = ttk.LabelFrame(main_frame, text="Consola")
        console_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)

        self.console = scrolledtext.ScrolledText(console_frame, wrap=tk.WORD,
                                                 width=50, height=20)
        self.console.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        self.console.config(state=tk.DISABLED)

    def log_message(self, message):
        """ mesaj in consola"""
        self.console.config(state=tk.NORMAL)
        self.console.insert(tk.END, message + "\n")
        self.console.see(tk.END)
        self.console.config(state=tk.DISABLED)
        # Actualizeaza interfata
        self.root.update()

    def select_model(self):
        """selectare model"""
        models_dir = "models"

        # Verifica daca directorul exista
        if not os.path.exists(models_dir):
            messagebox.showerror("Eroare", f"Directorul {models_dir} nu exista!")
            return None


        model_files = [f for f in os.listdir(models_dir) if f.endswith('.h5')]

        if not model_files:
            messagebox.showerror("Eroare", f"Nu s-a gasit niciun model in directorul {models_dir}!")
            return None

        # Sortare dupa data de creare (de la cel mai recent)
        model_files.sort(key=lambda x: os.path.getmtime(os.path.join(models_dir, x)), reverse=True)

        #  fereastra de dialog pt selectarea modelului
        select_window = tk.Toplevel(self.root)
        select_window.title("Selectare model")
        select_window.geometry("500x300")
        select_window.transient(self.root)
        select_window.grab_set()

        ttk.Label(select_window, text="Selectati un model:").pack(pady=10)


        model_frame = ttk.Frame(select_window)
        model_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=5)


        scrollbar = ttk.Scrollbar(model_frame)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)

        model_listbox = tk.Listbox(model_frame, yscrollcommand=scrollbar.set)
        model_listbox.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar.config(command=model_listbox.yview)

        # modelele in lista
        for i, model in enumerate(model_files):
            creation_time = os.path.getmtime(os.path.join(models_dir, model))
            creation_time_str = time.ctime(creation_time)
            model_listbox.insert(tk.END, f"{model} (creat la: {creation_time_str})")

        #optiune pentru cale personalizata
        model_listbox.insert(tk.END, "Specificare cale manuala...")

        selected_model_path = [None]  # lista pentru a putea modifica valoarea din functii interne

        def on_select():
            """Fct apelata cand utilizatorul selecteaza un model"""
            selection = model_listbox.curselection()
            if not selection:
                messagebox.showwarning("Avertisment", "Va rugam sa selectati un model.")
                return

            index = selection[0]
            if index == len(model_files):  # Utilizatorul a ales "Specificare cale manuala..."
                file_path = filedialog.askopenfilename(
                    title="Selectati modelul",
                    filetypes=[("Model files", "*.h5"), ("All files", "*.*")]
                )
                if file_path:
                    if not os.path.exists(file_path):
                        messagebox.showerror("Eroare", f"Fisierul {file_path} nu exista!")
                        return
                    selected_model_path[0] = file_path
                    select_window.destroy()
            else:
                selected_model_path[0] = os.path.join(models_dir, model_files[index])
                select_window.destroy()

        # Buton pt selectare
        ttk.Button(select_window, text="Selectare", command=on_select).pack(pady=10)
        self.root.wait_window(select_window)

        return selected_model_path[0]

    def preprocess_data(self):
        """Preprocesare date"""
        self.log_message("\n" + "=" * 50)
        self.log_message("PASUL 1: PREPROCESARE DATE")
        self.log_message("=" * 50 + "\n")

        try:
            self.log_message("Incepere preprocesare date...")

            from preprocesare import preprocess_data
            X_train, X_val, y_train, y_val = preprocess_data()

            # Salvare date preprocesate pentru utilizare ulterioara
            np.save("processed_data/X_train.npy", X_train)
            np.save("processed_data/X_val.npy", X_val)
            np.save("processed_data/y_train.npy", y_train)
            np.save("processed_data/y_val.npy", y_val)

            self.log_message("\nDatele preprocesate au fost salvate in directorul 'processed_data'")
            self.log_message("\nPreprocesarea datelor a fost finalizata cu succes!")

            messagebox.showinfo("Finalizat", "Preprocesarea datelor a fost finalizata ")

        except Exception as e:
            error_msg = f"\nEroare in timpul preprocesarii: {e}"
            self.log_message(error_msg)
            messagebox.showerror("Eroare", error_msg)

    def train_model(self):
        """Antrenare model"""
        self.log_message("\n" + "=" * 50)
        self.log_message("PASUL 2: ANTRENARE MODEL")
        self.log_message("=" * 50 + "\n")

        try:
            #  datele preprocesate
            if os.path.exists("processed_data/X_train.npy"):
                self.log_message("Incarcare date preprocesate...")
                X_train = np.load("processed_data/X_train.npy")
                X_val = np.load("processed_data/X_val.npy")
                y_train = np.load("processed_data/y_train.npy")
                y_val = np.load("processed_data/y_val.npy")
                self.log_message("Date preprocesate incarcate cu succes!")
            else:
                error_msg = "Nu s-au gasit date preprocesate. Rulati mai intai pasul de preprocesare."
                self.log_message(error_msg)
                messagebox.showwarning("Avertisment", error_msg)
                return

            self.log_message("Incepe antrenarea modelului...")
            from preprocesare import CLASSES, IMG_SIZE, SEQ_LENGTH, NUM_CLASSES, BATCH_SIZE, EPOCHS
            from train import antrenare

            model_path = antrenare(
                X_train, X_val, y_train, y_val,
                CLASSES, SEQ_LENGTH, IMG_SIZE, NUM_CLASSES,
                BATCH_SIZE, EPOCHS
            )

            self.log_message(f"\nModelul a fost antrenat si salvat la: {model_path}")
            self.log_message("\nAntrenarea modelului a fost finalizata cu succes!")

            messagebox.showinfo("Finalizat",
                                f"Antrenarea modelului a fost finalizata cu succes\nModelul a fost salvat la: {model_path}")

        except Exception as e:
            error_msg = f"\nEroare in timpul antrenarii: {e}"
            self.log_message(error_msg)
            messagebox.showerror("Eroare", error_msg)

    def detect_activity_webcam(self):
        """Detectie activitati in timp real cu camera web"""
        self.log_message("\n" + "=" * 50)
        self.log_message("PASUL 3: DETECTIE ACTIVITATI IN TIMP REAL")
        self.log_message("=" * 50 + "\n")

        try:
            #  modelul pentru detectie
            self.log_message("Selectati modelul pentru detectie...")
            model_path = self.select_model()
            if not model_path:
                self.log_message("Selectarea modelului a fost anulata.")
                return

            self.log_message(f"Model selectat: {model_path}")
            self.log_message("Pornire detectie activitati in timp real...")

            from activity_detection import detect_activity
            detect_activity(model_path)

            self.log_message("Detectie finalizata.")

        except Exception as e:
            error_msg = f"\nEroare in timpul detectiei: {e}"
            self.log_message(error_msg)
            messagebox.showerror("Eroare", error_msg)

    def test_on_video(self):
        """Testare model pe un videoclip"""
        self.log_message("\n" + "=" * 50)
        self.log_message("TESTARE MODEL PE VIDEOCLIP")
        self.log_message("=" * 50 + "\n")

        try:
            #  modelul pentru detectie
            self.log_message("Selectati modelul pentru testare...")
            model_path = self.select_model()
            if not model_path:
                self.log_message("Selectarea modelului a fost anulata.")
                return

            #  calea catre videoclip
            self.log_message("Selectati videoclipul pentru testare...")
            video_path = filedialog.askopenfilename(
                title="Selectati videoclipul",
                filetypes=[("Video files", "*.mp4 *.avi *.mov"), ("All files", "*.*")]
            )

            if not video_path:
                self.log_message("Selectarea videoclipului a fost anulata.")
                return

            if not os.path.exists(video_path):
                error_msg = f"Eroare: Fisierul {video_path} nu exista!"
                self.log_message(error_msg)
                messagebox.showerror("Eroare", error_msg)
                return

            self.log_message(f"Model selectat: {model_path}")
            self.log_message(f"Videoclip selectat: {video_path}")
            self.log_message("Pornire testare...")

            from activity_detection import detect_activity
            detect_activity(model_path, video_path)

            self.log_message("Testare finalizata.")

        except Exception as e:
            error_msg = f"\nEroare in timpul testarii: {e}"
            self.log_message(error_msg)
            messagebox.showerror("Eroare", error_msg)

    def view_model_info(self):
        """Vizualizare informatii model"""
        self.log_message("\n" + "=" * 50)
        self.log_message("VIZUALIZARE INFORMATII MODEL")
        self.log_message("=" * 50 + "\n")

        try:
            #  modelul pentru a vizualiza informatii
            self.log_message("Selectati modelul pentru vizualizare informatii...")
            model_path = self.select_model()
            if not model_path:
                self.log_message("Selectarea modelului a fost anulata.")
                return

            self.log_message(f"Model selectat: {model_path}")
            self.log_message("Incarcare informatii model...")

            from tensorflow.keras.models import load_model
            model = load_model(model_path)

            self.log_message("\nStructura modelului:")

            # informatiile despre model
            import io
            import sys

            old_stdout = sys.stdout
            new_stdout = io.StringIO()
            sys.stdout = new_stdout

            model.summary()

            sys.stdout = old_stdout
            model_summary = new_stdout.getvalue()

            self.log_message(model_summary)

            # Afiseaza data crearii modelului
            creation_time = os.path.getmtime(model_path)
            creation_time_str = time.ctime(creation_time)
            file_size = os.path.getsize(model_path) / (1024 * 1024)  # Conversie la MB

            self.log_message(f"\nInformatii model:")
            self.log_message(f"- Cale: {model_path}")
            self.log_message(f"- Data crearii: {creation_time_str}")
            self.log_message(f"- Dimensiune: {file_size:.2f} MB")

        except Exception as e:
            error_msg = f"\nEroare la vizualizarea informatiilor modelului: {e}"
            self.log_message(error_msg)
            messagebox.showerror("Eroare", error_msg)

    def run_all(self):
        """ tot procesul"""
        self.log_message("\n" + "=" * 50)
        self.log_message("RULEAZA TOT PROCESUL")
        self.log_message("=" * 50 + "\n")

        # Confirma ca utilizatorul vrea sa ruleze tot procesul
        confirm = messagebox.askyesno("Confirmare",
        "Acest proces va rula toti pasii: preprocesare, antrenare si detectie. Continuati?")
        if not confirm:
            self.log_message("Operatiunea a fost anulata.")
            return

        try:
            # Pasul 1: Preprocesare
            self.log_message("\n" + "=" * 50)
            self.log_message("PASUL 1: PREPROCESARE DATE")
            self.log_message("=" * 50 + "\n")

            from preprocesare import preprocess_data
            X_train, X_val, y_train, y_val = preprocess_data()

            # Salveaza datele preprocesate
            np.save("processed_data/X_train.npy", X_train)
            np.save("processed_data/X_val.npy", X_val)
            np.save("processed_data/y_train.npy", y_train)
            np.save("processed_data/y_val.npy", y_val)
            self.log_message("\nDatele preprocesate au fost salvate.")

            # Pasul 2: Antrenare
            self.log_message("\n" + "=" * 50)
            self.log_message("PASUL 2: ANTRENARE MODEL")
            self.log_message("=" * 50 + "\n")

            from preprocesare import CLASSES, IMG_SIZE, SEQ_LENGTH, NUM_CLASSES, BATCH_SIZE, EPOCHS
            from train import antrenare

            model_path = antrenare(
                X_train, X_val, y_train, y_val,
                CLASSES, SEQ_LENGTH, IMG_SIZE, NUM_CLASSES,
                BATCH_SIZE, EPOCHS
            )

            # Pasul 3: Detectie
            self.log_message("\n" + "=" * 50)
            self.log_message("PASUL 3: DETECTIE ACTIVITATI IN TIMP REAL")
            self.log_message("=" * 50 + "\n")

            from activity_detection import detect_activity
            detect_activity(model_path)

        except Exception as e:
            error_msg = f"\nEroare in timpul procesului: {e}"
            self.log_message(error_msg)
            messagebox.showerror("Eroare", error_msg)


# Functia principala
def main():
    root = tk.Tk()
    app = ActivityRecognitionApp(root)
    root.mainloop()
if __name__ == "__main__":
    main()