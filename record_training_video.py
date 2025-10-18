import cv2
import time
import os

def record_training_video(output_dir, class_name, duration=5, filename=None):
    """Inregistrez video"""
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    class_dir = os.path.join(output_dir, class_name)
    if not os.path.exists(class_dir):
        os.makedirs(class_dir)

    if filename is None:
        filename = f"{class_name}_{int(time.time())}.mp4"

    output_path = os.path.join(class_dir, filename)

    # Deschide camera web
    cap = cv2.VideoCapture(0)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = 30

    # Definire codec-ul și creare VideoWriter
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    # Countdown de 3 secunde intre
    for i in range(3, 0, -1):
        print(f"Inregistare in {i}...")
        time.sleep(1)

    print(f"Inregistare {class_name}... ")

    start_time = time.time()
    while time.time() - start_time < duration:
        ret, frame = cap.read()
        if not ret:
            break

        # # Afisare timp
        # remaining = duration - (time.time() - start_time)
        # cv2.putText(frame, f"Înregistrare: {remaining:.1f}s", (10, 30),
        #             cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

        # Afisare  frame si salvare
        cv2.imshow('Inregistrare pentru antrenare', frame)
        out.write(frame)

        # q pt close
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    # Eliberare resursele
    cap.release()
    out.release()
    cv2.destroyAllWindows()

    print(f"Videoclip salvat la: {output_path}")
    return output_path



output_dir = "camera_web_data"

#10 videos pt fiecare clasa
for _ in range(6):
    record_training_video(output_dir, "climb_stairs", duration=5)
    input("Apasa enter pentru urmatorul video")

for _ in range(6):
    record_training_video(output_dir, "pushup", duration=5)
    input("Apasa enter pentru urmatorul video")

for _ in range(6):
    record_training_video(output_dir, "wave", duration=5)
    input("Apasa enter pentru urmatorul video")
