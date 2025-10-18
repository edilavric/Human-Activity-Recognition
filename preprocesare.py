import os
import cv2
import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split
from tensorflow.keras.utils import to_categorical
import subprocess

#Configurare memorie pt GPU
def configurare_gpu():
    gpus=tf.config.experimental.list_physical_devices('GPU')
    if gpus:
        try:
            for gpu in gpus:
                tf.config.experimental.set_memory_growth(gpu, True)
            print(f"GPU:{gpus}")
        except RuntimeError as e:
            print(f"Eroare la config GPU:{e}")

#PARAMETRI:
IMG_SIZE=96 #dim redimensionare frames
SEQ_LENGTH=16 # nr de frame-uri din fiecare video
BATCH_SIZE=8 # dim batch pt antrenare
EPOCHS=100 # nr max de epoci
MAX_VIDEOS_PER_CLASS=100 # nr maxim de videos per categorie


CLASSES=['climb_stairs','pushup','wave']
NUM_CLASSES=len(CLASSES)

#Fct pt inarcare si preprocesare video
def extract_frames(video_path, seq_length, img_size):
    """
    Fct pentru extragere frames
    :param video_path: cale video
    :param seq_length: nr frames
    :param img_size: dim imagine

    """
    cap=cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Eroare la deschiderea videoclipului:{video_path}")
        return None

    #Verificare dimensiuni valide
    width=cap.get(cv2.CAP_PROP_FRAME_WIDTH)
    height=cap.get(cv2.CAP_PROP_FRAME_HEIGHT)

    if width<=0 or height<=0:
        print(f"Dimensiuni gresite pt {video_path}:{width}x{height}")
        cap.release()
        return None
    frames=[]
    frame_count=int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    all_frames=[]
    while True:
        ret,frame=cap.read()
        if not ret:
            break


        if frame is  None or frame.size==0:
            continue

        #Convertire RGB
        if len(frame.shape)==2:
            frame=cv2.cvtColor(frame,cv2.COLOR_GRAY2BGR)

        #Redimnesionare
        frame=cv2.resize(frame,(img_size,img_size))

        #Normalizare
        frame=frame.astype(np.float32)/255.0

        all_frames.append(frame)
    cap.release()


    if len(all_frames)==0:
        print(f"Nu s-au extras frame-uri din video:{video_path}")
        return None

    #Regularizare pt frame-uri
    if len(all_frames)>=seq_length:
        indices=np.linspace(0,len(all_frames)-1,seq_length,dtype=int)
        frames=[all_frames[i] for i in indices]

    else:
        frames=all_frames+[all_frames[-1]]*(seq_length-len(all_frames))
        frames=frames[:seq_length]
    return np.array(frames)

#Fct pt incarcare date

def load_data(data_dir,classes,seq_length,img_size,max_videos_per_class=100):
    """
    Incarcare videos din directoare si procesare
    :param data_dir:
    :param classes:
    :param seq_length:
    :param img_size:
    :param max_videos_per_class:
    :return:
    """
    X=[] #secventele de frame-uri
    y=[] #etichetele sau clasele

    for class_index, class_name in enumerate(classes):
        class_dir=os.path.join(data_dir,class_name)
        print(f"Procesare clasa:{class_name}")

        if not os.path.isdir(class_dir):
            print(f"Directorul {class_dir} nu exista")
            continue

        #Procesam fiecare video din director
        video_files=[f for f in os.listdir(class_dir)
                     if f.endswith(('.avi','.mp4','.mov'))]
        #Limitare nr de videoclipuri la max_videos_per_class
        if max_videos_per_class is not None and len(video_files)>max_videos_per_class:
            print(f"Limitare la {max_videos_per_class} videos pt clasa {class_name}")
            np.random.shuffle(video_files)#random
            video_files=video_files[:max_videos_per_class]


        for video_file in video_files:
            video_path=os.path.join(class_dir,video_file)

            #Extragere si preprocesare frames
            frames=extract_frames(video_path,seq_length,img_size)
            if frames is not None:
                X.append(frames)
                y.append(class_index)

        print(f"Finalizare procesare date pentru clasa {class_name}")

    X=np.array(X)
    y=np.array(y)
    y = to_categorical(y, num_classes=len(classes))
    return X,y



#Fct principala pt preprocesare
def preprocess_data(max_videos_per_class=None):
    """
    Fct principala
    :param max_videos_per_class: nr maxim de videos pt procesat per clasa
    :return:
    """
    #Config gpu
    configurare_gpu()

    #Calea catre dataset
    data_dir="hmdb_dataset"
    print("Incarcare si preprocesare date:")
    X,y=load_data(data_dir,CLASSES,SEQ_LENGTH,IMG_SIZE,MAX_VIDEOS_PER_CLASS)
    print(f"Date incarcate:{X.shape}, etichete:{y.shape}")

    #Impartire set de antrenare si validare( 80 cu 20)
    X_train,X_val,y_train,y_val=train_test_split(X,y,test_size=0.2,random_state=42)

    print(f"Date antrenare:{X_train.shape}, etichete:{y_train.shape}")
    print(f"Date validare:{X_val.shape}, etichete:{y_val.shape}")

    return X_train,X_val,y_train,y_val





