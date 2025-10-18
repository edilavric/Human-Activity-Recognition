#Pt evitarea erorilor
import os
os.environ['TF_XLA_FLAGS'] = '--tf_xla_auto_jit=0'

import cv2
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv3D, MaxPooling3D, BatchNormalization
from tensorflow.keras.layers import Flatten, Dense, Dropout
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import ModelCheckpoint,EarlyStopping,ReduceLROnPlateau
import numpy as np
import matplotlib.pyplot as plt
import os
import time
from tensorflow.python.keras.utils.version_utils import callbacks
from sklearn.metrics import confusion_matrix, classification_report

#Definire model 3D CNN
def create_model(seq_length, img_size, num_classes):
    """
    Creez un model 3D CNN pt recunoastere activitati
    :param seq_length:
    :param img_size:
    :param num_classes:
    :return: modelul definit si compilat
    """
    #Mixed precision pt reducere consum de memorie
    tf.keras.mixed_precision.set_global_policy('mixed_float16')

    model = Sequential([
        #Prima convoltuie 3D- captez caracteristici de baza
        Conv3D(16, kernel_size=(3, 3, 3),padding='same', activation='relu',
               input_shape=(seq_length, img_size, img_size,3)),
        BatchNormalization(),
        MaxPooling3D(pool_size=(1,2, 2)),

        #A doua conv 3D - captez features mai complexe
        Conv3D(32, kernel_size=(3, 3, 3),padding='same', activation='relu'),
        BatchNormalization(),
        MaxPooling3D(pool_size=(2,2, 2)),

        #A treia conv 3D - captez miscari spatio-temporale
        Conv3D(64, kernel_size=(3, 3, 3),padding='same', activation='relu'),
        BatchNormalization(),
        MaxPooling3D(pool_size=(2,2, 2)),

        #A patra convulutie 3D- caract. avansate
        Conv3D(128, kernel_size=(3, 3, 3),padding='same', activation='relu'),
        BatchNormalization(),
        MaxPooling3D(pool_size=(2,2, 2)),

        #Flatten si clasificare
        Flatten(),
        Dense(128, activation='relu'),
        Dropout(0.5),
        Dense(num_classes, activation='softmax')

    ])

    #Compilare cu Adam si rata de invatare potrivita
    optimizer=Adam(learning_rate=0.0005)
    model.compile(
        optimizer=optimizer,
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )

    #Afisez rezumat model
    model.summary()

    return model

#Fct pt antrenare Model

def train_model(X_train, y_train, X_val, y_val,seq_length, img_size, num_classes, batch_size,epochs):
    """
    Antrenare model cu date de antrenare si validare
    :param X_train:  date de antrenament
    :param y_train: etichete de antrenare
    :param X_val:  date de validare
    :param y_val: etichete de validare
    :param seq_length:
    :param img_size:
    :param num_classes:
    :param batch_size:
    :param epochs:
    :return: modelul antrenat si acuratete pierderi
    """
    #Director pt model
    model_dir="models"
    if not os.path.exists(model_dir):
        os.makedirs(model_dir)


    timestamp = int(int(time.time()))
    model_path=os.path.join(model_dir,f"activity_model_{timestamp}.h5")

    #Definire callbacks pt antrenare
    callbacks=[
        #Salvare cel mai bun model dupa acuratete set de validare
        ModelCheckpoint(
            model_path,
            monitor='val_accuracy',
            save_best_only=True,
            mode='max',
            verbose=1
        ),
        #Oprire antrenare daca nu exista imbunatatire
        EarlyStopping(
            monitor='val_accuracy',
            patience=25,
            restore_best_weights=True,
            verbose=1
        ),
        ReduceLROnPlateau(
            monitor='val_accuracy',
            factor=0.3,
            patience=8,
            min_lr=0.000005,
            cooldown=3,
            verbose=1
        ),
        #Eliberare memory intre epoci
        tf.keras.callbacks.LambdaCallback(
            on_epoch_end=lambda epoch, logs:tf.keras.backend.clear_session()
        )
    ]

    #Creare model
    print("Se creeaza modelul")
    model=create_model(seq_length, img_size, num_classes)

    print("Antrenare model")
    history = model.fit(
        X_train,y_train,
        batch_size=batch_size,
        epochs=epochs,
        validation_data=(X_val,y_val),
        callbacks=callbacks,
        verbose=1
    )
    print(f"Antrenare finalizata si model salvat la {model_path}")
    return model, history,model_path

#Vizualiare rezultate
def plot_training_history(history,output_dir="plots"):
    """
    creez si salvez grafice pt acuratete si pierdere
    :param history: istoric antrenare model
    :param output_dir: directorul de salvare grafice
    :return:
    """

    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    #Grafice pt acuratete
    plt.figure(figsize=(12,4))

    plt.subplot(1,2,1)
    plt.plot(history.history['accuracy'], label='Acuratete antrenare')
    plt.plot(history.history['val_accuracy'], label='Acuratete validare')
    plt.title('Acuratete model')
    plt.xlabel('Epoca')
    plt.ylabel('Acuratete')
    plt.legend()

    # Grafic pentru pierdere
    plt.subplot(1, 2, 2)
    plt.plot(history.history['loss'], label='Pierdere antrenare')
    plt.plot(history.history['val_loss'], label='Pierdere validare')
    plt.title('Pierdere model')
    plt.xlabel('Epoca')
    plt.ylabel('Pierdere')
    plt.legend()

    plt.tight_layout()
    # Salvare grafic
    timestamp = int(time.time())
    plt.savefig(os.path.join(output_dir, f'training_history_{timestamp}.png'))
    print(f"Grafic salvat in {os.path.join(output_dir, f'training_history_{timestamp}.png')}")

    #Afisare
    plt.show()

def evaluate_model(model,X_val,y_val,class_names):
    """evaluare model"""

    loss,accuracy=model.evaluate(X_val,y_val,verbose=1)
    print(f"Acuratete pe setul de validare:{accuracy*100:.2f}%")

    # Predictii pe setul de validare
    y_pred = model.predict(X_val)
    y_pred_classes = np.argmax(y_pred, axis=1)
    y_true_classes = np.argmax(y_val, axis=1)

    #Matrice de confuzie
    cm = confusion_matrix(y_true_classes, y_pred_classes)
    cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]

    #Afisez matrice confuzie normalizata
    plt.figure(figsize=(10, 8))
    plt.imshow(cm_normalized, interpolation='nearest', cmap=plt.cm.Blues)
    plt.title('Matrice de confuzie normalizata')
    plt.colorbar()
    tick_marks = np.arange(len(class_names))
    plt.xticks(tick_marks, class_names, rotation=45)
    plt.yticks(tick_marks, class_names)

    thresh = cm_normalized.max() / 2.
    for i in range(cm_normalized.shape[0]):
        for j in range(cm_normalized.shape[1]):
            plt.text(j, i, f'{cm_normalized[i, j]:.2f}',
                     ha="center", va="center",
                     color="white" if cm_normalized[i, j] > thresh else "black")

    plt.tight_layout()
    plt.ylabel('Eticheta reala')
    plt.xlabel('Eticheta prezisa')

    # Salvare matrice confuzie
    timestamp = int(time.time())
    plt.savefig(f'plots/confusion_matrix_{timestamp}.png')
    print(f"Matricea de confuzie a fost salvata in plots/confusion_matrix_{timestamp}.png")


    plt.show()


    report = classification_report(y_true_classes, y_pred_classes, target_names=class_names)
    print("\nRaport de clasificare:")
    print(report)

    return cm

#Fct principala de antrenare

def antrenare(X_train,X_val,y_train,y_val,class_names,seq_length,img_size,num_classes,batch_size,epochs):
    """fct principala pt procesul de antreanre si evaluare"""

    #Antrenare
    model, history, model_path = train_model_with_augmentation(
        X_train, y_train, X_val, y_val,
        seq_length, img_size, num_classes,
        batch_size, epochs
    )
    # model,history,model_path=train_model(
    #     X_train, y_train, X_val, y_val,
    #     seq_length, img_size, num_classes,
    #     batch_size, epochs
    # )

    plot_training_history(history)
    confusion_matrix = evaluate_model(model, X_val, y_val, class_names)
    return model_path


def train_model_with_augmentation(X_train, y_train, X_val, y_val, seq_length, img_size, num_classes, batch_size,epochs):
    """antreanre cu augmentare"""
    model_dir = "models"
    if not os.path.exists(model_dir):
        os.makedirs(model_dir)

    timestamp = int(time.time())
    model_path = os.path.join(model_dir, f"activity_model_augmented_{timestamp}.h5")
    callbacks = [
        ModelCheckpoint(
            model_path,
            monitor='val_accuracy',
            save_best_only=True,
            mode='max',
            verbose=1
        ),
        EarlyStopping(
            monitor='val_accuracy',
            patience=25,
            restore_best_weights=True,
            verbose=1
        ),
        ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.3,
            patience=8,
            min_lr=0.000005,
            cooldown=3,
            verbose=1
        )
    ]

    model = create_model(seq_length, img_size, num_classes)

    def sequence_generator(X, y, batch_size, img_size=img_size):
        num_samples = X.shape[0]
        while True:
            indices = np.random.permutation(num_samples)
            for i in range(0, num_samples, batch_size):
                batch_indices = indices[i:i + batch_size]
                batch_X = X[batch_indices]
                batch_y = y[batch_indices]

                # Aplicare augmentare
                augmented_batch = np.zeros_like(batch_X)
                for j in range(batch_X.shape[0]):  # pt fieacre secv
                    # rotatie pt miscari laterale
                    rotate = np.random.choice([True, False], p=[0.7, 0.3])
                    # zoom pt distante diferite
                    zoom = np.random.choice([True, False], p=[0.6, 0.4])
                    # Brightness pt iluminare dif
                    brightness = np.random.choice([True, False], p=[0.5, 0.5])
                    # Flip
                    flip_horizontal = np.random.choice([True, False], p=[0.8, 0.2])

                    for k in range(batch_X.shape[1]):
                        frame = batch_X[j, k].copy()

                        # Aplicare augmentari
                        if rotate:
                            angle = np.random.uniform(-10, 10)
                            M = cv2.getRotationMatrix2D((img_size / 2, img_size / 2), angle, 1)
                            frame = cv2.warpAffine(frame, M, (img_size, img_size))

                        if zoom:
                            # Zoom random
                            zoom_factor = np.random.uniform(0.8, 1.2)
                            center_x, center_y = img_size / 2, img_size / 2
                            width_zoomed = int(img_size / zoom_factor)
                            height_zoomed = int(img_size / zoom_factor)

                            # Calculare coordonate pentru decupare
                            x1 = int(center_x - width_zoomed / 2)
                            y1 = int(center_y - height_zoomed / 2)
                            x2 = int(center_x + width_zoomed / 2)
                            y2 = int(center_y + height_zoomed / 2)

                            # limite
                            x1 = max(0, x1)
                            y1 = max(0, y1)
                            x2 = min(img_size, x2)
                            y2 = min(img_size, y2)

                            if x2 > x1 and y2 > y1:
                                # Decupare si redimensionare
                                cropped = frame[y1:y2, x1:x2]
                                frame = cv2.resize(cropped, (img_size, img_size))

                        if brightness:
                            # Modificare luminozitate (0.7x pana la 1.3x)
                            beta = np.random.uniform(-0.3, 0.3)
                            frame = np.clip(frame + beta, 0, 1).astype(np.float32)

                        if flip_horizontal:
                            # Flip orizontal (foarte util pentru side lunges)
                            frame = cv2.flip(frame, 1)

                        # Stocare frame augmentat
                        augmented_batch[j, k] = frame

                yield augmented_batch, batch_y

    print("Antrenare model cu augmentare pe date")
    print("Incepe antrenarea modelului cu augmentare de date...")
    history = model.fit(
        sequence_generator(X_train, y_train, batch_size),
        steps_per_epoch=len(X_train) // batch_size,
        epochs=epochs,
        validation_data=(X_val, y_val),
        callbacks=callbacks,
        verbose=1
    )
    print(f"Antrenare reusta model salvat la {model_path}")
    return model, history, model_path


