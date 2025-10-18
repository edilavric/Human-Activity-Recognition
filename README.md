Human Activity Recognition System

Overview:

This project implements a system for recognizing human activities using 3D Convolutional Neural Networks (3D CNN). The system is capable of detecting activities such as "climbing stairs," "push-ups," and "hand waving" in real-time via webcam or from pre-recorded videos. The application is built with a user-friendly graphical interface and leverages deep learning techniques to achieve high accuracy in activity classification.
The project was developed as part of an academic exploration into deep learning and computer vision, specifically focusing on the application of 3D CNNs for video processing. It builds upon theoretical knowledge from machine learning and extends it with practical implementation.
Motivation
The motivation behind this project stems from a desire to deepen the understanding of deep learning, particularly convolutional neural networks, and their applications in video processing. Inspired by the course "Machine Learning Techniques," this project bridges theoretical concepts with practical implementation, addressing real-world applications in various domains.

Relevance:

Human activity recognition has significant applications in:

Healthcare: Monitoring physical exercises for medical recovery or personalized fitness programs.

Security: Detecting unusual movements in public spaces for enhanced surveillance.

Sports: Analyzing and improving athletic techniques through objective feedback.

Assistive Technologies: Facilitating gesture-based communication for individuals with disabilities.

Objectives

Develop an efficient 3D CNN architecture for human activity recognition.
Implement a complete pipeline, from data preprocessing to real-time activity detection.
Create a user-friendly graphical interface for seamless interaction.
Achieve high accuracy comparable to state-of-the-art solutions.

Advantages

Low resource consumption, optimized for modest hardware (e.g., NVIDIA GTX 1650 with 4GB VRAM).
Unified graphical interface that integrates all stages of the pipeline.
Support for both real-time webcam detection and testing on pre-recorded videos.

Technical Details

Dataset

The system uses the HMDB51 dataset, which is unbalanced across classes. To ensure balanced training, 100 videos per class ("climb_stairs," "pushup," "wave") were selected, maintaining an equal distribution to avoid bias and improve generalization.
Implementation
The project is divided into several modules:

Preprocessing (preprocesare.py):

Reads 100 videos per class at 30 FPS using OpenCV.
Extracts 16 consecutive frames per video with linear interpolation to maintain temporal uniformity.
Resizes frames to 96x96 pixels and normalizes pixel values to [0,1].
Splits data into 80% training and 20% validation sets using scikit-learn's train_test_split.
Converts labels to one-hot encoding for classification.


Training (train.py):

Implements a 3D CNN with an input shape of (16, 96, 96, 3), consisting of four 3D convolutional layers (16→32→64→128 filters) with 3x3x3 kernels, batch normalization, and 3D max pooling.
Uses a Flatten layer followed by two Dense layers for classification.
Optimized with the Adam optimizer (learning rate 0.0005) and categorical crossentropy loss.
Includes callbacks like EarlyStopping, ReduceLROnPlateau, and ModelCheckpoint to prevent overfitting and save the best model.
Employs mixed precision training to reduce memory usage and accelerate training.
Applies dynamic data augmentation (random rotations ±10°, zoom 0.8–1.2, brightness adjustments ±30%, horizontal flips).


Activity Detection (activity_detection.py):

Supports real-time detection via webcam and testing on pre-recorded videos.
Uses a circular buffer to maintain the last 16 frames for continuous prediction.
Applies an exponential filter (factor 0.4) to smooth predictions.
Displays confidence scores as colored bars and monitors FPS for performance.
Dynamically manages GPU memory to avoid out-of-memory errors.


Graphical Interface (main_gui.py):

Built with Tkinter for ease of use.
Features six buttons for data preprocessing, model training, real-time detection, video testing, model information, and full pipeline execution.
Includes a scrollable console for real-time feedback.
Allows model selection from a chronologically sorted list with creation dates or manual path specification.
Implements validation checks to ensure correct workflow execution.



Performance

Achieves 80–90% accuracy on the validation set.
Runs at 30+ FPS on modest hardware (NVIDIA GTX 1650 4GB).
Demonstrates robust detection under varying lighting conditions and viewing angles.

Dependencies

Python libraries: numpy, sklearn, tensorflow, opencv-python, matplotlib, tkinter
CUDA 11.2 and cuDNN 8.1.0 for GPU acceleration (compatible with TensorFlow 2.8.0)

Technical Challenges

Memory Management: Limited GPU memory (4GB) was addressed using adaptive batch processing, mixed precision training, and session clearing between epochs.

Parameter Tuning: Optimized parameters (e.g., IMG_SIZE=96x96, MAX_VIDEOS_PER_CLASS=100, SEQ_LENGTH=16, BATCH_SIZE=8, EPOCHS=100) through iterative testing to balance performance and hardware constraints.

Comparison with Existing Solutions

The system was compared to notable architectures:

I3D (Inflated 3D ConvNet): High performance but computationally intensive, requiring powerful GPUs and lacking a unified interface.
SlowFast Network: Efficient for fast actions but requires large datasets and complex implementation.
ST-GCN: Effective for skeleton-based recognition but lacks data augmentation support and requires keypoint detection.

Future Improvements

Expand the dataset for better generalization.
Explore advanced architectures like Transformer-based models.
Upgrade hardware for improved performance.