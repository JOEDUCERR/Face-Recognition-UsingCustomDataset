# Face Recognition using Custom Dataset with HaarCascadeClassifier

This project demonstrates a simple **face recognition pipeline** using OpenCV’s **Haar Cascade Classifier** for face detection and **LBPH (Local Binary Patterns Histograms)** for face recognition.  

It contains two main scripts:
- **`face_train.py`** → trains the recognizer using labeled images.
- **`face_recognition.py`** → detects and recognizes faces in test images using the trained model.

---

## 🚀 Features
- Detects faces in training images using Haar Cascade.
- Crops and stores face regions of interest (ROI) as training features.
- Trains an **LBPH face recognizer** and saves the trained model (`face_trained.yml`).
- Recognizes faces in new images and overlays bounding boxes + names.

---

⚠️ **Note:**  
The `Resources` folder containing the `train` and `val` datasets has **not been uploaded** due to size and privacy. To run the project, you will need to create your own dataset in the same structure.

---

## 📝 Notes
- Recognition accuracy improves with more diverse training images per person.
- Large images may not fit screen → images are resized for display.
- Text labels appear just below the bounding box, right-aligned.
