import os
import cv2 as cv
import numpy as np

#Making a people list with names of people in the dataset
people = []
for i in os.listdir(r'C:\Users\joeg1\OneDrive\Documents\Projects - All\Face Detection Friend&Family\Resources\train'):
    people.append(i)
#Directory of the train dataset
DIR = r'C:\Users\joeg1\OneDrive\Documents\Projects - All\Face Detection Friend&Family\Resources\train'
haar_cascade = cv.CascadeClassifier('haar_face.xml')#Importing the haar_cascade

features = []
labels = []

def create_train():
    for person in people:
        path = os.path.join(DIR, person)#Adding each persons folder to path
        label = people.index(person)#Name of the folder as label

        #Iterating through each image in a folder
        for img in os.listdir(path):
            img_path = os.path.join(path, img)

            img_arr = cv.imread(img_path)#Reading an image
            gray = cv.cvtColor(img_arr, cv.COLOR_BGR2GRAY)#Turning img to gray

            '''
            (x,y,w,h) returns a list of rectangeles where a face is detected
            x,y are the top left coordinates or origin while w and h are width and height
            Scale factor shirnks the img 10% each time it looks for a face
            minNeighbour is number of rectangles it need to detect in order to confirm it is a face'''
            faces_rect = haar_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=4)

            #(x,y,w,h) returns a list of rectangeles where a face is detected
            for(x,y,w,h) in faces_rect:
                #ROI is region of interest
                faces_roi = gray[y:y+h, x:x+w]#Crops the face from grayscale img
                features.append(faces_roi)#Stores cropped faces as features
                labels.append(label)

create_train()
print('Training Done............')

#List of cropped face images
features = np.array(features, dtype='object')
#list of index integers of particular person
labels = np.array(labels)

face_recognizer = cv.face.LBPHFaceRecognizer_create()
face_recognizer.train(features, labels)

face_recognizer.save('face_trained.yml')