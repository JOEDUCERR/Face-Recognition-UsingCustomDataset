import cv2 as cv
import numpy as np
import os

haar_cascade = cv.CascadeClassifier('haar_face.xml')

#Creating the People list again of people names from the dataset
people = []
for i in os.listdir(r'C:\Users\joeg1\OneDrive\Documents\Projects - All\Face Detection Friend&Family\Resources\train'):
    people.append(i)

face_recognizer = cv.face.LBPHFaceRecognizer_create()
face_recognizer.read('face_trained.yml')#Fetching the saved model

'''We resize the image as larger ones are overextending the screen'''
def resize_image(img, width=800):
    h, w = img.shape[:2]
    scale = width / w
    new_dim = (width, int(h * scale))
    return cv.resize(img, new_dim, interpolation=cv.INTER_AREA)

'''
We are reading the test image first
Then, we will apply grayscale and identify the face using haar_cascade
'''
#Reading the image and adding greyscale
img = cv.imread(r'C:\Users\joeg1\OneDrive\Documents\Projects - All\Face Detection Friend&Family\Resources\val\Manvi\Manu.jpg')
cv.imshow('Unidentified', resize_image(img))
gray = cv.cvtColor(img, cv.COLOR_BGR2GRAY)
# cv.imshow('Unidentified', gray)
# faces_rect = haar_cascade.detectMultiScale(gray, 1.1, 4)#Detecting the face first
faces_rect = haar_cascade.detectMultiScale(gray, 1.1, 10)#Detecting the face first

'''
Now we use the imported model to detect who it is in the image
'''
for (x,y,w,h) in faces_rect:
    faces_roi = gray[y:y+h,x:x+w]#Cropping the image

    #Now we predict who the person is returning the label and confidence
    label, confidence = face_recognizer.predict(faces_roi)
    print(f'Label = {people[label]} with a confidence of {confidence}')

    cv.rectangle(img, (x,y), (x+w,y+h), (0,255,0), thickness=2)
    # cv.putText(img, str(people[label]), (20,20), cv.FONT_HERSHEY_COMPLEX, 1.2, (0,255,0), thickness=2)
    text = str(people[label])
    font = cv.FONT_HERSHEY_COMPLEX
    font_scale = 1.2   # bigger text
    thickness = 2

    text_size, _ = cv.getTextSize(text, font, font_scale, thickness)
    text_x = x + w - text_size[0]   # right-align text with the box
    text_y = y + h + text_size[1] + 5  # just below the box

    cv.putText(img, text, (text_x, text_y), font, font_scale, (0,255,0), thickness)



cv.imshow('Detected Face', resize_image(img))

cv.waitKey(0)