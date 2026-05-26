import cv2
import cv2.data
import numpy as np
import os

def detect_eyes(path):

    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
    eye_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_eye.xml')

    img = cv2.imread(path)
    if img is None:
        print(f'Could not read image with path: {path}')
        return []
    
    gray = cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    eyes_cropped = []

    for (x,y,w,h) in faces:
        roi_gray = gray[y:y+h,x:x+w]
        eyes = eye_cascade.detectMultiScale(roi_gray)

        for (ex,ey,ew,eh) in eyes:
            eye = roi_gray[ey:ey+eh,ex:ex+ew]
            eye_resized = cv2.resize(eye,(128,128))
            eyes_cropped.append(eye_resized)

    return eyes_cropped


def isolate_iris(eye_img):

    if len(eye_img.shape) > 2:
        eye_gray = cv2.cvtColor(eye_img, cv2.COLOR_BGR2GRAY)
    else:
        eye_gray = eye_img.copy()
        
    blurred = cv2.medianBlur(eye_gray, 5)
    
    circles = cv2.HoughCircles(
        blurred, 
        cv2.HOUGH_GRADIENT, 
        dp=1, 
        minDist=eye_gray.shape[0]//2,
        param1=200, 
        param2=20, 
        minRadius=eye_gray.shape[0]//6, 
        maxRadius=eye_gray.shape[0]//2
    )
    
    if circles is not None:
        circles = np.uint16(np.around(circles))
        mask = np.zeros_like(eye_gray)
        i = circles[0, 0]
        # iris
        cv2.circle(mask, (i[0], i[1]), i[2], 255, -1)
        #pupil
        cv2.circle(mask, (i[0], i[1]), int(i[2]*0.3), 0, -1)
        
        isolated = cv2.bitwise_and(eye_gray, eye_gray, mask=mask)
        return isolated
    
    return eye_gray

def normalize_image(image): 
    return image/255.0


def save_processed_image(image,save_path,count):
    
    if not os.path.exists(save_path):
        os.makedirs(save_path)

    file_path = os.path.join(save_path,f'eye_{count}.jpg')
    cv2.imwrite(file_path,image*255)