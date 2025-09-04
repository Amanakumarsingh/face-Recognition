import cv2

# file ko lode kiye hai jime face ka acces hai 
face_cap = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

# camera access krne ke liye(line 7 to 12 , 24 to 32) or baki line col, face color ke liye hai...
video_cap = cv2.VideoCapture(0)

while True:
    ret, video_data = video_cap.read()
    if not ret:
        break

    # change face color in graw
    col = cv2.cvtColor(video_data, cv2.COLOR_BGR2GRAY)

    # face detect
    faces = face_cap.detectMultiScale(col, 1.3, 5)

    # face kis size me dikhe ga rectangle...
    for (x, y, w, h) in faces:
        cv2.rectangle(video_data, (x, y), (x + w, y + h), (0, 255, 0), 2)

    # Show video
    cv2.imshow("Face Detection", video_data)

    # Exit on 'c' key
    if cv2.waitKey(10) == ord("c"):
        break

video_cap.release()
#cv2.destroyAllWindows()
