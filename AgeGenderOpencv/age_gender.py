import cv2
import numpy as np

# ===== Model Files =====
faceProto = "opencv_face_detector.pbtxt"
faceModel = "opencv_face_detector_uint8.pb"

ageProto = "age_deploy.prototxt"
ageModel = "age_net.caffemodel"

genderProto = "gender_deploy.prototxt"
genderModel = "gender_net.caffemodel"

# ===== Load Networks =====
faceNet = cv2.dnn.readNet(faceModel, faceProto)
ageNet = cv2.dnn.readNet(ageModel, ageProto)
genderNet = cv2.dnn.readNet(genderModel, genderProto)

# ===== Model Parameters =====
MODEL_MEAN_VALUES = (78.4263377603, 87.7689143744, 114.895847746)

ageList = ['(0-2)','(4-6)','(8-12)','(15-20)','(25-32)','(38-43)','(48-53)','(60-100)']
genderList = ['Male','Female']

# ===== Webcam =====
video = cv2.VideoCapture(0)

if not video.isOpened():
    print("Error: Camera not accessible")
    exit()

while True:

    ret, frame = video.read()
    if not ret:
        break

    frameHeight = frame.shape[0]
    frameWidth = frame.shape[1]

    # Create blob for face detection
    blob = cv2.dnn.blobFromImage(frame, 1.0, (300,300),
                                 [104,117,123], True, False)

    faceNet.setInput(blob)
    detections = faceNet.forward()

    for i in range(detections.shape[2]):

        confidence = detections[0,0,i,2]

        if confidence > 0.7:

            box = detections[0,0,i,3:7] * np.array(
                [frameWidth,frameHeight,frameWidth,frameHeight])

            (x1,y1,x2,y2) = box.astype("int")

            # Keep box inside frame
            x1 = max(0,x1)
            y1 = max(0,y1)
            x2 = min(frameWidth,x2)
            y2 = min(frameHeight,y2)

            face = frame[y1:y2, x1:x2]

            # Skip if face empty
            if face.size == 0:
                continue

            try:

                faceBlob = cv2.dnn.blobFromImage(face,1.0,(227,227),
                                MODEL_MEAN_VALUES, swapRB=False)

                # Gender prediction
                genderNet.setInput(faceBlob)
                genderPred = genderNet.forward()
                gender = genderList[genderPred[0].argmax()]

                # Age prediction
                ageNet.setInput(faceBlob)
                agePred = ageNet.forward()
                age = ageList[agePred[0].argmax()]

                label = f"{gender}, {age}"

                # Draw rectangle
                cv2.rectangle(frame,(x1,y1),(x2,y2),(0,255,0),2)

                # Display result
                cv2.putText(frame,label,(x1,y1-10),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.8,(0,255,255),2,cv2.LINE_AA)

            except:
                continue

    cv2.imshow("Age and Gender Detection",frame)

    key = cv2.waitKey(1)
    if key == 27:   # ESC key
        break

video.release()
cv2.destroyAllWindows()