import cv2
import easyocr

# โหลดโมเดลตรวจจับใบหน้า
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

# สร้าง OCR reader (ครั้งเดียว)
reader = easyocr.Reader(['en'], gpu=False)

cap = cv2.VideoCapture(0)

frame_count = 0
detected_texts = []

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame_count += 1

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # 🔹 ตรวจจับใบหน้า (ทำทุกเฟรม ไม่หนัก)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    # 🔹 OCR ทุก 30 เฟรม
    if frame_count % 30 == 0:
        results = reader.readtext(gray)
        detected_texts = []
        for (bbox, text, prob) in results:
            if prob > 0.3:
                detected_texts.append(text)

    # 🔹 วาดกรอบใบหน้า
    for (x, y, w, h) in faces:
        cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 0, 0), 2)

        # แสดงข้อความ "Face Detected"
        cv2.putText(
            frame,
            "Face",
            (x, y-10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 0, 0),
            2
        )

        # 🔹 แสดง OCR นอกกรอบใบหน้า (ด้านขวา)
        text_y = y + 20
        for text in detected_texts:
            cv2.putText(
                frame,
                text,
                (x + w + 10, text_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2
            )
            text_y += 25

    cv2.imshow("Face + OCR Camera", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
