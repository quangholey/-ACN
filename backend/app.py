import cv2
import pytesseract
import numpy as np
from fastapi import FastAPI, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from text_summarizer import TextSummarizer
import io
from PIL import Image

# Cấu hình đường dẫn Tesseract
pytesseract.pytesseract.tesseract_cmd = r'C:\Program Files\Tesseract-OCR\tesseract.exe'

app = FastAPI()

# Thêm CORS để cho phép kết nối từ frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Khởi tạo TextSummarizer
summarizer = TextSummarizer()

# Hàm tiền xử lý ảnh
def preprocess_image(image):
    # Chuyển sang ảnh xám
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    
    # Làm mờ để giảm nhiễu
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    
    # Ngưỡng thích ứng để tạo ảnh nhị phân
    thresh = cv2.adaptiveThreshold(
        blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
        cv2.THRESH_BINARY_INV, 11, 2
    )
    
    # Tìm và vẽ đường viền
    contours, _ = cv2.findContours(
        thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    
    # Tạo mask để loại bỏ các vùng không chứa văn bản
    mask = np.zeros_like(gray)
    cv2.drawContours(mask, contours, -1, 255, -1)
    
    # Áp dụng mask lên ảnh xám
    result = cv2.bitwise_and(gray, gray, mask=mask)
    
    return result

# Hàm nhận diện văn bản
def recognize_text(image):
    # Cấu hình cho Tesseract
    custom_config = r'--oem 3 --psm 6'
    
    # Nhận diện văn bản
    text = pytesseract.image_to_string(image, config=custom_config)
    return text

@app.post("/process-text/")
async def process_text(
    text: str = Form(...),
    method: str = Form("hybrid"),
    text2: str = Form(None),
    num_sentences: int = Form(3),
    max_length: int = Form(150),
    min_length: int = Form(50),
    extractive_sentences: int = Form(5),
    abstractive_max_length: int = Form(100),
    num_keywords: int = Form(5)
):
    """
    Xử lý văn bản với các phương pháp khác nhau
    """
    # Lọc kwargs dựa trên phương pháp
    kwargs = {}
    if method == "extractive":
        kwargs["num_sentences"] = num_sentences
    elif method == "abstractive":
        kwargs["max_length"] = max_length
        kwargs["min_length"] = min_length
    elif method == "hybrid":
        kwargs["extractive_sentences"] = extractive_sentences
        kwargs["abstractive_max_length"] = abstractive_max_length
    elif method == "keywords":
        kwargs["num_keywords"] = num_keywords

    try:
        result = summarizer.process_text(text, method=method, text2=text2, **kwargs)
        return {"result": result}
    except Exception as e:
        return {"error": str(e)}

@app.post("/process-image/")
async def process_image(file: UploadFile = File(...), method: str = Form("hybrid")):
    """
    Nhận diện chữ viết tay từ ảnh và xử lý văn bản
    """
    try:
        # Đọc ảnh từ UploadFile
        contents = await file.read()
        image_pil = Image.open(io.BytesIO(contents))
        
        # Chuyển đổi PIL Image sang numpy array để dùng với OpenCV
        image_np = np.array(image_pil)
        
        # Nếu ảnh là RGBA, chuyển sang RGB
        if image_np.shape[2] == 4:
            image_np = cv2.cvtColor(image_np, cv2.COLOR_RGBA2RGB)
        
        # Tiền xử lý ảnh
        processed_image = preprocess_image(image_np)
        
        # Nhận diện văn bản
        text = recognize_text(processed_image)
        
        # Lọc kwargs dựa trên phương pháp
        kwargs = {}
        if method == "extractive":
            kwargs["num_sentences"] = 3
        elif method == "abstractive":
            kwargs["max_length"] = 150
            kwargs["min_length"] = 50
        elif method == "hybrid":
            kwargs["extractive_sentences"] = 5
            kwargs["abstractive_max_length"] = 100
        elif method == "keywords":
            kwargs["num_keywords"] = 5

        result = summarizer.process_text(text, method=method, **kwargs)
        return {"result": result, "extracted_text": text}
    except Exception as e:
        return {"error": str(e)}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)