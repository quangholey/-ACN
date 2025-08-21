import cv2
import pytesseract
import numpy as np
from fastapi import FastAPI, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from text_summarizer import TextSummarizer
import io
from PIL import Image
import os

# Thiết lập biến môi trường cho Tesseract
os.environ['TESSDATA_PREFIX'] = r'C:\Program Files\Tesseract-OCR\tessdata'
pytesseract.pytesseract.tesseract_cmd = r'C:\Program Files\Tesseract-OCR\tesseract.exe'

app = FastAPI()

# Thêm CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Khởi tạo TextSummarizer
summarizer = TextSummarizer()

# Hàm tiền xử lý ảnh tối ưu cho tiếng Việt
def preprocess_image(image):
    try:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        gray = cv2.convertScaleAbs(gray, alpha=1.5, beta=0)
        blurred = cv2.GaussianBlur(gray, (3, 3), 0)
        _, thresh = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        return thresh
    except Exception as e:
        print(f"Lỗi tiền xử lý ảnh: {e}")
        return image

@app.post("/process-text/")
async def process_text(
    text: str = Form(...),
    method: str = Form("hybrid"),
    text2: str = Form(None),
    question: str = Form(None),
    max_length: int = Form(150),
    min_length: int = Form(50),
    extractive_sentences: int = Form(5),
    abstractive_max_length: int = Form(100),
    num_keywords: int = Form(5),
    lang: str = Form("auto")
):
    try:
        kwargs = {}
        if method == "extractive":
            kwargs["num_sentences"] = extractive_sentences
        elif method == "abstractive":
            kwargs["max_length"] = max_length
            kwargs["min_length"] = min_length
        elif method == "hybrid":
            kwargs["extractive_sentences"] = extractive_sentences
            kwargs["abstractive_max_length"] = abstractive_max_length
        elif method == "keywords":
            kwargs["num_keywords"] = num_keywords
        elif method == "question-answering":
            if not question:
                return {"error": "Vui lòng cung cấp câu hỏi."}
            kwargs["question"] = question
        elif method == "text-generation":
            kwargs["max_length"] = max_length

        result = summarizer.process_text(text, method=method, text2=text2, lang=lang, **kwargs)
        return result
    except Exception as e:
        print(f"Lỗi xử lý văn bản: {e}")
        return {"error": str(e)}

@app.post("/process-image/")
async def process_image(
    file: UploadFile = File(...),
    method: str = Form("hybrid"),
    text: str = Form(None),
    text2: str = Form(None),
    question: str = Form(None),
    max_length: int = Form(150),
    min_length: int = Form(50),
    extractive_sentences: int = Form(5),
    abstractive_max_length: int = Form(100),
    num_keywords: int = Form(5),
    lang: str = Form("auto")
):
    try:
        contents = await file.read()
        image_pil = Image.open(io.BytesIO(contents))
        image_np = np.array(image_pil)
        if image_np.shape[2] == 4:
            image_np = cv2.cvtColor(image_np, cv2.COLOR_RGBA2RGB)
        
        processed_image = preprocess_image(image_np)
        tesseract_lang = "vie" if lang == "vi" else "eng" if lang == "en" else "eng+vie"
        print(f"OCR language: {tesseract_lang}")
        ocr_text = pytesseract.image_to_string(processed_image, lang=tesseract_lang, config=r'--oem 3 --psm 6')
        print(f"OCR extracted text: {ocr_text}")
        
        if not ocr_text.strip():
            return {"error": "Không nhận diện được văn bản từ ảnh."}
        
        final_text = ocr_text
        if text:
            final_text = f"{text}\n{ocr_text}"
        
        kwargs = {}
        if method == "extractive":
            kwargs["num_sentences"] = extractive_sentences
        elif method == "abstractive":
            kwargs["max_length"] = max_length
            kwargs["min_length"] = min_length
        elif method == "hybrid":
            kwargs["extractive_sentences"] = extractive_sentences
            kwargs["abstractive_max_length"] = abstractive_max_length
        elif method == "keywords":
            kwargs["num_keywords"] = num_keywords
        elif method == "question-answering":
            if not question:
                return {"error": "Vui lòng cung cấp câu hỏi."}
            kwargs["question"] = question
        elif method == "text-generation":
            kwargs["max_length"] = max_length

        result = summarizer.process_text(final_text, method=method, text2=text2, lang=lang, **kwargs)
        return {"result": result.get("result"), "extracted_text": ocr_text, "detected_language": result.get("detected_language")}
    except Exception as e:
        print(f"Lỗi xử lý ảnh: {e}")
        return {"error": str(e)}

@app.post("/img-to-text/")
async def img_to_text(file: UploadFile = File(...), lang: str = Form("auto")):
    try:
        contents = await file.read()
        image_pil = Image.open(io.BytesIO(contents))
        image_np = np.array(image_pil)
        if image_np.shape[2] == 4:
            image_np = cv2.cvtColor(image_np, cv2.COLOR_RGBA2RGB)
        
        processed_image = preprocess_image(image_np)
        tesseract_lang = "vie" if lang == "vi" else "eng" if lang == "en" else "eng+vie"
        print(f"OCR language: {tesseract_lang}")
        text = pytesseract.image_to_string(processed_image, lang=tesseract_lang, config=r'--oem 3 --psm 6')
        print(f"OCR extracted text: {text}")
        
        if not text.strip():
            return {"error": "Không nhận diện được văn bản từ ảnh."}
        
        return {"extracted_text": text}
    except Exception as e:
        print(f"Lỗi nhận diện văn bản: {e}")
        return {"error": str(e)}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)