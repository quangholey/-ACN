async function processInput() {
    const inputText = document.getElementById('input-text').value.trim();
    const method = document.getElementById('method').value;
    const language = document.getElementById('language').value;
    const resultDiv = document.getElementById('result');
    const imageUpload = document.getElementById('image-upload');
    const text2Input = document.getElementById('text2-input').value.trim();
    const questionInput = document.getElementById('question-input').value.trim();
    const maxLengthInput = document.getElementById('max-length-input').value.trim();

    console.log('Input:', inputText, 'Method:', method, 'Language:', language, 'File:', imageUpload.files, 'Text2:', text2Input, 'Question:', questionInput, 'MaxLength:', maxLengthInput);

    // Kiểm tra đầu vào
    if (!inputText && imageUpload.files.length === 0) {
        resultDiv.textContent = 'Vui lòng nhập văn bản hoặc tải ảnh.';
        return;
    }
    if (method === "similarity" && !text2Input) {
        resultDiv.textContent = 'Vui lòng nhập văn bản thứ hai để đo độ tương đồng.';
        return;
    }
    if (method === "question-answering" && !questionInput) {
        resultDiv.textContent = 'Vui lòng nhập câu hỏi để xử lý hỏi đáp.';
        return;
    }

    resultDiv.textContent = 'Đang xử lý...';

    try {
        let response;
        const formData = new FormData();
        formData.append('lang', language);

        console.log('FormData:', [...formData.entries()]);

        // Xử lý ảnh nếu có
        if (imageUpload.files.length > 0) {
            formData.append('file', imageUpload.files[0]);
            if (method === "img-to-text") {
                response = await fetch('http://localhost:8000/img-to-text/', {
                    method: 'POST',
                    body: formData
                });
            } else {
                formData.append('method', method);
                if (method === "extractive") formData.append('num_sentences', 3);
                if (method === "abstractive") {
                    formData.append('max_length', 150);
                    formData.append('min_length', 50);
                }
                if (method === "hybrid") {
                    formData.append('extractive_sentences', 5);
                    formData.append('abstractive_max_length', 100);
                }
                if (method === "keywords") formData.append('num_keywords', 5);
                if (method === "similarity") formData.append('text2', text2Input);
                if (method === "question-answering") formData.append('question', questionInput);
                if (method === "text-generation") {
                    formData.append('max_length', maxLengthInput || 50);
                }

                response = await fetch('http://localhost:8000/process-image/', {
                    method: 'POST',
                    body: formData
                });
            }
        }
        // Xử lý văn bản nếu có
        else {
            formData.append('text', inputText);
            formData.append('method', method);
            if (method === "similarity") formData.append('text2', text2Input);
            if (method === "question-answering") formData.append('question', questionInput);
            if (method === "text-generation") {
                formData.append('max_length', maxLengthInput || 50);
            }
            if (method === "extractive") formData.append('num_sentences', 3);
            if (method === "abstractive") {
                formData.append('max_length', 150);
                formData.append('min_length', 50);
            }
            if (method === "hybrid") {
                formData.append('extractive_sentences', 5);
                formData.append('abstractive_max_length', 100);
            }
            if (method === "keywords") formData.append('num_keywords', 5);

            response = await fetch('http://localhost:8000/process-text/', {
                method: 'POST',
                body: formData
            });
        }

        if (!response.ok) {
            throw new Error(`HTTP error! Status: ${response.status}`);
        }

        const data = await response.json();
        console.log('Response:', data);

        if (data.error) {
            resultDiv.textContent = `Lỗi: ${data.error}`;
        } else {
            const resultText = data.result || data.extracted_text || 'Không có kết quả.';
            const detectedLang = data.detected_language ? `Ngôn ngữ: ${data.detected_language}\n` : '';
            resultDiv.textContent = `${detectedLang}Kết quả: ${resultText}`;
        }
    } catch (error) {
        console.error('Lỗi:', error);
        resultDiv.textContent = `Lỗi: ${error.message}`;
    }
}

// Hàm xóa toàn bộ
function clearAll() {
    document.getElementById('input-text').value = '';
    document.getElementById('image-upload').value = '';
    document.getElementById('method').value = 'hybrid';
    document.getElementById('language').value = 'auto';
    document.getElementById('text2-input').value = '';
    document.getElementById('question-input').value = '';
    document.getElementById('max-length-input').value = '';
    document.getElementById('clear-file').style.display = 'none';
    document.getElementById('result').textContent = '';
    toggleInputs();
}

// Hàm xóa file
function clearFile() {
    document.getElementById('image-upload').value = '';
    document.getElementById('clear-file').style.display = 'none';
}

// Hàm hiển thị/ẩn các input theo method
function toggleInputs() {
    const method = document.getElementById('method').value;
    const text2Label = document.getElementById('text2-label');
    const text2Input = document.getElementById('text2-input');
    const questionLabel = document.getElementById('question-label');
    const questionInput = document.getElementById('question-input');
    const maxLengthLabel = document.getElementById('max-length-label');
    const maxLengthInput = document.getElementById('max-length-input');

    text2Label.style.display = method === 'similarity' ? 'block' : 'none';
    text2Input.style.display = method === 'similarity' ? 'block' : 'none';
    questionLabel.style.display = method === 'question-answering' ? 'block' : 'none';
    questionInput.style.display = method === 'question-answering' ? 'block' : 'none';
    maxLengthLabel.style.display = method === 'text-generation' ? 'block' : 'none';
    maxLengthInput.style.display = method === 'text-generation' ? 'block' : 'none';

    if (method !== 'similarity') text2Input.value = '';
    if (method !== 'question-answering') questionInput.value = '';
    if (method !== 'text-generation') maxLengthInput.value = '';
}

// Event listener cho select method
document.getElementById('method').addEventListener('change', toggleInputs);

// Event listener cho input file
document.getElementById('image-upload').addEventListener('change', function() {
    const clearFileBtn = document.getElementById('clear-file');
    if (this.files.length > 0) {
        clearFileBtn.style.display = 'block';
    } else {
        clearFileBtn.style.display = 'none';
    }
});

// Khởi tạo trạng thái ban đầu
toggleInputs();