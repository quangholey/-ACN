async function processInput() {
    const inputText = document.getElementById('input-text').value.trim();
    const method = document.getElementById('method').value;
    const resultDiv = document.getElementById('result');
    const imageUpload = document.getElementById('image-upload');

    // Hiển thị trạng thái xử lý
    resultDiv.textContent = 'Đang xử lý...';

    try {
        let response;
        const formData = new FormData();

        // Xử lý ảnh nếu có
        if (imageUpload.files.length > 0) {
            formData.append('file', imageUpload.files[0]);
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

            response = await fetch('http://localhost:8000/process-image/', {
                method: 'POST',
                body: formData
            });
        }
        // Xử lý văn bản nếu có
        else if (inputText) {
            formData.append('text', inputText);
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

            response = await fetch('http://localhost:8000/process-text/', {
                method: 'POST',
                body: formData
            });
        }
        // Báo lỗi nếu không có đầu vào
        else {
            resultDiv.textContent = 'Vui lòng nhập văn bản hoặc tải ảnh.';
            return;
        }

        const data = await response.json();
        if (data.error) {
            resultDiv.textContent = `Lỗi: ${data.error}`;
        } else {
            // Ưu tiên hiển thị result, nếu không có thì hiển thị extracted_text (cho ảnh)
            resultDiv.textContent = data.result || data.extracted_text || 'Không có kết quả.';
        }
    } catch (error) {
        resultDiv.textContent = `Lỗi: ${error.message}`;
    }
}