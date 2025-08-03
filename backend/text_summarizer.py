import pandas as pd
import numpy as np
from transformers import pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import networkx as nx
import nltk
from nltk.tokenize import sent_tokenize, word_tokenize
from nltk.corpus import stopwords
import re
import warnings
import spacy
from textblob import TextBlob
import pytesseract
from PIL import Image

# Tắt cảnh báo để mã chạy mượt mà hơn
warnings.filterwarnings('ignore')

# Tải các tài nguyên NLTK cần thiết
try:
    nltk.download('punkt', quiet=True)
    nltk.download('punkt_tab', quiet=True)
    nltk.download('stopwords', quiet=True)
except:
    print("Lỗi khi tải tài nguyên NLTK. Vui lòng kiểm tra kết nối mạng.")

class TextSummarizer:
    def __init__(self):
        """
        Khởi tạo lớp TextSummarizer với các phương pháp xử lý văn bản
        """
        self.stop_words = set(stopwords.words('english'))
        
        # Tải mô hình BART cho tóm tắt trừu tượng
        print("Đang tải mô hình BART cho tóm tắt trừu tượng...")
        self.summarizer = pipeline("summarization", 
                                 model="facebook/bart-large-cnn",
                                 device=-1)
        
        # Tải mô hình phân tích cảm xúc
        print("Đang tải mô hình phân tích cảm xúc...")
        self.sentiment_analyzer = pipeline("sentiment-analysis", 
                                         model="distilbert-base-uncased-finetuned-sst-2-english", 
                                         device=-1)
        
        # Tải mô hình phân loại văn bản
        print("Đang tải mô hình phân loại văn bản...")
        self.classifier = pipeline("zero-shot-classification", 
                                 model="facebook/bart-large-mnli", 
                                 device=-1)
        
        # Tải mô hình nhận diện thực thể
        print("Đang tải mô hình NER...")
        self.nlp = spacy.load("en_core_web_sm")

    def preprocess_text(self, text):
        """
        Tiền xử lý văn bản: loại bỏ ký tự đặc biệt, chuyển thành chữ thường, loại bỏ khoảng trắng thừa
        """
        text = re.sub(r'[^a-zA-Z\s]', '', text)
        text = text.lower()
        text = ' '.join(text.split())
        return text
    
    def extractive_summarization(self, text, num_sentences=3):
        """
        Tóm tắt trích xuất bằng thuật toán TextRank
        """
        sentences = sent_tokenize(text)
        if len(sentences) <= num_sentences:
            return text
        
        processed_sentences = [self.preprocess_text(sentence) for sentence in sentences]
        vectorizer = TfidfVectorizer(stop_words=list(self.stop_words))
        tfidf_matrix = vectorizer.fit_transform(processed_sentences)
        similarity_matrix = cosine_similarity(tfidf_matrix, tfidf_matrix)
        nx_graph = nx.from_numpy_array(similarity_matrix)
        scores = nx.pagerank(nx_graph)
        ranked_sentences = sorted(((scores[i], s) for i, s in enumerate(sentences)), reverse=True)
        top_sentences = [sentence for score, sentence in ranked_sentences[:num_sentences]]
        summary_sentences = [sentence for sentence in sentences if sentence in top_sentences][:num_sentences]
        return ' '.join(summary_sentences)
    
    def abstractive_summarization(self, text, max_length=150, min_length=50):
        """
        Tóm tắt trừu tượng bằng mô hình BART
        """
        try:
            if len(text.split()) > 1000:
                text = ' '.join(text.split()[:1000])
            summary = self.summarizer(text, max_length=max_length, min_length=min_length, do_sample=False)
            return summary[0]['summary_text']
        except Exception as e:
            print(f"Lỗi khi tóm tắt trừu tượng: {e}")
            return "Không thể tạo tóm tắt trừu tượng."
    
    def hybrid_summarization(self, text, extractive_sentences=5, abstractive_max_length=100):
        """
        Tóm tắt kết hợp bằng cách kết hợp phương pháp trích xuất và trừu tượng
        """
        extractive_summary = self.extractive_summarization(text, extractive_sentences)
        final_summary = self.abstractive_summarization(extractive_summary, abstractive_max_length)
        return final_summary
    
    def detect_topic(self, text):
        """
        Tạo tiêu đề dạng câu đầy đủ mô tả chủ đề chính của văn bản
        """
        try:
            summary = self.abstractive_summarization(text, max_length=20, min_length=5)
            title = summary.strip().capitalize()
            if not title.endswith('.'):
                title += '.'
            if not any(verb in title.lower() for verb in ['is', 'are', 'transforms', 'enables']):
                title = f"Văn bản này nói về {title.lower()}"
            return title
        except Exception as e:
            print(f"Lỗi khi tạo tiêu đề: {e}")
            return "Không thể tạo tiêu đề chủ đề."
    
    def extract_keywords(self, text, num_keywords=5):
        """
        Trích xuất cụm từ khóa bằng TF-IDF với n-gram
        """
        try:
            processed_text = self.preprocess_text(text)
            vectorizer = TfidfVectorizer(max_features=num_keywords, 
                                       ngram_range=(1, 3), 
                                       stop_words=list(self.stop_words))
            tfidf_matrix = vectorizer.fit_transform([processed_text])
            feature_names = vectorizer.get_feature_names_out()
            return ", ".join(feature_names)
        except Exception as e:
            print(f"Lỗi khi trích xuất từ khóa: {e}")
            return "Không tìm thấy từ khóa."
    
    def analyze_sentiment(self, text):
        """
        Phân tích cảm xúc: tích cực, tiêu cực, hoặc trung tính
        """
        try:
            sentences = sent_tokenize(text)
            results = []
            current_chunk = ""
            for sentence in sentences:
                current_chunk += sentence + " "
                tokens = self.sentiment_analyzer.tokenizer(current_chunk, return_tensors="pt")
                if len(tokens['input_ids'][0]) > 500:
                    result = self.sentiment_analyzer(current_chunk.strip(), truncation=True, max_length=512)
                    results.append(result[0]['label'].lower())
                    current_chunk = ""
            if current_chunk.strip():
                result = self.sentiment_analyzer(current_chunk.strip(), truncation=True, max_length=512)
                results.append(result[0]['label'].lower())
            
            if results:
                positive_count = results.count('positive')
                negative_count = results.count('negative')
                return 'positive' if positive_count > negative_count else 'negative'
            return 'neutral'
        except Exception as e:
            print(f"Lỗi khi phân tích cảm xúc: {e}")
            return "Không thể phân tích cảm xúc."
    
    def classify_text(self, text):
        """
        Phân loại văn bản thành: tin tức, giáo dục, giải trí, hoặc pháp lý
        """
        labels = ["news", "education", "entertainment", "legal"]
        try:
            result = self.classifier(text, candidate_labels=labels)
            return result['labels'][0]
        except Exception as e:
            print(f"Lỗi khi phân loại văn bản: {e}")
            return "Không thể phân loại văn bản."
    
    def named_entity_recognition(self, text):
        """
        Nhận diện thực thể: người, tổ chức, địa điểm
        """
        doc = self.nlp(text)
        entities = [(ent.text, ent.label_) for ent in doc.ents]
        if not entities:
            return "Không tìm thấy thực thể."
        return "\n".join([f"{text} ({label})" for text, label in entities])
    
    def text_similarity(self, text1, text2):
        """
        Đo độ tương đồng giữa hai văn bản bằng cosine similarity
        """
        vectorizer = TfidfVectorizer(stop_words=list(self.stop_words))
        tfidf_matrix = vectorizer.fit_transform([text1, text2])
        similarity = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:2])[0][0]
        return f"Điểm tương đồng: {similarity:.2f} (0: không giống, 1: rất giống)"
    
    def create_knowledge_graph(self, text):
        """
        Tạo danh sách đơn giản các thực thể và mối quan hệ giữa chúng
        """
        doc = self.nlp(text)
        entities = [(ent.text, ent.label_) for ent in doc.ents]
        if not entities:
            return "Không tìm thấy thực thể để tạo đồ thị tri thức."
        relations = []
        for i, ent1 in enumerate(entities):
            for ent2 in entities[i+1:]:
                relations.append(f"{ent1[0]} ({ent1[1]}) -- liên quan đến --> {ent2[0]} ({ent2[1]})")
        if not relations:
            return "Không tạo được mối quan hệ."
        return "\n".join(relations)

    def process_text(self, text, method='hybrid', text2=None, **kwargs):
        """
        Xử lý văn bản với phương pháp được chọn
        """
        if method == 'extractive':
            return self.extractive_summarization(text, **kwargs)
        elif method == 'abstractive':
            return self.abstractive_summarization(text, **kwargs)
        elif method == 'hybrid':
            return self.hybrid_summarization(text, **kwargs)
        elif method == 'topic':
            return self.detect_topic(text)
        elif method == 'keywords':
            return self.extract_keywords(text, **kwargs)
        elif method == 'sentiment':
            return self.analyze_sentiment(text)
        elif method == 'classification':
            return self.classify_text(text)
        elif method == 'ner':
            return self.named_entity_recognition(text)
        elif method == 'similarity':
            if text2 is None:
                return "Vui lòng nhập văn bản thứ hai để so sánh."
            return self.text_similarity(text, text2)
        elif method == 'knowledge':
            return self.create_knowledge_graph(text)
        else:
            raise ValueError("Phương pháp không hợp lệ. Chọn: 'extractive', 'abstractive', 'hybrid', 'topic', 'keywords', 'sentiment', 'classification', 'ner', 'similarity', 'knowledge'")