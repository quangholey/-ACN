import pandas as pd
import numpy as np
from transformers import pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import networkx as nx
import nltk
from nltk.tokenize import sent_tokenize
from nltk.corpus import stopwords
import re
import warnings
import spacy
from langdetect import detect, DetectorFactory
from typing import List, Dict, Any, Optional, Tuple

# underthesea cho tiếng Việt
_HAS_UNDER = False
try:
    from underthesea import sent_tokenize as vi_sent_tokenize
    from underthesea import ner as vi_ner
    _HAS_UNDER = True
except Exception:
    _HAS_UNDER = False

warnings.filterwarnings('ignore')

# Tải tài nguyên NLTK
try:
    nltk.download('punkt', quiet=True)
    nltk.download('punkt_tab', quiet=True)
    nltk.download('stopwords', quiet=True)
except:
    print("Lỗi khi tải tài nguyên NLTK.")

# Langdetect deterministic
DetectorFactory.seed = 42

# Transformers pipelines
_PIPELINES: Dict[str, Any] = {}

class TextSummarizer:
    def __init__(self):
        self.stop_words = set(stopwords.words('english'))
        try:
            self.nlp_en = spacy.load("en_core_web_sm")
        except OSError:
            raise RuntimeError("Thiếu model spaCy EN: chạy 'python -m spacy download en_core_web_sm'")
        
        print("Mô hình đã sẵn sàng. Hỗ trợ tiếng Anh và tiếng Việt.")

    def detect_language(self, text: str) -> str:
        try:
            lang = detect(text)
            return lang
        except Exception:
            return "en"

    def get_summarizer(self, lang: str = "en"):
        key = f"summarizer_{lang}"
        if key not in _PIPELINES:
            if lang == "vi":
                print("Đang tải mô hình tóm tắt cho tiếng Việt...")
                _PIPELINES[key] = pipeline(
                    "summarization",
                    model="NlpHUST/t5-small-vi-summarization",
                    device=-1
                )
            else:
                print("Đang tải mô hình BART cho tóm tắt...")
                _PIPELINES[key] = pipeline(
                    "summarization", 
                    model="facebook/bart-large-cnn",
                    device=-1
                )
        return _PIPELINES[key]

    def get_sentiment_analyzer(self):
        key = "sentiment_en"
        if key not in _PIPELINES:
            print("Đang tải mô hình phân tích cảm xúc...")
            _PIPELINES[key] = pipeline(
                "sentiment-analysis", 
                model="distilbert-base-uncased-finetuned-sst-2-english", 
                device=-1
            )
        return _PIPELINES[key]

    def get_classifier(self):
        key = "classifier"
        if key not in _PIPELINES:
            print("Đang tải mô hình phân loại văn bản...")
            _PIPELINES[key] = pipeline(
                "zero-shot-classification", 
                model="facebook/bart-large-mnli", 
                device=-1
            )
        return _PIPELINES[key]

    def get_question_answerer(self):
        key = "question_answering"
        if key not in _PIPELINES:
            print("Đang tải mô hình hỏi đáp XLM-RoBERTa...")
            _PIPELINES[key] = pipeline(
                "question-answering",
                model="deepset/xlm-roberta-large-squad2",
                device=-1
            )
        return _PIPELINES[key]

    def get_text_generator(self, lang: str = "en"):
        key = f"text_generation_{lang}"
        if key not in _PIPELINES:
            print("Đang tải mô hình tạo văn bản BLOOMZ...")
            _PIPELINES[key] = pipeline(
                "text-generation",
                model="bigscience/bloomz-560m",
                device=-1
            )
        return _PIPELINES[key]

    def sentence_tokenize_by_lang(self, text: str, lang: str) -> List[str]:
        if lang == "vi":
            if _HAS_UNDER:
                try:
                    return [s.strip() for s in vi_sent_tokenize(text) if s.strip()]
                except Exception:
                    pass
            parts = re.split(r"(?<=[\.\!\?\;\:])\s+|\n+", text)
            return [p.strip() for p in parts if p.strip()]
        else:
            try:
                return [s.strip() for s in sent_tokenize(text) if s.strip()]
            except Exception:
                parts = re.split(r"(?<=[\.\!\?\;\:])\s+|\n+", text)
                return [p.strip() for p in parts if p.strip()]

    def preprocess_text_unicode(self, text: str) -> str:
        text = re.sub(r"[^\w\s]", " ", text, flags=re.UNICODE)
        text = re.sub(r"\s+", " ", text, flags=re.UNICODE).strip()
        return text.lower()

    def tfidf_vectorizer_for_lang(self, lang: str, max_features: Optional[int] = None,
                                  ngram_range: Tuple[int, int] = (1,3),
                                  stop_words_en: bool = True) -> TfidfVectorizer:
        if lang == "en" and stop_words_en:
            return TfidfVectorizer(max_features=max_features, ngram_range=ngram_range,
                                   stop_words=list(self.stop_words))
        else:
            return TfidfVectorizer(max_features=max_features, ngram_range=ngram_range)

    def extractive_summarization(self, text: str, num_sentences: int = 3, lang: str = "auto", **kwargs) -> str:
        lang = self.detect_language(text) if lang == "auto" else lang
        sentences = self.sentence_tokenize_by_lang(text, lang)
        if len(sentences) <= num_sentences:
            return text
        
        processed_sentences = [self.preprocess_text_unicode(sentence) for sentence in sentences]
        vectorizer = self.tfidf_vectorizer_for_lang(lang)
        tfidf_matrix = vectorizer.fit_transform(processed_sentences)
        if tfidf_matrix.shape[0] < 2:
            return " ".join(sentences[:num_sentences])
        
        similarity_matrix = cosine_similarity(tfidf_matrix, tfidf_matrix)
        nx_graph = nx.from_numpy_array(similarity_matrix)
        scores = nx.pagerank(nx_graph)
        ranked_sentences = sorted(((scores[i], s) for i, s in enumerate(sentences)), reverse=True)
        chosen = {s for _, s in ranked_sentences[:num_sentences]}
        summary_sentences = [s for s in sentences if s in chosen][:num_sentences]
        return ' '.join(summary_sentences)
    
    def abstractive_summarization(self, text: str, max_length: int = 150, min_length: int = 50, lang: str = "auto", **kwargs) -> str:
        try:
            lang = self.detect_language(text) if lang == "auto" else lang
            if len(text.split()) > 1000:
                text = ' '.join(text.split()[:1000])
            summarizer = self.get_summarizer(lang)
            summary = summarizer(text, max_length=max_length, min_length=min_length, do_sample=False)
            return summary[0]['summary_text']
        except Exception as e:
            print(f"Lỗi khi tóm tắt trừu tượng: {e}")
            return "Không thể tạo tóm tắt trừu tượng."
    
    def hybrid_summarization(self, text: str, extractive_sentences: int = 5, abstractive_max_length: int = 100, lang: str = "auto", **kwargs) -> str:
        extractive_summary = self.extractive_summarization(text, num_sentences=extractive_sentences, lang=lang)
        final_summary = self.abstractive_summarization(
            extractive_summary, 
            max_length=max(40, min(300, abstractive_max_length)), 
            min_length=max(20, abstractive_max_length//3),
            lang=lang
        )
        return final_summary
    
    def detect_topic(self, text: str, lang: str = "auto", **kwargs) -> str:
        try:
            summary = self.abstractive_summarization(text, max_length=20, min_length=5, lang=lang)
            title = summary.strip().capitalize()
            if not title.endswith('.'):
                title += '.'
            if not any(verb in title.lower() for verb in ['is', 'are', 'enables']):
                title = f"Chủ đề: {title.lower()}"
            return title
        except Exception as e:
            print(f"Lỗi khi tạo tiêu đề: {e}")
            return "Không thể tạo tiêu đề chủ đề."
    
    def extract_keywords(self, text: str, num_keywords: int = 5, lang: str = "auto", **kwargs) -> str:
        try:
            lang = self.detect_language(text) if lang == "auto" else lang
            processed_text = self.preprocess_text_unicode(text)
            vectorizer = self.tfidf_vectorizer_for_lang(lang, max_features=num_keywords)
            tfidf_matrix = vectorizer.fit_transform([processed_text])
            feature_names = vectorizer.get_feature_names_out()
            return ", ".join(feature_names)
        except Exception as e:
            print(f"Lỗi khi trích xuất từ khóa: {e}")
            return "Không tìm thấy từ khóa."
    
    # def analyze_sentiment(self, text: str, lang: str = "auto", **kwargs) -> str:
    #     try:
    #         lang = self.detect_language(text) if lang == "auto" else lang
    #         if lang == "vi":
    #             return "Phân tích cảm xúc chỉ hỗ trợ tiếng Anh."
    #         clf = self.get_sentiment_analyzer()
    #         sentences = self.sentence_tokenize_by_lang(text, lang)
    #         results = []
    #         current_chunk = ""
    #         for sentence in sentences:
    #             current_chunk += sentence + " "
    #             tokens = clf.tokenizer(current_chunk, return_tensors="pt")
    #             if len(tokens['input_ids'][0]) > 500:
    #                 result = clf(current_chunk.strip(), truncation=True, max_length=512)
    #                 results.append(result[0]['label'].lower())
    #                 current_chunk = ""
    #         if current_chunk.strip():
    #             result = clf(current_chunk.strip(), truncation=True, max_length=512)
    #             results.append(result[0]['label'].lower())
            
    #         if results:
    #             positive_count = results.count('positive')
    #             negative_count = results.count('negative')
    #             return 'positive' if positive_count > negative_count else 'negative'
    #         return 'neutral'
    #     except Exception as e:
    #         print(f"Lỗi khi phân tích cảm xúc: {e}")
    #         return "Không thể phân tích cảm xúc."
    def analyze_sentiment(self, text: str, lang: str = "auto", **kwargs) -> str:
        try:
            # Xác định ngôn ngữ
            lang = self.detect_language(text) if lang == "auto" else lang

            # Load sentiment analyzer
            clf = self.get_sentiment_analyzer()

            # Tokenize theo câu
            sentences = self.sentence_tokenize_by_lang(text, lang)
            results = []
            current_chunk = ""

            for sentence in sentences:
                current_chunk += sentence + " "
                tokens = clf.tokenizer(current_chunk, return_tensors="pt")
                if len(tokens['input_ids'][0]) > 500:
                    result = clf(current_chunk.strip(), truncation=True, max_length=512)
                    results.append(result[0]['label'].lower())
                    current_chunk = ""
            if current_chunk.strip():
                result = clf(current_chunk.strip(), truncation=True, max_length=512)
                results.append(result[0]['label'].lower())

            if not results:
                return "neutral"

            positive_count = results.count('positive')
            negative_count = results.count('negative')

            # Xác định sentiment
            if positive_count > negative_count:
                sentiment = "positive"
            elif negative_count > positive_count:
                sentiment = "negative"
            else:
                sentiment = "neutral"

            # Map song ngữ
            mapping_vi = {
                "positive": "Tích cực 🙂",
                "negative": "Tiêu cực 🙁",
                "neutral": "Trung lập 😐"
            }
            mapping_en = {
                "positive": "Positive 🙂",
                "negative": "Negative 🙁",
                "neutral": "Neutral 😐"
            }

            if lang == "vi":
                return f"{mapping_vi[sentiment]} ({mapping_en[sentiment]})"
            else:
                return f"{mapping_en[sentiment]} ({mapping_vi[sentiment]})"

        except Exception as e:
            print(f"Lỗi khi phân tích cảm xúc: {e}")
            return "Không thể phân tích cảm xúc."
            
    # def classify_text(self, text: str, lang: str = "auto", **kwargs) -> str:
    #     labels = ["news", "education", "entertainment", "legal"]
    #     try:
    #         lang = self.detect_language(text) if lang == "auto" else lang
    #         result = self.get_classifier()(text, candidate_labels=labels)
    #         return result['labels'][0]
    #     except Exception as e:
    #         print(f"Lỗi khi phân loại văn bản: {e}")
    #         return "Không thể phân loại văn bản."
    def classify_text(self, text: str, lang: str = "auto", **kwargs) -> str:
        """
        Phân loại văn bản vào các nhóm: news, education, entertainment, legal.
        Trả về nhãn song ngữ (EN + VI).
        """
        labels = ["news", "education", "entertainment", "legal"]

        # Mapping song ngữ
        label_map = {
            "news": "News (Tin tức)",
            "education": "Education (Giáo dục)",
            "entertainment": "Entertainment (Giải trí)",
            "legal": "Legal (Pháp luật)"
        }

        try:
            # Xác định ngôn ngữ (nếu để auto)
            lang = self.detect_language(text) if lang == "auto" else lang

            # Gọi zero-shot classifier
            clf = self.get_classifier()
            result = clf(text, candidate_labels=labels)

            # Lấy nhãn & độ tin cậy cao nhất
            best_label = result["labels"][0]
            confidence = round(result["scores"][0], 4)

            # Trả về song ngữ
            return f"{label_map.get(best_label, best_label)} (độ tin cậy: {confidence})"

        except Exception as e:
            print(f"Lỗi khi phân loại văn bản: {e}")
            return "Không thể phân loại văn bản."
        
    def named_entity_recognition(self, text: str, lang: str = "auto", **kwargs) -> str:
        lang = self.detect_language(text) if lang == "auto" else lang
        if lang == "en":
            doc = self.nlp_en(text)
            entities = [(ent.text, ent.label_) for ent in doc.ents]
        elif lang == "vi" and _HAS_UNDER:
            try:
                entities = self.merge_underthesea_entities(vi_ner(text))
            except Exception:
                entities = self.rule_based_vi_entities(text)
        else:
            entities = self.rule_based_vi_entities(text)
        
        if not entities:
            return "Không tìm thấy thực thể."
        return "\n".join([f"{text} ({label})" for text, label in entities])
    
    def merge_underthesea_entities(self, uts_tokens: List[Tuple[str, str]]) -> List[Tuple[str, str]]:
        ents: List[Tuple[str, str]] = []
        cur_tokens: List[str] = []
        cur_label: Optional[str] = None

        def flush():
            nonlocal ents, cur_tokens, cur_label
            if cur_tokens and cur_label:
                ents.append((" ".join(cur_tokens).strip(), cur_label))
            cur_tokens = []
            cur_label = None

        for w, tag in uts_tokens:
            if tag == "O":
                flush()
                continue
            if tag.startswith("B-"):
                flush()
                cur_tokens = [w]
                cur_label = tag[2:]
            elif tag.startswith("I-"):
                if cur_label == tag[2:]:
                    cur_tokens.append(w)
                else:
                    flush()
                    cur_tokens = [w]
                    cur_label = tag[2:]
            else:
                flush()
        flush()
        return ents

    def rule_based_vi_entities(self, text: str) -> List[Tuple[str, str]]:
        ents: List[Tuple[str, str]] = []
        for m in re.finditer(r"(?:[A-ZÀ-Ỵ][\w\-]+(?:\s+[A-ZÀ-Ỵ][\w\-]+)+)", text):
            ents.append((m.group(0), "MISC"))
        for m in re.finditer(r"\b\d[\d\.\,]*\b", text):
            ents.append((m.group(0), "NUMBER"))
        return ents

    def text_similarity(self, text1: str, text2: str, lang: str = "auto", **kwargs) -> str:
        lang = self.detect_language(text1) if lang == "auto" else lang
        vectorizer = self.tfidf_vectorizer_for_lang(lang)
        tfidf_matrix = vectorizer.fit_transform([self.preprocess_text_unicode(text1), 
                                                self.preprocess_text_unicode(text2)])
        similarity = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:2])[0][0]
        return f"Điểm tương đồng: {similarity:.2f} (0: không giống, 1: rất giống)"
    
    def create_knowledge_graph(self, text: str, lang: str = "auto", **kwargs) -> str:
        lang = self.detect_language(text) if lang == "auto" else lang
        sentences = self.sentence_tokenize_by_lang(text, lang)
        entities = []
        for sent in sentences:
            sent_ents = self.named_entity_recognition(sent, lang=lang)
            if sent_ents != "Không tìm thấy thực thể.":
                entities.extend([line.split(" (") for line in sent_ents.split("\n")])
        
        if not entities:
            return "Không tìm thấy thực thể để tạo đồ thị tri thức."
        
        relations = []
        for i, ent1 in enumerate(entities):
            for ent2 in entities[i+1:]:
                relations.append(f"{ent1[0]} ({ent1[1].rstrip(')')}) -- liên quan đến --> {ent2[0]} ({ent2[1].rstrip(')')})")
        if not relations:
            return "Không tạo được mối quan hệ."
        return "\n".join(relations)

    def question_answering(self, text: str, question: str) -> str:
        try:
            qa_pipeline = self.get_question_answerer()
            result = qa_pipeline(question=question, context=text)
            return result['answer']
        except Exception as e:
            print(f"Lỗi khi trả lời câu hỏi: {e}")
            return "Không thể trả lời câu hỏi."

    def text_generation(self, text: str, max_new_tokens: int = 50, lang: str = "auto", **kwargs) -> str:
        try:
            # Phát hiện ngôn ngữ nếu cần
            lang = self.detect_language(text) if lang == "auto" else lang
            generator = self.get_text_generator(lang)

            # Sinh văn bản mới
            result = generator(
                text,
                max_new_tokens=max_new_tokens,
                num_return_sequences=1,
                do_sample=True,
                temperature=kwargs.get("temperature", 0.9),        # kiểm soát sáng tạo
                top_p=kwargs.get("top_p", 0.95),                   # nucleus sampling
                repetition_penalty=kwargs.get("repetition_penalty", 1.2)  # tránh lặp
            )

            # Lấy kết quả
            full_text = result[0]['generated_text']
            # Cắt bỏ prompt đầu vào
            new_text = full_text[len(text):].strip()

            return new_text if new_text else full_text
        except Exception as e:
            print(f"Lỗi khi tạo văn bản: {e}")
            return "Không thể tạo văn bản tiếp theo."


    def process_text(self, text: str, method: str = 'hybrid', text2: Optional[str] = None, lang: str = "auto", **kwargs) -> Dict[str, Any]:
        use_lang = self.detect_language(text) if lang == "auto" else lang
        kwargs["lang"] = use_lang

        if method == 'extractive':
            result = self.extractive_summarization(text, **kwargs)
        elif method == 'abstractive':
            result = self.abstractive_summarization(text, **kwargs)
        elif method == 'hybrid':
            result = self.hybrid_summarization(text, **kwargs)
        elif method == 'topic':
            result = self.detect_topic(text, **kwargs)
        elif method == 'keywords':
            result = self.extract_keywords(text, **kwargs)
        elif method == 'sentiment':
            result = self.analyze_sentiment(text, **kwargs)
        elif method == 'classification':
            result = self.classify_text(text, **kwargs)
        elif method == 'ner':
            result = self.named_entity_recognition(text, **kwargs)
        elif method == 'similarity':
            if text2 is None:
                result = "Vui lòng nhập văn bản thứ hai để so sánh."
            else:
                result = self.text_similarity(text, text2, **kwargs)
        elif method == 'knowledge':
            result = self.create_knowledge_graph(text, **kwargs)
        elif method == 'question-answering':
            if not kwargs.get('question'):
                result = "Vui lòng nhập câu hỏi."
            else:
                result = self.question_answering(text, question=kwargs['question'])
        elif method == 'text-generation':
            result = self.text_generation(text, **kwargs)
        else:
            raise ValueError("Phương pháp không hợp lệ.")

        return {"result": result, "detected_language": use_lang}