from transformers import pipeline
import sentencepiece  # 한국어 모델에서 필요함
import sys
import io
import os
from dotenv import load_dotenv

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

load_dotenv()  # .env 파일 로드

def generate_text(keyword: str, max_length: int = 50) -> str:
    generator = pipeline('text-generation', model='skt/kogpt2-base-v2')
    result = generator(keyword, max_length=max_length, num_return_sequences=1)
    return result[0]['generated_text']

def read_keyword_from_file(file_path: str) -> str:
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"{file_path} 파일이 존재하지 않습니다.")
    with open(file_path, 'r', encoding='utf-8') as f:
        keyword = f.read().strip()
    return keyword

if __name__ == "__main__":
    input_dir = os.getenv("INPUT_FILE_DIR")
    input_file_name = os.getenv("INPUT_FILE_NAME")
    
    # 슬래시를 모두 역슬래시로 바꾸기 (윈도우 스타일)
    input_dir = input_dir.replace('/', '\\')
    
    file_path = os.path.join(input_dir, input_file_name)
    
    try:
        keyword = read_keyword_from_file(file_path)
        print(f"파일에서 읽은 키워드: {keyword}")
        script = generate_text(keyword)
        print("\n생성된 스크립트:\n", script)
    except Exception as e:
        print(f"오류 발생: {e}")
