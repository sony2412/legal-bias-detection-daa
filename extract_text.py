import os
import re
import pdfplumber
import docx

def extract_text(file_path: str) -> str:
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"File not found: {file_path}")
    _, ext = os.path.splitext(file_path)
    ext = ext.lower()
    raw_text = ""
    if ext == '.pdf':
        raw_text = _extract_from_pdf(file_path)
    elif ext == '.docx':
        raw_text = _extract_from_docx(file_path)
    elif ext == '.txt':
        raw_text = _extract_from_txt(file_path)
    else:
        raise ValueError(f"Unsupported file format: {ext}. Expected .pdf, .docx, or .txt.")
    clean_report_text = _clean_text(raw_text)
    return clean_report_text

def _extract_from_pdf(file_path: str) -> str:
    extracted_pages = []
    with pdfplumber.open(file_path) as pdf:
        for page in pdf.pages:
            text = page.extract_text()
            if text:
                extracted_pages.append(text)
    return "\n".join(extracted_pages)

def _extract_from_docx(file_path: str) -> str:
    doc = docx.Document(file_path)
    return "\n".join([para.text for para in doc.paragraphs])

def _extract_from_txt(file_path: str) -> str:
    with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
        return f.read()
    
def _clean_text(text: str) -> str:
    text = re.sub(r'[ \t]+', ' ', text)
    text = re.sub(r'\n{3,}', '\n\n', text)
    text = re.sub(r'[\u200b\ufeff]', '', text)
    return text.strip()

if __name__ == "__main__":
    clean_report_text = extract_text(r"C:\Users\Shambhavi\Desktop\forensic_dataset (1)\Addl_District_And_Sessions_Judge_vs_Jayban_Adivasi_Jay_Singh_on_6_February_2026 (1).PDF")
    print(clean_report_text)