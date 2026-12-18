# 카드 매출전표 자동검수 웹앱

## Streamlit Community Cloud 배포
1. GitHub에 새 공개 저장소(repository)를 만듭니다.
2. 이 폴더의 `app.py`, `requirements.txt`, `packages.txt`를 저장소 최상위에 업로드합니다.
3. Streamlit Community Cloud에서 GitHub 저장소를 연결하고 Main file path에 `app.py`를 지정해 배포합니다.
4. 배포가 완료되면 발급된 `https://....streamlit.app` 주소를 공유하면 됩니다.

## 주의
- 이 앱은 Tesseract OCR의 한국어/영어 언어 데이터를 사용합니다. `packages.txt`가 클라우드 시스템 패키지 설치를 설정합니다.
- 공개 데모에는 가상/샘플 증빙만 사용하세요. 실제 회사 증빙자료, 카드번호, 승인번호 등 민감정보를 공개 클라우드에 업로드하지 마세요.
- 앱의 분석 결과는 현재 Streamlit 세션 상태에 보관되며, 영구적인 데이터베이스 저장 기능은 없습니다.
- 배포 후 실제 샘플 이미지로 OCR 및 엑셀 다운로드를 별도 검증해야 합니다.
