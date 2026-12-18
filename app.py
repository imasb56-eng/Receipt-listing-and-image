import hashlib
import os
import re
import shutil
import zipfile
from io import BytesIO

import cv2
import numpy as np
import pandas as pd
import pytesseract
import streamlit as st
from PIL import Image, ImageOps

if os.name == "nt":
    windows_tesseract = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
    if os.path.exists(windows_tesseract):
        pytesseract.pytesseract.tesseract_cmd = windows_tesseract
else:
    linux_tesseract = shutil.which("tesseract")
    if linux_tesseract:
        pytesseract.pytesseract.tesseract_cmd = linux_tesseract

st.set_page_config(
    page_title="카드전표 자동검수",
    page_icon="📑",
    layout="wide",
)

st.title("📑 카드 매출전표 자동검수")
st.caption("이미지 내 전표 자동 분리 · OCR · 엑셀 생성")

try:
    available_langs = pytesseract.get_languages(config="")
    if "kor" not in available_langs:
        st.error(
            "⚠️ 서버에 Tesseract 한글 언어팩(kor)이 없습니다. "
            "`packages.txt`에 `tesseract-ocr-kor`를 넣고 Reboot하세요."
        )
except Exception as e:
    st.error(f"⚠️ Tesseract OCR 실행 오류: {e}")


def pil_to_cv(image):
    image = ImageOps.exif_transpose(image).convert("RGB")
    return cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)


def detect_receipts(image):
    h, w = image.shape[:2]
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, 40, 130)

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))
    edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(
        edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE
    )

    candidates = []
    for contour in contours:
        area = cv2.contourArea(contour)
        if area < h * w * 0.025:
            continue

        x, y, cw, ch = cv2.boundingRect(contour)
        ratio = cw / max(ch, 1)

        if not (0.35 <= ratio <= 1.15):
            continue
        if cw < w * 0.12 or ch < h * 0.12:
            continue

        candidates.append((x, y, cw, ch, area))

    candidates.sort(key=lambda item: item[4], reverse=True)
    selected = []

    for x, y, cw, ch, _area in candidates:
        duplicate = False
        for sx, sy, sw, sh in selected:
            ix1 = max(x, sx)
            iy1 = max(y, sy)
            ix2 = min(x + cw, sx + sw)
            iy2 = min(y + ch, sy + sh)
            intersection = max(0, ix2 - ix1) * max(0, iy2 - iy1)

            if intersection / max(cw * ch, 1) > 0.75:
                duplicate = True
                break

        if not duplicate:
            selected.append((x, y, cw, ch))

    selected.sort(key=lambda box: (box[1], box[0]))
    return [image[y : y + ch, x : x + cw] for x, y, cw, ch in selected]


def preprocess_variants(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    scaled = cv2.resize(gray, None, fx=2.5, fy=2.5, interpolation=cv2.INTER_CUBIC)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(scaled)

    otsu = cv2.threshold(clahe, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
    adaptive = cv2.adaptiveThreshold(
        scaled, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, 11
    )
    return [clahe, otsu, adaptive]


def normalize_ocr_digits(text):
    text = text.translate(str.maketrans("０１２３４５６７８９ＯｏＩｌＳＢ", "0123456789001158"))
    return text


def run_ocr(image):
    variants = preprocess_variants(image)
    texts = []
    for idx, img in enumerate(variants):
        psm = "--psm 6" if idx == 0 else "--psm 4"
        raw = pytesseract.image_to_string(img, lang="kor+eng", config=psm)
        texts.append(normalize_ocr_digits(raw))
        if idx == 0 and re.search(r"\d{4,}", normalize_ocr_digits(raw)):
            break

    best_text = max(texts, key=lambda t: len(re.findall(r"\d", t)))
    if len(re.findall(r"\d", best_text)) < 6:
        digit_raw = pytesseract.image_to_string(
            variants[1],
            config="--psm 6 -c tessedit_char_whitelist=0123456789,.-:/원",
        )
        best_text = f"{best_text}\n[DIGIT_PASS]\n{normalize_ocr_digits(digit_raw)}"
    return best_text


def find_value(text, labels):
    lines = [
        re.sub(r"\s+", " ", line).strip()
        for line in text.splitlines()
        if line.strip()
    ]

    for i, line in enumerate(lines):
        for label in labels:
            if label in line:
                value = line.split(label, 1)[-1].strip(" :：-")
                if value:
                    return value
                if i + 1 < len(lines):
                    return lines[i + 1].strip()
    return ""


def extract_date(text):
    match = re.search(
        r"(20\d{2})\s*[./-]\s*(\d{1,2})\s*[./-]\s*(\d{1,2})"
        r"(?:\s+(\d{1,2})[:시]\s*(\d{1,2})[:분]\s*(\d{1,2})?)?",
        text,
    )
    if not match:
        return ""

    year, month, day, hour, minute, second = match.groups()
    result = f"{year}-{int(month):02d}-{int(day):02d}"

    if hour is not None and minute is not None:
        result += f" {int(hour):02d}:{int(minute):02d}"
        if second:
            result += f":{int(second):02d}"

    return result


def extract_amount(text):
    lines = [
        re.sub(r"\s+", " ", line).strip()
        for line in text.splitlines()
        if line.strip()
    ]

    labels = [
        r"거래\s*금액",
        r"결제\s*금액",
        r"승인\s*금액",
        r"청구\s*금액",
        r"받을\s*금액",
        r"총\s*금액",
        r"합\s*계",
    ]
    number_pattern = r"(\d{1,3}(?:[,\.\s]\d{3})+|\d{4,})"
    excluded = r"공급가액|부가세|봉사료|면세금액|세액"

    for label in labels:
        for index, line in enumerate(lines):
            if re.search(excluded, line):
                continue

            match = re.search(
                label + r"\s*[:：]?\s*(?:금\s*액\s*)?"
                + r"(?:\([^)]*\)\s*)?" + number_pattern,
                line,
            )
            if match:
                return int(re.sub(r"[,\.\s]", "", match.group(1)))

            if re.search(label, line) and index + 1 < len(lines):
                next_line = lines[index + 1]
                number = re.search(
                    r"^\s*" + number_pattern + r"\s*원?\s*$",
                    next_line,
                )
                if number:
                    return int(re.sub(r"[,\.\s]", "", number.group(1)))

    for line in lines:
        if re.search(excluded, line):
            continue
        match = re.search(number_pattern + r"\s*원", line)
        if match:
            return int(re.sub(r"[,\.\s]", "", match.group(1)))

    return None


def extract_vendor(text):
    return find_value(text, ["가맹점명", "상호", "상호명"])


def extract_approval(text):
    value = find_value(text, ["승인번호"])
    match = re.search(r"\d{6,}", value)
    return match.group() if match else ""


def extract_card(text):
    return find_value(text, ["카드번호"])


def extract_method(text):
    return find_value(text, ["결제방법", "결제수단"])


def extract_vat(text):
    value = find_value(text, ["부가세", "부가세액"])
    numbers = re.findall(r"\d[\d,]*", value)
    if numbers:
        try:
            return int(numbers[0].replace(",", ""))
        except ValueError:
            return None
    return None


def analyze_receipt(image, filename, number):
    text = run_ocr(image)
    amount = extract_amount(text)
    date = extract_date(text)
    vendor = extract_vendor(text)
    approval = extract_approval(text)

    problems = []
    if amount is None:
        problems.append("거래금액 확인 필요")
    if not date:
        problems.append("거래일시 확인 필요")
    if not vendor:
        problems.append("가맹점명 확인 필요")
    if not approval:
        problems.append("승인번호 확인 필요")

    return {
        "원본파일": filename,
        "전표번호": number,
        "거래일시": date,
        "가맹점명": vendor,
        "거래금액": amount,
        "부가세": extract_vat(text),
        "카드번호": extract_card(text),
        "결제방법": extract_method(text),
        "승인번호": approval,
        "검수상태": "검수 필요" if problems else "정상",
        "검수내용": ", ".join(problems),
        "OCR원문": text,
    }


uploaded = st.file_uploader(
    "카드 매출전표 이미지를 업로드하세요. 새 파일을 추가해도 기존 분석 결과는 유지됩니다.",
    type=["jpg", "jpeg", "png", "tif", "tiff", "webp"],
    accept_multiple_files=True,
    key="receipt_uploader",
)

if uploaded:
    st.write(f"현재 업로드 파일: {len(uploaded)}개")

    if st.button("🔍 새 전표 분석 시작", type="primary"):
        all_results = list(st.session_state.get("results", []))
        receipt_image_files = dict(st.session_state.get("receipt_image_files", {}))
        processed_uploads = dict(st.session_state.get("processed_uploads", {}))
        errors = list(st.session_state.get("errors", []))

        new_files = []
        for file in uploaded:
            file_bytes = file.getvalue()
            file_hash = hashlib.sha256(file_bytes).hexdigest()
            if file_hash not in processed_uploads:
                new_files.append((file, file_bytes, file_hash))

        if not new_files:
            st.info("새로 추가된 이미지가 없습니다. 기존 분석 결과를 유지합니다.")
        else:
            progress = st.progress(0)
            newly_added = 0

            for file_index, (file, file_bytes, file_hash) in enumerate(new_files):
                st.write(f"분석 중: {file.name}")
                try:
                    pil_image = Image.open(BytesIO(file_bytes))
                    image = pil_to_cv(pil_image)
                    receipts = detect_receipts(image)

                    if not receipts:
                        receipts = [image]
                        errors.append(
                            f"{file.name}: 전표 영역 자동 탐지 실패. "
                            "전체 이미지로 분석했습니다."
                        )

                    st.write(f"탐지된 전표: {len(receipts)}건")
                    for receipt_index, receipt in enumerate(receipts, 1):
                        result = analyze_receipt(receipt, file.name, receipt_index)
                        receipt_id = str(len(all_results) + 1)

                        ok, encoded = cv2.imencode(
                            ".jpg", receipt, [int(cv2.IMWRITE_JPEG_QUALITY), 95]
                        )
                        if ok:
                            safe_name = re.sub(
                                r"[^0-9A-Za-z가-힣._-]+", "_", file.name
                            )
                            image_name = (
                                f"전표_{receipt_id}_{safe_name}_"
                                f"{receipt_index}.jpg"
                            )
                            receipt_image_files[receipt_id] = (
                                image_name,
                                encoded.tobytes(),
                            )

                        result["_선택ID"] = receipt_id
                        all_results.append(result)
                        newly_added += 1

                    processed_uploads[file_hash] = {
                        "filename": file.name,
                        "receipt_count": len(receipts),
                    }

                except Exception as error:
                    errors.append(f"{file.name}: {error}")

                progress.progress((file_index + 1) / len(new_files))

            st.session_state["results"] = all_results
            st.session_state["receipt_image_files"] = receipt_image_files
            st.session_state["processed_uploads"] = processed_uploads
            st.session_state["errors"] = errors

            previously_selected = st.session_state.get(
                "selected_receipt_ids",
                [str(i) for i in range(1, len(all_results) - newly_added + 1)],
            )
            newly_created_ids = [
                str(i)
                for i in range(
                    len(all_results) - newly_added + 1,
                    len(all_results) + 1,
                )
            ]
            st.session_state["selected_receipt_ids"] = list(
                dict.fromkeys(list(previously_selected) + newly_created_ids)
            )

            st.success(
                f"추가 분석 완료! 새 전표 {newly_added}건을 추가했습니다. "
                f"누적 전표는 총 {len(all_results)}건입니다."
            )

    if st.button("🗑️ 분석 결과 전체 초기화"):
        for key in (
            "results",
            "receipt_image_files",
            "processed_uploads",
            "errors",
            "selected_receipt_ids",
        ):
            st.session_state.pop(key, None)
        st.rerun()


if "results" in st.session_state:
    results = st.session_state["results"]
    df = pd.DataFrame(results).drop(columns=["_선택ID"], errors="ignore")

    st.subheader("📊 전표 추출 결과")
    st.markdown("### ① 다운로드할 전표 선택")
    st.caption("선택한 전표를 엑셀 파일과 합본 증빙 이미지로 각각 따로 다운로드할 수 있습니다.")

    selection_options = {}
    for record in results:
        receipt_id = str(record.get("_선택ID", ""))
        date_text = str(record.get("거래일시") or "날짜 미확인")
        vendor_text = str(record.get("가맹점명") or "가맹점 미확인")
        amount_text = record.get("거래금액")
        amount_label = (
            f"{int(amount_text):,}원"
            if amount_text not in (None, "")
            else "금액 미확인"
        )
        selection_options[receipt_id] = (
            f"전표 {receipt_id} | {date_text} | {vendor_text} | {amount_label}"
        )

    selected_ids = st.multiselect(
        "묶어서 내려받을 전표를 선택하세요. (4개, 6개 등 원하는 개수만큼 선택 가능)",
        options=list(selection_options.keys()),
        default=list(selection_options.keys()),
        format_func=lambda receipt_id: selection_options[receipt_id],
        key="selected_receipt_ids",
    )
    selected_results = [
        record
        for record in results
        if str(record.get("_선택ID", "")) in selected_ids
    ]
    selected_df = pd.DataFrame(selected_results)
    st.write(f"선택한 전표: **{len(selected_results)}건**")
    st.caption("OCR로 추출한 값은 아래에서 확인하고, 엑셀 출력 양식은 원하는 형태로 구성할 수 있습니다.")

    st.markdown("### ① 엑셀 양식 선택")
    export_mode = st.radio(
        "출력 형식",
        ["기본 추출표", "집행내역 양식"],
        horizontal=True,
        key="export_mode",
    )

    if export_mode == "기본 추출표":
        available_fields = [
            "원본파일",
            "전표번호",
            "거래일시",
            "가맹점명",
            "거래금액",
            "부가세",
            "카드번호",
            "결제방법",
            "승인번호",
        ]
        default_fields = ["거래일시", "가맹점명", "거래금액", "부가세", "승인번호"]
        selected_fields = st.multiselect(
            "엑셀에 포함할 항목을 선택하세요.",
            options=available_fields,
            default=default_fields,
            key="basic_fields",
        )

        if selected_fields and not selected_df.empty:
            st.dataframe(selected_df[selected_fields], use_container_width=True, hide_index=True)
        elif not selected_fields:
            st.info("엑셀로 추출할 항목을 선택하세요.")
        else:
            st.info("다운로드할 전표를 선택하세요.")

        if selected_fields and not selected_df.empty:
            output = BytesIO()
            with pd.ExcelWriter(output, engine="openpyxl") as writer:
                selected_df[selected_fields].to_excel(
                    writer, sheet_name="전표추출내역", index=False
                )
                ws = writer.sheets["전표추출내역"]
                from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
                from openpyxl.utils import get_column_letter

                thin = Side(style="thin", color="000000")
                for cell in ws[1]:
                    cell.font = Font(name="맑은 고딕", bold=True, color="0000FF")
                    cell.fill = PatternFill("solid", fgColor="D9E1F2")
                    cell.alignment = Alignment(horizontal="center", vertical="center")
                    cell.border = Border(left=thin, right=thin, top=thin, bottom=thin)
                for row in ws.iter_rows(min_row=2):
                    for cell in row:
                        cell.font = Font(name="맑은 고딕", color="0000FF")
                        cell.alignment = Alignment(horizontal="center", vertical="center")
                        cell.border = Border(left=thin, right=thin, top=thin, bottom=thin)
                for col_idx, column in enumerate(ws.columns, 1):
                    values = [len(str(c.value or "")) for c in column]
                    ws.column_dimensions[get_column_letter(col_idx)].width = min(
                        max(max(values) + 4, 12), 30
                    )
                ws.freeze_panes = "A2"

            st.download_button(
                "📥 엑셀 다운로드",
                data=output.getvalue(),
                file_name="카드전표_추출내역.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            )

    else:
        st.markdown("### ② 집행내역 양식 구성")
        st.caption("이미지와 같은 열을 선택하고, 전표에서 자동으로 가져올 값과 직접 입력할 값을 설정하세요.")

        default_layout_fields = ["집행일", "지급처", "품명", "수량", "단가(원)", "금액(원)", "비고"]
        layout_fields = st.multiselect(
            "표에 표시할 열을 선택하세요.",
            options=default_layout_fields,
            default=default_layout_fields,
            key="layout_fields",
        )

        col_a, col_b, col_c = st.columns(3)
        with col_a:
            item_name = st.text_input("품명 기본값", value="카드 사용", help="예: 네이버 광고 충전")
        with col_b:
            default_qty = st.number_input("수량 기본값", min_value=1, value=1, step=1)
        with col_c:
            note_value = st.text_input("비고 기본값", value="0")

        st.markdown("### ③ 자동 연결 항목")
        st.write("- 집행일 ← 전표의 거래일시")
        st.write("- 지급처 ← 전표의 가맹점명")
        st.write("- 단가(원) ← 전표의 거래금액")
        st.write("- 금액(원) ← 수량 × 단가")
        st.caption("품명·수량·비고는 위에서 입력한 기본값으로 각 행에 적용됩니다.")

        layout_rows = []
        for record in selected_results:
            raw_date = str(record.get("거래일시") or "")
            execution_date = raw_date[:10].replace("-", "/") if raw_date else ""
            amount = record.get("거래금액")
            try:
                unit_price = int(amount) if amount not in (None, "") else None
            except (TypeError, ValueError):
                unit_price = None

            row = {
                "집행일": execution_date,
                "지급처": record.get("가맹점명", ""),
                "품명": item_name,
                "수량": int(default_qty),
                "단가(원)": unit_price,
                "금액(원)": (int(default_qty) * unit_price) if unit_price is not None else None,
                "비고": note_value,
            }
            layout_rows.append(row)

        layout_df = pd.DataFrame(layout_rows, columns=default_layout_fields)
        if layout_fields:
            st.markdown("### ④ 엑셀 미리보기")
            st.dataframe(layout_df[layout_fields], use_container_width=True, hide_index=True)
        else:
            st.info("표에 표시할 열을 하나 이상 선택하세요.")

        if layout_fields:
            output = BytesIO()
            from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
            from openpyxl.utils import get_column_letter

            with pd.ExcelWriter(output, engine="openpyxl") as writer:
                export_df = layout_df[layout_fields]
                export_df.to_excel(writer, sheet_name="집행내역", index=False, startrow=0)
                ws = writer.sheets["집행내역"]

                thin = Side(style="thin", color="000000")
                border = Border(left=thin, right=thin, top=thin, bottom=thin)

                for cell in ws[1]:
                    cell.font = Font(name="맑은 고딕", size=10, bold=True, color="0000FF")
                    cell.fill = PatternFill("solid", fgColor="D9D9D9")
                    cell.alignment = Alignment(horizontal="center", vertical="center")
                    cell.border = border
                ws.row_dimensions[1].height = 24

                for row_num in range(2, ws.max_row + 1):
                    for cell in ws[row_num]:
                        cell.font = Font(name="맑은 고딕", size=10, color="0000FF")
                        cell.alignment = Alignment(horizontal="center", vertical="center")
                        cell.border = border

                for col_idx, field in enumerate(layout_fields, 1):
                    col_letter = get_column_letter(col_idx)
                    if field in ("단가(원)", "금액(원)", "수량"):
                        for row_num in range(2, ws.max_row + 1):
                            ws.cell(row_num, col_idx).number_format = "#,##0"

                    width_map = {
                        "집행일": 13,
                        "지급처": 14,
                        "품명": 24,
                        "수량": 9,
                        "단가(원)": 14,
                        "금액(원)": 14,
                        "비고": 12,
                    }
                    ws.column_dimensions[col_letter].width = width_map.get(field, 14)

                total_row = ws.max_row + 1
                if "금액(원)" in layout_fields:
                    amount_col = layout_fields.index("금액(원)") + 1
                    ws.cell(total_row, amount_col).value = (
                        f"=SUM({get_column_letter(amount_col)}2:"
                        f"{get_column_letter(amount_col)}{ws.max_row})"
                    )
                    ws.cell(total_row, amount_col).number_format = '#,##0"원"'
                    ws.cell(total_row, amount_col).font = Font(
                        name="맑은 고딕", bold=True, color="0000FF"
                    )
                    ws.cell(total_row, amount_col).alignment = Alignment(
                        horizontal="center", vertical="center"
                    )
                    ws.cell(total_row, amount_col).border = border

                    ws.cell(total_row, 1).value = "합계"
                    ws.cell(total_row, 1).font = Font(name="맑은 고딕", bold=True, color="0000FF")
                    ws.cell(total_row, 1).alignment = Alignment(
                        horizontal="center", vertical="center"
                    )
                    ws.cell(total_row, 1).border = border

                    for col_idx in range(1, ws.max_column + 1):
                        cell = ws.cell(total_row, col_idx)
                        cell.border = border
                        if cell.value is None:
                            cell.value = ""
                        cell.alignment = Alignment(horizontal="center", vertical="center")
                        if col_idx not in (1, amount_col):
                            cell.font = Font(name="맑은 고딕", color="0000FF")

                ws.freeze_panes = "A2"

            st.download_button(
                "📥 집행내역 양식으로 엑셀 다운로드",
                data=output.getvalue(),
                file_name="집행내역.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            )

    st.markdown("### 📎 증빙 이미지 합치기 (한글 붙여넣기용 A4)")
    st.caption("선택한 전표 중 원하는 개수만큼 골라 A4 세로 한 장에 배치합니다. PNG는 한글(HWP)에 바로 붙여넣을 수 있습니다.")

    image_files = st.session_state.get("receipt_image_files", {})

    zip_buffer = BytesIO()
    included_images = 0
    with zipfile.ZipFile(zip_buffer, "w", compression=zipfile.ZIP_DEFLATED) as zip_file:
        for receipt_id in selected_ids:
            image_item = image_files.get(str(receipt_id))
            if image_item:
                image_name, image_bytes = image_item
                zip_file.writestr(image_name, image_bytes)
                included_images += 1

    if included_images:
        st.download_button(
            f"🗂️ 선택 전표 {included_images}개 개별 다운로드 (ZIP)",
            data=zip_buffer.getvalue(),
            file_name="증빙이미지_개별파일.zip",
            mime="application/zip",
        )
    else:
        st.info("개별 다운로드할 증빙 이미지가 없습니다.")

    available_receipts = []
    for receipt_id in selected_ids:
        image_item = image_files.get(str(receipt_id))
        if image_item:
            available_receipts.append((str(receipt_id), image_item[1]))

    if available_receipts:
        merge_count = st.radio(
            "A4 한 장에 합칠 전표 개수",
            options=[4, 6, 8],
            format_func=lambda count: f"전표 {count}개 합치기",
            horizontal=True,
            key="merge_receipt_count",
        )
        st.caption(f"현재 이미지가 있는 선택 전표: {len(available_receipts)}개")

        if len(available_receipts) < merge_count:
            st.warning(
                f"전표 {merge_count}개를 한 장에 배치하려면 이미지가 {merge_count}개 이상 필요합니다. "
                f"현재 {len(available_receipts)}개입니다."
            )
        else:
            page_width, page_height = 2480, 3508
            margin = 100
            gap = 70
            columns = 2
            pages = [
                available_receipts[i : i + merge_count]
                for i in range(0, len(available_receipts), merge_count)
            ]

            st.success(
                f"총 {len(available_receipts)}개 전표를 A4 {len(pages)}장으로 나눕니다: "
                + " + ".join(str(len(page)) + "개" for page in pages)
            )

            for page_index, page_receipts in enumerate(pages, start=1):
                rows = (len(page_receipts) + columns - 1) // columns
                cell_width = (page_width - 2 * margin - gap * (columns - 1)) // columns
                cell_height = (page_height - 2 * margin - gap * (rows - 1)) // rows
                combined = Image.new("RGB", (page_width, page_height), "white")

                for index, (_receipt_id, image_bytes) in enumerate(page_receipts):
                    with Image.open(BytesIO(image_bytes)) as opened:
                        receipt_image = ImageOps.exif_transpose(opened).convert("RGB")

                    receipt_image.thumbnail(
                        (cell_width - 36, cell_height - 36),
                        Image.Resampling.LANCZOS,
                    )
                    col = index % columns
                    row_index = index // columns
                    cell_x = margin + col * (cell_width + gap)
                    cell_y = margin + row_index * (cell_height + gap)
                    paste_x = cell_x + (cell_width - receipt_image.width) // 2
                    paste_y = cell_y + (cell_height - receipt_image.height) // 2
                    combined.paste(receipt_image, (paste_x, paste_y))

                image_output = BytesIO()
                combined.save(image_output, format="PNG", dpi=(300, 300), optimize=True)
                st.image(
                    combined,
                    caption=f"A4 {page_index}/{len(pages)} 페이지 · 전표 {len(page_receipts)}개 · 300dpi",
                    use_container_width=True,
                )
                st.download_button(
                    f"🖼️ A4 {page_index}페이지 다운로드 ({len(page_receipts)}개)",
                    data=image_output.getvalue(),
                    file_name=f"A4_증빙이미지_{page_index}페이지_{len(page_receipts)}개.png",
                    mime="image/png",
                    key=f"download_a4_receipts_page_{page_index}",
                )

    else:
        st.info("합칠 증빙 이미지가 없습니다. 전표를 선택하거나 이미지를 다시 분석해 주세요.")

    with st.expander("금액 인식 원문 확인 (오류 분석용)"):
        for i, row in enumerate(results, 1):
            st.write(f"전표 {i} - {row['원본파일']}")
            st.text(row["OCR원문"])

    normal_count = sum(1 for row in results if row["검수상태"] == "정상")
    review_count = len(results) - normal_count

    c1, c2, c3 = st.columns(3)
    c1.metric("전체 전표", len(results))
    c2.metric("정상", normal_count)
    c3.metric("검수 필요", review_count)

    if st.session_state.get("errors"):
        st.warning("일부 이미지 처리 안내")
        for error in st.session_state["errors"]:
            st.write(error)
