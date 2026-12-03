from datetime import date, datetime
import io
import os
from pathlib import Path
import random
import string
from typing import Any, Iterator, Literal

from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import HTMLResponse
from google import genai
from google.genai import types
from PIL import Image
from pydantic import BaseModel, Field

env_path = Path(__file__).parent / ".env"
load_dotenv(dotenv_path=env_path, override=True, encoding="utf-8-sig")

api_key = os.getenv("GEMINI_API_KEY", "").strip().strip('"').strip("'")
client = genai.Client(api_key=api_key)

CATEGORIES_TUPLE: tuple[str, ...] = ("식비", "배달", "카페/간식", "교통", "쇼핑/생활", "기타")
DEFAULT_MODELS: tuple[str, ...] = ("gemini-3.5-flash-lite", "gemini-3.5-flash")

CANDIDATE_MODELS: list[str] = list(DEFAULT_MODELS)
CANDIDATE_MODELS.append("gemini-2.5-flash")
CANDIDATE_MODELS.insert(0, "gemini-3.5-flash-lite")

while len(CANDIDATE_MODELS) > len(set(CANDIDATE_MODELS)):
    seen: list[str] = []
    for idx, name in enumerate(CANDIDATE_MODELS):
        if name in seen:
            CANDIDATE_MODELS.pop(idx)
            break
        seen.append(name)

CATEGORY_KEYWORDS: dict[str, list[str]] = {
    "배달": ["배민", "배달", "쿠팡이츠", "요기요"],
    "카페/간식": ["커피", "카페", "스타벅스", "메가", "컴포즈", "마카롱", "베이커리"],
    "식비": ["식당", "초밥", "우동", "밥", "정식", "국밥", "김밥"],
    "교통": ["버스", "지하철", "택시", "카카오t", "주유", "코레일"],
    "쇼핑/생활": ["마트", "편의점", "cu", "gs25", "세븐일레븐", "다이소", "올리브영", "이체", "송금"],
    "기타": [],
}

app = FastAPI()

# 단톡방 데이터 저장소 (방 코드별 참여자 점수/지출 저장)
ROOMS_STORE: dict[str, dict[str, Any]] = {}


class ReceiptItem(BaseModel):
    date: str = Field(description="결제일 또는 이체일 YYYY-MM-DD (없으면 오늘 날짜)")
    source_type: Literal["영수증", "배달앱", "은행앱"] = Field(description="캡처 출처 (영수증, 배달앱, 은행앱 중 택1)")
    merchant: str = Field(description="상호명 또는 거래처명")
    items_summary: str = Field(description="가계부에 기록할 핵심 품목 또는 거래 내역 요약")
    amount: int = Field(description="할인 반영 후 최종 결제/출금 금액(원 단위 정수)")
    category: Literal["식비", "배달", "카페/간식", "교통", "쇼핑/생활", "기타"]
    score: int = Field(description="이 소비 건의 합리성 점수 (0~100)")
    stamp: str = Field(description="판정 도장 2~4글자 (알뜰, 합격, 주의, 과소비 중 택1)")
    badge: str = Field(description="이번 소비에 어울리는 재치 있는 한 줄 별명")
    headline: str = Field(description="가계부 한 줄 요약 및 소비 습관 코멘트")
    good_point: str = Field(description="이 소비에서 잘한 점 1가지")
    bad_point: str = Field(description="아쉬운 점 또는 절약 포인트 1가지")
    next_mission: str = Field(description="다음 소비 때 바로 실천할 현실적 절약 미션 1가지")


class MultiReceiptResponse(BaseModel):
    uploaded_at: str = Field(description="사용자가 이미지를 업로드한 오늘 날짜 YYYY-MM-DD")
    items: list[ReceiptItem] = Field(
        description="동일 주문 분할 캡처는 1건으로 합치고, 서로 다른 거래(예: 배달 + 택시)는 각각 분리한 개별 지출 목록"
    )


class CreateRoomRequest(BaseModel):
    room_name: str = Field(default="우리 단톡방 절약방", description="방 이름")
    nickname: str = Field(default="방장", description="방장 닉네임")
    score: float = Field(default=0, description="방장 평균 소비점수")
    total_amount: int = Field(default=0, description="방장 총 지출액")
    count: int = Field(default=0, description="방장 기록 건수")


class SyncMemberRequest(BaseModel):
    nickname: str = Field(description="참여자 닉네임")
    score: float = Field(default=0, description="평균 소비점수")
    total_amount: int = Field(default=0, description="총 지출액")
    count: int = Field(default=0, description="기록 건수")


def clean_text(raw_text: str, *, mode: str = "keep") -> str:
    """조기리턴, strip(), upper(), lower(), find(), rfind(), split(), join() 활용"""
    if not raw_text:
        return ""

    trimmed = raw_text.strip()
    if trimmed == "":
        return ""

    left_idx = trimmed.find("(")
    right_idx = trimmed.rfind(")")
    if left_idx != -1 and right_idx > left_idx:
        trimmed = (trimmed[:left_idx] + trimmed[right_idx + 1 :]).strip()

    words = [w.strip() for w in trimmed.split() if w.strip()]
    joined = " ".join(words)

    if mode.lower() == "upper":
        return joined.upper()
    elif mode.lower() == "lower":
        return joined.lower()
    else:
        return joined


def classify_merchant(merchant: str, *extra_tags: str, default_cat: str = "기타") -> str:
    """가변매개변수, 기본 매개변수, in, not/and/or, if~elif~else, 딕셔너리 반복문"""
    target = clean_text(merchant, mode="lower")
    if target == "" and len(extra_tags) == 0:
        return default_cat

    normalized_tags: list[str] = []
    for tag in extra_tags:
        cleaned = clean_text(tag, mode="lower")
        if cleaned != "":
            normalized_tags.append(cleaned)

    for cat_name, keywords in CATEGORY_KEYWORDS.items():
        if cat_name == "기타":
            continue
        for kw in keywords:
            if (kw in target) or (kw in normalized_tags):
                return cat_name

    if ("할인" in target or "쿠폰" in target) and not ("배달" in target):
        return "쇼핑/생활"
    elif default_cat in CATEGORIES_TUPLE:
        return default_cat
    else:
        return "기타"


def build_prompt(image_count: int = 1, target_date: str | None = None, style: str = "실용적이고 재치 있게", **kwargs: Any) -> str:
    """기본/키워드 매개변수, format(), 날짜·시간 활용"""
    now_dt = datetime.now()
    today_str = target_date if target_date else date.today().isoformat()
    time_str = now_dt.strftime("%H:%M:%S")
    tone = str(kwargs.get("tone", "현실적")).strip()

    multi_note = (
        f"첨부된 {image_count}장의 이미지를 모두 확인하세요.\n"
        "- 만약 같은 주문/영수증이 길어서 위아래로 나뉘어 캡처된 경우라면 중복 합산하지 말고 items 리스트에 '1건'으로 통합하세요.\n"
        "- 반대로 서로 다른 결제/거래 내역(예: 배달앱 음식 주문 1장 + 카카오T 택시 이용내역 1장, 또는 은행 이체 1장 + 영수증 1장)이라면 절대 '기타'로 뭉치지 말고, 각각 별도의 항목으로 분리해서 items 리스트에 따로 담으세요! 각 항목마다 가장 정확한 카테고리(배달, 교통, 식비, 카페/간식, 쇼핑/생활, 기타)를 지정하세요."
        if image_count > 1
        else "첨부된 1장의 이미지(영수증, 배달앱 결제 캡처, 또는 은행 앱 이체·결제 화면)를 분석해 items 리스트에 1건으로 담으세요."
    )

    template = (
        "당신은 영수증, 배달앱 캡처, 은행 앱 거래내역을 모두 읽고 가계부를 자동 정리하는 AI 자산관리사입니다.\n"
        "오늘(업로드 날짜)은 {today} 이고 현재 시각은 {now_time} 입니다.\n"
        "uploaded_at 필드에는 반드시 '{today}'를 넣으세요.\n"
        "{multi_note}\n"
        "- 배달앱 주문은 반드시 카테고리를 '배달'로, 택시/버스/지하철은 '교통'으로 분류하세요.\n"
        "- 배달앱 캡처는 쿠폰/할인 적용 후 '최종 결제 금액'을 기준으로 계산하세요.\n"
        "- stamp는 반드시 '알뜰', '합격', '주의', '과소비' 중 하나로 답하세요.\n"
        "- 문체는 '{style}'하고 '{tone}'인 톤으로 작성하세요."
    )
    return template.format(
        tone=tone,
        today=today_str,
        now_time=time_str,
        multi_note=multi_note,
        style=style.lower().strip(),
    )


def countdown_generator(n: int) -> Iterator[int]:
    """제너레이터(yield)와 재귀 함수"""
    if n <= 0:
        return
    yield n
    yield from countdown_generator(n - 1)


def prepare_image(raw_bytes: bytes) -> Image.Image:
    """고해상도 이미지 최적화"""
    img = Image.open(io.BytesIO(raw_bytes))
    if img.mode in ("RGBA", "P", "LA"):
        img = img.convert("RGB")
    img.thumbnail((1600, 1600))
    return img


def generate_room_code() -> str:
    """중복 없는 6자리 방 초대 코드 생성"""
    chars = string.ascii_uppercase + string.digits
    while True:
        code = "".join(random.choices(chars, k=6))
        if code not in ROOMS_STORE:
            return code


def get_sorted_members(room: dict[str, Any]) -> list[dict[str, Any]]:
    """소비점수 높은 순(동점 시 지출액 적은 순) 정렬"""
    members = list(room.get("members", {}).values())
    members.sort(key=lambda m: (-float(m.get("score", 0)), int(m.get("total_amount", 0))))
    return members


@app.get("/", response_class=HTMLResponse)
async def home():
    html_path = Path(__file__).parent / "index.html"
    return html_path.read_text(encoding="utf-8")


@app.post("/analyze")
async def analyze(files: list[UploadFile] = File(...)):
    if not api_key:
        raise HTTPException(status_code=500, detail=".env 파일에 GEMINI_API_KEY가 없습니다.")

    if not files or len(files) == 0:
        raise HTTPException(status_code=400, detail="업로드된 이미지가 없습니다.")

    images: list[Image.Image] = []
    for f in files:
        raw_bytes = await f.read()
        if raw_bytes:
            images.append(prepare_image(raw_bytes))

    if len(images) == 0:
        raise HTTPException(status_code=400, detail="유효한 이미지 파일이 없습니다.")

    today_iso = date.today().isoformat()
    prompt_text = build_prompt(image_count=len(images), target_date=today_iso, style="실용적이고 재치 있게", tone="현실적")
    last_error = ""

    model_iter: Iterator[str] = iter(CANDIDATE_MODELS)
    tried: list[str] = []

    while True:
        try:
            model_name = next(model_iter)
        except StopIteration:
            break

        if not model_name or model_name in tried:
            continue

        tried.append(model_name)

        try:
            response = client.models.generate_content(
                model=model_name,
                contents=[*images, prompt_text],
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    response_schema=MultiReceiptResponse,
                    temperature=0.3,
                ),
            )
            parsed = MultiReceiptResponse.model_validate_json(response.text)
            parsed.uploaded_at = today_iso
            for entry in parsed.items:
                entry.merchant = clean_text(entry.merchant, mode="keep") or "미확인 상호"
                if not entry.category:
                    pass
            return parsed
        except Exception as e:
            last_error = f"{model_name}: {str(e)}"
            continue

    raise HTTPException(status_code=500, detail=f"분석 실패 -> {last_error}")


@app.post("/rooms")
async def create_room(req: CreateRoomRequest):
    """새 단톡방 생성 및 방장 등록"""
    room_code = generate_room_code()
    clean_room_name = clean_text(req.room_name) or "단톡방 소비 방어전"
    clean_nick = clean_text(req.nickname) or "나(본인)"

    ROOMS_STORE[room_code] = {
        "room_code": room_code,
        "room_name": clean_room_name,
        "members": {
            clean_nick: {
                "nickname": clean_nick,
                "score": round(float(req.score), 1),
                "total_amount": int(req.total_amount),
                "count": int(req.count),
                "updated_at": datetime.now().strftime("%H:%M"),
            }
        },
    }
    return {
        "room_code": room_code,
        "room_name": clean_room_name,
        "members": get_sorted_members(ROOMS_STORE[room_code]),
    }


@app.get("/rooms/{room_code}")
async def get_room(room_code: str):
    """방 코드로 방 정보 및 참여자 랭킹 조회"""
    code = room_code.strip().upper()
    room = ROOMS_STORE.get(code)
    if not room:
        raise HTTPException(status_code=404, detail="존재하지 않는 방 코드입니다.")
    return {
        "room_code": room["room_code"],
        "room_name": room["room_name"],
        "members": get_sorted_members(room),
    }


@app.post("/rooms/{room_code}/sync")
async def sync_room_member(room_code: str, req: SyncMemberRequest):
    """방 참여자 점수 및 지출 내역 업데이트"""
    code = room_code.strip().upper()
    room = ROOMS_STORE.get(code)
    if not room:
        raise HTTPException(status_code=404, detail="존재하지 않는 방 코드입니다.")

    clean_nick = clean_text(req.nickname) or "익명"
    room["members"][clean_nick] = {
        "nickname": clean_nick,
        "score": round(float(req.score), 1),
        "total_amount": int(req.total_amount),
        "count": int(req.count),
        "updated_at": datetime.now().strftime("%H:%M"),
    }
    return {
        "room_code": room["room_code"],
        "room_name": room["room_name"],
        "members": get_sorted_members(room),
    }


def run_cli_demo() -> None:
    """터미널에서 python server.py 로 직접 실행할 때 동작하는 CLI 실습 블록"""
    user_input = input("테스트할 상호명을 입력하세요 (엔터 시 샘플 실행): ")
    records: list[dict[str, Any]] = [
        {"merchant": "학교 앞 식당", "amount": 8000, "score": 90},
        {"merchant": "동네 카페", "amount": 4500, "score": 85},
    ]

    if clean_text(user_input) != "":
        guessed = classify_merchant(user_input, "할인", "쿠폰")
        records.append({"merchant": clean_text(user_input), "amount": 12000, "score": 75, "category": guessed})

    records.sort(key=lambda r: r["score"])
    for rank, item in enumerate(reversed(records), start=1):
        print("순위 {}위: {} ({:,}원)".format(rank, item.get("merchant", "-"), item.get("amount", 0)))

    temp = ["a", "b", "c"]
    del temp[0]
    temp.remove("b")
    temp.clear()

    for tick in countdown_generator(3):
        print("카운트:", tick)


if __name__ == "__main__":
    run_cli_demo()
